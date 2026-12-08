"""Tests for CSQM chaos parameter derivation, Lyapunov validation, and keystream determinism."""

from __future__ import annotations

import hashlib
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from pqc import (
    CSQM_A_RANGE,
    CSQM_B_RANGE,
    CSQM_C_RANGE,
    CSQM_IC_RANGE,
    ChaosKeyDerivationError,
    CsqmKey,
    DEFAULT_CSQM_TRANSIENT,
    derive_csqm_key,
    estimate_csqm_lyapunov,
    generate_csqm_keystream,
)

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))
import chaos_tests  # noqa: E402


def test_csqm_key_determinism_redaction_and_rejection_sampling() -> None:
    """derive_csqm_key is deterministic, supports counter rejection sampling, and redacts repr."""
    seed = b"\x55" * 32
    salt = b"\x66" * 16
    ct_digest = hashlib.sha256(b"deterministic-ct").digest()

    k1 = derive_csqm_key(seed, salt, ct_sha256=ct_digest, param="ML-KEM-768")
    k2 = derive_csqm_key(seed, salt, ct_sha256=ct_digest, param=2)
    assert k1 == k2
    assert k1.attempt_index == 0
    assert k1.transient == DEFAULT_CSQM_TRANSIENT
    assert CSQM_A_RANGE[0] <= k1.a <= CSQM_A_RANGE[1]
    assert CSQM_B_RANGE[0] <= k1.b <= CSQM_B_RANGE[1]
    assert CSQM_C_RANGE[0] <= k1.c <= CSQM_C_RANGE[1]
    assert CSQM_IC_RANGE[0] <= k1.x0 <= CSQM_IC_RANGE[1]
    assert CSQM_IC_RANGE[0] <= k1.y0 <= CSQM_IC_RANGE[1]
    assert k1.le1 > 1.5 and k1.le2 > 1.0

    # Security hygiene: repr/str must never leak raw CSQM parameters
    for text in (repr(k1), str(k1)):
        assert f"{k1.a:.4f}" not in text
        assert f"{k1.x0:.4f}" not in text
        assert "redacted" in text.lower()

    # Rejection sampling advances counter deterministically when attempt 0 fails predicate
    calls: list[int] = []

    def _reject_first(a: float, b: float, c: float, x0: float, y0: float) -> bool:
        del a, b, c, x0, y0
        calls.append(1)
        return len(calls) > 1

    k_retry = derive_csqm_key(seed, salt, ct_sha256=ct_digest, predicate=_reject_first)
    assert k_retry.attempt_index == 1
    assert k_retry != k1

    # Unreachable threshold raises ChaosKeyDerivationError cleanly within bounded attempts
    with pytest.raises(ChaosKeyDerivationError):
        derive_csqm_key(seed, salt, ct_sha256=ct_digest, min_le2=999.0, max_attempts=3)


def test_csqm_keystream_matches_chaos_tests_and_is_repeatable() -> None:
    """Generated CSQM keystream matches tests/chaos_tests.py::keystream and repeats bit-identically."""
    k = derive_csqm_key(b"\x77" * 32, b"\x88" * 16, ct_sha256=hashlib.sha256(b"ks-test").digest())

    ks_1 = generate_csqm_keystream(k, 2048)
    ks_2 = generate_csqm_keystream(k, 2048)
    assert ks_1 == ks_2
    assert len(ks_1) == 2048

    ref = chaos_tests.keystream(2048, p=(k.a, k.b, k.c), x0=k.x0, y0=k.y0).tobytes()
    assert ks_1 == ref

    # Verify default constructor checks reject bad bounds
    with pytest.raises(ChaosKeyDerivationError):
        CsqmKey(a=1.0, b=15.7, c=3.1, x0=0.5, y0=0.5)
    with pytest.raises(ChaosKeyDerivationError):
        CsqmKey(a=20.3, b=15.7, c=3.1, x0=0.001, y0=0.5)


@pytest.mark.slow
def test_csqm_200_random_sessions_validated_with_repo_lyapunov() -> None:
    """Across 220 random sessions, all derived CSQM keys stay inside range and hyperchaotic."""
    for idx in range(220):
        seed = os.urandom(32)
        salt = os.urandom(16)
        digest = hashlib.sha256(f"ct-{idx}".encode("ascii")).digest()
        k = derive_csqm_key(seed, salt, ct_sha256=digest)

        assert CSQM_A_RANGE[0] <= k.a <= CSQM_A_RANGE[1]
        assert CSQM_B_RANGE[0] <= k.b <= CSQM_B_RANGE[1]
        assert CSQM_C_RANGE[0] <= k.c <= CSQM_C_RANGE[1]
        assert 0.01 <= k.x0 <= 0.99
        assert 0.01 <= k.y0 <= 0.99
        assert math.isfinite(k.le1) and k.le1 > 0.0

        # Confirm every 20th key against chaos_tests.py's longer N=800 Lyapunov estimator directly
        if idx % 20 == 0:
            le_ref = np.sort(chaos_tests.lyapunov((k.a, k.b, k.c), N=800, x0=k.x0, y0=k.y0))[::-1]
            assert le_ref[0] > 1.0 and le_ref[1] > 0.5
        else:
            le1_s, le2_s = estimate_csqm_lyapunov(k.a, k.b, k.c, x0=k.x0, y0=k.y0, n_iter=150, n_burn=50)
            assert le1_s > 1.0 and le2_s > 0.5
