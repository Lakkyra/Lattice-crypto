"""Deterministic mapping from ML-KEM KDF output to hyperchaotic CSQM parameters."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Callable

import numpy as np
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from .exceptions import ChaosKeyDerivationError, InvalidKeyError
from .kdf import SALT_BYTES, SHA256_BYTES, SUBKEY_BYTES
from .kem import DEFAULT_KEM_PARAM, KemParamSpec, resolve_param

# Validated hyperchaotic parameter box (verified via scripts/study_csqm_range.py across
# 294 3D grid points and 30 random initial conditions: 100% hyperchaotic, LE2 >= 2.69).
CSQM_A_RANGE: tuple[float, float] = (10.0, 50.0)
CSQM_B_RANGE: tuple[float, float] = (8.0, 40.0)
CSQM_C_RANGE: tuple[float, float] = (1.0, 15.0)
CSQM_IC_RANGE: tuple[float, float] = (0.01, 0.99)

DEFAULT_CSQM_TRANSIENT = 1000
DEFAULT_MIN_LE1 = 1.5
DEFAULT_MIN_LE2 = 1.0
MAX_CSQM_REJECTION_ATTEMPTS = 64

_LABEL_CSQM_CAND = b"lattice-crypto/v1/csqm-cand"
_TWO_POW_53 = float(1 << 53)


def _u64_to_unit_53(block: bytes) -> float:
    """Convert an 8-byte block into a uniform float in ``[0.0, 1.0)`` with 53-bit precision."""
    u53 = int.from_bytes(block, "big") >> 11
    return float(u53) / _TWO_POW_53


def _map_range(block: bytes, bounds: tuple[float, float]) -> float:
    lo, hi = bounds
    return lo + (hi - lo) * _u64_to_unit_53(block)


def csqm_step(x: float, y: float, a: float, b: float, c: float) -> tuple[float, float]:
    """Advance the 2D Coupled Sine-Quadratic Map (CSQM) by one iteration.

    Equations match ``tests/chaos_tests.py::step``::

        x_{n+1} = (b * x_n * (1 - x_n) + a * sin(pi * y_n)     + c * y_n) mod 1
        y_{n+1} = (b * y_n * (1 - y_n) + a * sin(2 * pi * x_n) + c * x_n) mod 1
    """
    xn = (b * x * (1.0 - x) + a * math.sin(math.pi * y) + c * y) % 1.0
    yn = (b * y * (1.0 - y) + a * math.sin(2.0 * math.pi * x) + c * x) % 1.0
    return xn, yn


def estimate_csqm_lyapunov(
    a: float,
    b: float,
    c: float,
    *,
    x0: float = 0.3141,
    y0: float = 0.2718,
    n_iter: int = 200,
    n_burn: int = 80,
) -> tuple[float, float]:
    """Compute ordered ``(LE1, LE2)`` finite-time Lyapunov exponents for CSQM via 2x2 QR."""
    if n_iter <= 0 or n_burn < 0:
        raise ValueError("n_iter must be > 0 and n_burn >= 0")

    x, y = float(x0), float(y0)
    q_mat = np.eye(2, dtype=np.float64)
    lyap_sum = np.zeros(2, dtype=np.float64)

    for step_idx in range(n_iter + n_burn):
        jac = np.array(
            [
                [b * (1.0 - 2.0 * x), a * math.pi * math.cos(math.pi * y) + c],
                [2.0 * a * math.pi * math.cos(2.0 * math.pi * x) + c, b * (1.0 - 2.0 * y)],
            ],
            dtype=np.float64,
        )
        q_mat, r_mat = np.linalg.qr(jac @ q_mat)
        if step_idx >= n_burn:
            diag = np.maximum(np.abs(np.diag(r_mat)), 1e-300)
            lyap_sum += np.log(diag)
        x, y = csqm_step(x, y, a, b, c)

    le_sorted = np.sort(lyap_sum / float(n_iter))[::-1]
    return float(le_sorted[0]), float(le_sorted[1])


@dataclass(frozen=True)
class CsqmKey:
    """Validated CSQM parameters and initial conditions derived from ML-KEM session keys."""

    a: float
    b: float
    c: float
    x0: float
    y0: float
    transient: int = DEFAULT_CSQM_TRANSIENT
    le1: float = 0.0
    le2: float = 0.0
    attempt_index: int = 0

    def __post_init__(self) -> None:
        for val, bounds, name in (
            (self.a, CSQM_A_RANGE, "a"),
            (self.b, CSQM_B_RANGE, "b"),
            (self.c, CSQM_C_RANGE, "c"),
            (self.x0, CSQM_IC_RANGE, "x0"),
            (self.y0, CSQM_IC_RANGE, "y0"),
        ):
            if not math.isfinite(val) or not (bounds[0] <= val <= bounds[1]):
                raise ChaosKeyDerivationError(
                    f"CSQM parameter {name}={val!r} outside validated range {bounds}"
                )
        if self.transient < 0:
            raise ChaosKeyDerivationError(f"transient must be >= 0, got {self.transient}")

    def __repr__(self) -> str:
        return (
            f"CsqmKey(<redacted params; transient={self.transient}, "
            f"attempt={self.attempt_index}>)"
        )

    def __str__(self) -> str:
        return self.__repr__()


def derive_csqm_key(
    csqm_seed: bytes,
    salt: bytes,
    *,
    ct_sha256: bytes,
    param: str | int | KemParamSpec = DEFAULT_KEM_PARAM,
    transient: int = DEFAULT_CSQM_TRANSIENT,
    min_le1: float = DEFAULT_MIN_LE1,
    min_le2: float = DEFAULT_MIN_LE2,
    max_attempts: int = MAX_CSQM_REJECTION_ATTEMPTS,
    lyap_iters: int = 200,
    lyap_burn: int = 80,
    predicate: Callable[[float, float, float, float, float], bool] | None = None,
) -> CsqmKey:
    """Deterministically map ``csqm_seed`` to validated hyperchaotic CSQM parameters.

    Uses HKDF-SHA256 with a monotonic attempt counter for deterministic rejection sampling
    so both sender and receiver converge on the exact same validated ``CsqmKey``.
    """
    if not isinstance(csqm_seed, (bytes, bytearray)) or len(csqm_seed) != SUBKEY_BYTES:
        raise InvalidKeyError(f"csqm_seed must be {SUBKEY_BYTES} bytes")
    if not isinstance(salt, (bytes, bytearray)) or len(salt) != SALT_BYTES:
        raise InvalidKeyError(f"salt must be {SALT_BYTES} bytes")
    if not isinstance(ct_sha256, (bytes, bytearray)) or len(ct_sha256) != SHA256_BYTES:
        raise InvalidKeyError(f"ct_sha256 must be {SHA256_BYTES} bytes")
    if max_attempts < 1:
        raise ChaosKeyDerivationError(f"max_attempts must be >= 1, got {max_attempts}")

    spec = resolve_param(param)
    seed_b = bytes(csqm_seed)
    salt_b = bytes(salt)
    digest_b = bytes(ct_sha256)

    for attempt in range(max_attempts):
        info = (
            _LABEL_CSQM_CAND
            + b"\x00"
            + struct.pack(">BI", spec.param_id, attempt)
            + digest_b
        )
        mat = HKDF(
            algorithm=hashes.SHA256(),
            length=40,
            salt=salt_b,
            info=info,
        ).derive(seed_b)

        a = _map_range(mat[0:8], CSQM_A_RANGE)
        b = _map_range(mat[8:16], CSQM_B_RANGE)
        c = _map_range(mat[16:24], CSQM_C_RANGE)
        x0 = _map_range(mat[24:32], CSQM_IC_RANGE)
        y0 = _map_range(mat[32:40], CSQM_IC_RANGE)

        if predicate is not None and not predicate(a, b, c, x0, y0):
            continue

        le1, le2 = estimate_csqm_lyapunov(
            a, b, c, x0=x0, y0=y0, n_iter=lyap_iters, n_burn=lyap_burn
        )
        if math.isfinite(le1) and math.isfinite(le2) and le1 >= min_le1 and le2 >= min_le2:
            return CsqmKey(
                a=a,
                b=b,
                c=c,
                x0=x0,
                y0=y0,
                transient=transient,
                le1=le1,
                le2=le2,
                attempt_index=attempt,
            )

    raise ChaosKeyDerivationError(
        f"Failed to derive hyperchaotic CSQM parameters within {max_attempts} attempts "
        f"(thresholds: LE1>={min_le1}, LE2>={min_le2})."
    )


def generate_csqm_keystream(key: CsqmKey, n_bytes: int) -> bytes:
    """Generate ``n_bytes`` CSQM keystream bytes matching ``tests/chaos_tests.py::keystream``.

    Caveat:
        Bit-exactness relies on matching IEEE-754 floating-point math/trigonometric runtime
        (same platform / Python math build). For cross-CPU fixed-point portability, see docs.
    """
    if n_bytes < 0:
        raise ValueError(f"n_bytes must be >= 0, got {n_bytes}")
    x, y = key.x0, key.y0
    for _ in range(key.transient):
        x, y = csqm_step(x, y, key.a, key.b, key.c)

    out = bytearray(n_bytes)
    for idx in range(n_bytes):
        x, y = csqm_step(x, y, key.a, key.b, key.c)
        out[idx] = int(x * 4294967296.0) & 0xFF
    return bytes(out)
