"""Official NIST ACVP FIPS 203 ML-KEM Known-Answer Tests (KAT) per parameter set."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pqc.kem import KyberPyBackend, resolve_param

KAT_FILE = Path(__file__).resolve().parent / "vectors" / "fips203_acvp_kat.json"


@pytest.mark.parametrize("param_name", ["ML-KEM-512", "ML-KEM-768", "ML-KEM-1024"])
def test_fips203_acvp_known_answer_vectors(param_name: str) -> None:
    """Verify KeyGen_internal, Encaps_internal, and Decaps against NIST ACVP FIPS 203 vectors.

    Source: ``usnistgov/ACVP-Server`` (``ML-KEM-keyGen-FIPS203`` and
    ``ML-KEM-encapDecap-FIPS203`` internalProjection JSON files).
    """
    payload = json.loads(KAT_FILE.read_text(encoding="utf-8"))
    vec = payload["vectors"][param_name]
    backend = KyberPyBackend()
    spec = resolve_param(param_name)

    # 1. Deterministic KeyGen check
    kg = vec["keygen"]
    d = bytes.fromhex(kg["d"])
    z = bytes.fromhex(kg["z"])
    ek, dk = backend.keygen_from_seeds(spec, d, z)
    assert ek == bytes.fromhex(kg["ek"])
    assert dk == bytes.fromhex(kg["dk"])

    # 2. Deterministic Encaps & Decaps check
    ed = vec["encap_decap"]
    ek_ed = bytes.fromhex(ed["ek"])
    dk_ed = bytes.fromhex(ed["dk"])
    m = bytes.fromhex(ed["m"])
    ss, ct = backend.encaps_from_seed(spec, ek_ed, m)
    assert ct == bytes.fromhex(ed["c"])
    assert ss == bytes.fromhex(ed["k"])
    assert backend.decaps(spec, dk_ed, ct) == ss
