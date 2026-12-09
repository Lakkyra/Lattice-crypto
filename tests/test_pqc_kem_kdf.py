"""Tests for ML-KEM backend registry, validation, implicit rejection, and HKDF subkeys."""

from __future__ import annotations

import hashlib

import pytest

from pqc import (
    BackendUnavailableError,
    DEFAULT_KEM_PARAM,
    DerivedKeys,
    InvalidKeyError,
    KyberPyBackend,
    LibOqsBackend,
    PARAM_SPECS,
    PqcError,
    derive_keys,
    get_backend,
    make_salt,
    resolve_param,
)


@pytest.mark.parametrize("param_name", ["ML-KEM-512", "ML-KEM-768", "ML-KEM-1024"])
def test_kem_registry_sizes_and_roundtrip(param_name: str) -> None:
    """Every FIPS 203 parameter set produces exact sizes and identical shared secrets."""
    backend = get_backend("kyber-py")
    spec = backend.sizes(param_name)
    assert resolve_param(spec.param_id) == spec
    assert resolve_param(param_name.lower()) == spec

    ek, dk = backend.keygen(spec)
    assert len(ek) == spec.ek_bytes
    assert len(dk) == spec.dk_bytes

    ss_enc, ct = backend.encaps(spec, ek)
    assert len(ss_enc) == spec.ss_bytes == 32
    assert len(ct) == spec.ct_bytes

    ss_dec = backend.decaps(spec, dk, ct)
    assert ss_dec == ss_enc


def test_default_param_is_ml_kem_768() -> None:
    """Default parameter set is ML-KEM-768."""
    assert DEFAULT_KEM_PARAM == "ML-KEM-768"
    assert resolve_param().name == "ML-KEM-768"


def test_kem_input_validation_and_implicit_rejection() -> None:
    """Wrong key/ciphertext sizes raise InvalidKeyError; 1-bit ct flip hits implicit rejection."""
    backend = KyberPyBackend()
    spec = resolve_param("ML-KEM-768")
    ek, dk = backend.keygen(spec)
    ss, ct = backend.encaps(spec, ek)

    # Type and length validation errors -> PqcError/InvalidKeyError
    with pytest.raises(InvalidKeyError):
        backend.encaps(spec, b"\x00" * (spec.ek_bytes - 1))
    with pytest.raises(InvalidKeyError):
        backend.encaps(spec, "not-bytes")  # type: ignore[arg-type]
    with pytest.raises(InvalidKeyError):
        backend.decaps(spec, b"\x00" * (spec.dk_bytes + 1), ct)
    with pytest.raises(InvalidKeyError):
        backend.decaps(spec, dk, b"\x00" * (spec.ct_bytes - 1))

    # Corrupted modulus coefficient >= q inside ek -> InvalidKeyError
    bad_ek = bytearray(ek)
    bad_ek[0:3] = b"\xff\xff\xff"
    with pytest.raises(InvalidKeyError):
        backend.encaps(spec, bytes(bad_ek))

    # Corrupted internal H(ek) inside dk -> InvalidKeyError
    bad_dk = bytearray(dk)
    bad_dk[spec.dk_bytes - 40] ^= 0xFF
    with pytest.raises(InvalidKeyError):
        backend.decaps(spec, bytes(bad_dk), ct)

    # Unknown param or backend
    with pytest.raises(InvalidKeyError):
        resolve_param("ML-KEM-2048")
    with pytest.raises(BackendUnavailableError):
        get_backend("nonexistent-backend")

    # Implicit rejection: 1-bit flip in ct returns different 32 B secret without raising
    tampered_ct = bytearray(ct)
    tampered_ct[0] ^= 0x01
    ss_rejected = backend.decaps(spec, dk, bytes(tampered_ct))
    assert len(ss_rejected) == 32
    assert ss_rejected != ss

    # Wrong private key also yields a different secret without raising
    _, dk_other = backend.keygen(spec)
    assert backend.decaps(spec, dk_other, ct) != ss


def test_kdf_determinism_domain_separation_and_golden_vector() -> None:
    """KDF is deterministic, binds salt/param/ct, separates subkeys, and matches golden vector."""
    backend = KyberPyBackend()
    ek, dk = backend.keygen_from_seeds("ML-KEM-768", b"\x11" * 32, b"\x22" * 32)
    ss, ct = backend.encaps_from_seed("ML-KEM-768", ek, b"\x33" * 32)
    assert backend.decaps("ML-KEM-768", dk, ct) == ss
    salt = b"\x44" * 16

    keys1 = derive_keys(ss, salt, ct=ct, param="ML-KEM-768")
    keys2 = derive_keys(ss, salt, ct_sha256=hashlib.sha256(ct).digest(), param=2)
    assert keys1 == keys2

    # All 6 derived subkeys are distinct 32-byte values
    fields = (keys1.perm, keys1.diffuse, keys1.ca, keys1.mac, keys1.stego_order, keys1.csqm_seed)
    assert all(len(v) == 32 for v in fields)
    assert len(set(fields)) == 6

    # Committed golden vector from fixed seeded ML-KEM-768 exchange
    assert ss.hex() == "dea5fdd2340a17c7507d1fe5c0609bcba4190e08007d5f7f98c8fecab10bc8fa"
    assert keys1.perm.hex() == "d73dce3835556cdeb36a448d38fbd68a9e6a63a60e7e02da33d04873f12fa323"
    assert keys1.diffuse.hex() == "0d63387fb09c16021ff4171bb397fa9a1bf38e77ea6db1a4f32e3631b759996b"
    assert keys1.ca.hex() == "c3f7ef771a32631146e5ed2a70d23e16198e79c6b1bee4defe449e831146a42d"
    assert keys1.mac.hex() == "ffa5267ae7f65429df052854eb9ca65db154da4b3be01482d56d9aa094660013"
    assert keys1.stego_order.hex() == "f2ed2bc86c9d1501c9667d6672ea5ee9cf0f0c9c5fa191dbd2b8d960a7321688"
    assert keys1.csqm_seed.hex() == "b16715e74de982dd373a709171876ffcc7915f20d4f99e3ffb0ca521860c664c"

    # Changing salt or ct_sha256 alters derived keys (transcript binding)
    bad_salt = b"\x45" + salt[1:]
    assert derive_keys(ss, bad_salt, ct=ct, param="ML-KEM-768") != keys1

    bad_digest = bytearray(hashlib.sha256(ct).digest())
    bad_digest[0] ^= 0x01
    assert derive_keys(ss, salt, ct_sha256=bytes(bad_digest), param="ML-KEM-768") != keys1

    # Invalid KDF inputs raise PqcError
    with pytest.raises(PqcError):
        derive_keys(ss[:-1], salt, ct=ct)
    with pytest.raises(PqcError):
        derive_keys(ss, salt[:-1], ct=ct)
    with pytest.raises(PqcError):
        derive_keys(ss, salt)


def test_derived_keys_repr_and_str_redacted() -> None:
    """repr() and str() on DerivedKeys must never leak raw or hex key bytes."""
    keys = DerivedKeys(
        perm=b"\x01" * 32,
        diffuse=b"\x02" * 32,
        ca=b"\x03" * 32,
        mac=b"\x04" * 32,
        stego_order=b"\x05" * 32,
        csqm_seed=b"\x06" * 32,
    )
    for text in (repr(keys), str(keys)):
        assert "01010101" not in text
        assert "04040404" not in text
        assert "redacted" in text.lower()


def test_make_salt_length_and_rng_injection() -> None:
    """make_salt returns 16 bytes from OS RNG or injected deterministic RNG."""
    assert make_salt(lambda n: b"\xaa" * n) == b"\xaa" * 16
    assert len(make_salt()) == 16
    assert make_salt() != make_salt()


def test_liboqs_cross_backend_interop() -> None:
    """If liboqs-python is installed, verify cross-interoperability with kyber-py."""
    pytest.importorskip("oqs")
    kyber = KyberPyBackend()
    liboqs = LibOqsBackend()

    for param_name in PARAM_SPECS:
        ek_l, dk_l = liboqs.keygen(param_name)
        ss_k, ct_k = kyber.encaps(param_name, ek_l)
        assert liboqs.decaps(param_name, dk_l, ct_k) == ss_k

        ek_k, dk_k = kyber.keygen(param_name)
        ss_l, ct_l = liboqs.encaps(param_name, ek_k)
        assert kyber.decaps(param_name, dk_k, ct_l) == ss_l
