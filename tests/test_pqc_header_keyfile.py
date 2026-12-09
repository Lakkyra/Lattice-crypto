"""Tests for binary KeyExchangeHeader, stego border budget math, and .pqpub/.pqkey files."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from pqc import (
    FLAG_OUT_OF_BAND_CT,
    HEADER_FIXED_OVERHEAD,
    HeaderAuthError,
    HeaderFormatError,
    InvalidKeyError,
    KeyExchangeHeader,
    KyberPyBackend,
    PARAM_SPECS,
    PqcError,
    PrivateKey,
    PublicKey,
    border_capacity_bytes,
    border_capacity_pixels,
    derive_keys,
    fits_in_border,
    format_capacity_budget_table,
    load_private_key,
    load_public_key,
    make_salt,
    resolve_param,
    save_private_key,
    save_public_key,
)


@pytest.mark.parametrize("embed_ct", [True, False])
@pytest.mark.parametrize("param_name", ["ML-KEM-512", "ML-KEM-768", "ML-KEM-1024"])
def test_header_roundtrip_and_tamper_detection(param_name: str, embed_ct: bool) -> None:
    """Header roundtrips cleanly and rejects single-bit tampering in ct, salt, mac, or version."""
    backend = KyberPyBackend()
    spec = resolve_param(param_name)
    ek, dk = backend.keygen(spec)
    ss, ct = backend.encaps(spec, ek)
    salt = make_salt()
    keys = derive_keys(ss, salt, ct=ct, param=spec)

    hdr = KeyExchangeHeader.build(
        param=spec,
        salt=salt,
        ct=ct,
        mac_key=keys.mac,
        embed_ct=embed_ct,
    )
    raw = hdr.serialize()
    assert hdr.size_bytes() == len(raw)
    assert len(raw) == HEADER_FIXED_OVERHEAD + (spec.ct_bytes if embed_ct else 32)

    parsed = KeyExchangeHeader.parse(raw)
    assert parsed == hdr
    parsed.verify_mac(keys.mac)
    resolved_ct = parsed.resolve_ciphertext(sidecar_ct=None if embed_ct else ct)
    assert resolved_ct == ct

    # Flip 1 bit in MAC -> HeaderAuthError
    bad_mac = bytearray(raw)
    bad_mac[-1] ^= 0x01
    with pytest.raises(HeaderAuthError):
        KeyExchangeHeader.parse(bytes(bad_mac)).verify_mac(keys.mac)

    # Flip 1 bit in salt (changes MAC) -> HeaderAuthError
    bad_salt = bytearray(raw)
    bad_salt[10] ^= 0x01
    p_salt = KeyExchangeHeader.parse(bytes(bad_salt))
    keys_salt = derive_keys(ss, p_salt.salt, ct=ct, param=spec)
    with pytest.raises(HeaderAuthError):
        p_salt.verify_mac(keys_salt.mac)

    # Flip 1 bit in version -> HeaderFormatError cleanly
    bad_ver = bytearray(raw)
    bad_ver[4] ^= 0x01
    with pytest.raises(HeaderFormatError):
        KeyExchangeHeader.parse(bytes(bad_ver))

    # Flip 1 bit in ct (embedded or sidecar) -> HeaderAuthError via implicit rejection or digest mismatch
    tampered_ct = bytearray(ct)
    tampered_ct[0] ^= 0x01
    if embed_ct:
        bad_ct_raw = bytearray(raw)
        bad_ct_raw[25] ^= 0x01
        p_ct = KeyExchangeHeader.parse(bytes(bad_ct_raw))
        ss_rej = backend.decaps(spec, dk, p_ct.resolve_ciphertext())
        keys_rej = derive_keys(ss_rej, p_ct.salt, ct=p_ct.resolve_ciphertext(), param=spec)
        with pytest.raises(HeaderAuthError):
            p_ct.verify_mac(keys_rej.mac)
    else:
        with pytest.raises(HeaderAuthError):
            parsed.resolve_ciphertext(sidecar_ct=bytes(tampered_ct))


def test_header_malformed_fuzz_never_leaks_raw_struct_or_index_errors() -> None:
    """Malformed, truncated, random, and oversize header inputs raise clean PqcError."""
    backend = KyberPyBackend()
    spec = resolve_param("ML-KEM-768")
    ek, _ = backend.keygen(spec)
    ss, ct = backend.encaps(spec, ek)
    salt = make_salt()
    keys = derive_keys(ss, salt, ct=ct, param=spec)
    valid = KeyExchangeHeader.build(param=spec, salt=salt, ct=ct, mac_key=keys.mac).serialize()

    bad_inputs: list[bytes] = [
        b"",
        b"LCPQ",
        valid[:50],
        valid + b"\x00",
        b"BAD!" + valid[4:],
        os.urandom(32),
        os.urandom(128),
    ]
    # Corrupted param_id, unsupported flags, and inconsistent payload length
    bad_param = bytearray(valid)
    bad_param[5] = 99
    bad_inputs.append(bytes(bad_param))

    bad_flags = bytearray(valid)
    bad_flags[6] = 0x80 | FLAG_OUT_OF_BAND_CT
    bad_inputs.append(bytes(bad_flags))

    bad_len = bytearray(valid)
    bad_len[23] = 0x00
    bad_len[24] = 0x10
    bad_inputs.append(bytes(bad_len))

    for blob in bad_inputs:
        with pytest.raises(HeaderFormatError):
            KeyExchangeHeader.parse(blob)

    with pytest.raises(HeaderFormatError):
        KeyExchangeHeader.parse(12345)  # type: ignore[arg-type]


def test_border_stego_capacity_helpers_and_budget_table() -> None:
    """Verify exact 16,128 px / 2,016 B math for 512x512 border_px=8 and budget table."""
    assert border_capacity_pixels(512, 512, 8) == 16_128
    assert border_capacity_bytes(512, 512, 8, bits_per_px=1) == 2_016
    assert border_capacity_bytes(512, 512, 8, bits_per_px=2) == 4_032

    hdr_768 = HEADER_FIXED_OVERHEAD + PARAM_SPECS["ML-KEM-768"].ct_bytes  # 1,145 B
    assert hdr_768 == 1145
    assert fits_in_border(hdr_768, 250, 32, 512, 512, 8, bits_per_px=1) is True

    hdr_1024 = HEADER_FIXED_OVERHEAD + PARAM_SPECS["ML-KEM-1024"].ct_bytes  # 1,625 B
    # 1,625 + 380 + 32 = 2,037 > 2,016 at 1 LSB/px, but fits at 2 LSB/px or out-of-band (89 B)
    assert fits_in_border(hdr_1024, 380, 32, 512, 512, 8, bits_per_px=1) is False
    assert fits_in_border(hdr_1024, 380, 32, 512, 512, 8, bits_per_px=2) is True
    assert fits_in_border(89, 380, 32, 512, 512, 8, bits_per_px=1) is True

    table = format_capacity_budget_table()
    assert "16128 px" in table
    assert "2016 B @ 1 LSB/px" in table
    assert "ML-KEM-768" in table


def test_keyfile_roundtrip_passphrase_and_validation(tmp_path: Path) -> None:
    """Public/private key files save/load cleanly and reject length or param mismatches."""
    backend = KyberPyBackend()
    spec = resolve_param("ML-KEM-768")
    ek, dk = backend.keygen(spec)
    pub = PublicKey(param=spec, ek=ek)
    priv = PrivateKey(param=spec, dk=dk)

    assert pub.fingerprint_sha256 == priv.fingerprint_sha256
    assert pub.short_fingerprint == priv.short_fingerprint
    assert dk.hex()[:16] not in repr(priv)
    assert dk.hex()[:16] not in str(priv)

    pub_path = save_public_key(pub, tmp_path / "recipient.pqpub")
    priv_path = save_private_key(priv, tmp_path / "recipient.pqkey")
    assert load_public_key(pub_path) == pub
    assert load_private_key(priv_path) == priv

    if os.name != "nt":
        assert stat.S_IMODE(priv_path.stat().st_mode) == 0o600

    # Passphrase-protected private key roundtrip + wrong/missing passphrase errors
    enc_path = save_private_key(priv, tmp_path / "recipient_enc.pqkey", passphrase="correct horse battery")
    with pytest.raises(InvalidKeyError):
        load_private_key(enc_path)
    with pytest.raises(InvalidKeyError):
        load_private_key(enc_path, passphrase="wrong passphrase")
    assert load_private_key(enc_path, passphrase="correct horse battery") == priv

    # Refuse loading when declared param mismatches encoded key bytes
    pub_json = json.loads(pub_path.read_text(encoding="utf-8"))
    pub_json["param"] = "ML-KEM-512"
    pub_json["param_id"] = 1
    bad_pub_path = tmp_path / "bad_param.pqpub"
    bad_pub_path.write_text(json.dumps(pub_json), encoding="utf-8")
    with pytest.raises(InvalidKeyError):
        load_public_key(bad_pub_path)

    priv_json = json.loads(priv_path.read_text(encoding="utf-8"))
    priv_json["param"] = "ML-KEM-1024"
    priv_json["param_id"] = 3
    bad_priv_path = tmp_path / "bad_param.pqkey"
    bad_priv_path.write_text(json.dumps(priv_json), encoding="utf-8")
    with pytest.raises(InvalidKeyError):
        load_private_key(bad_priv_path)

    with pytest.raises(PqcError):
        load_public_key(tmp_path / "missing.pqpub")
