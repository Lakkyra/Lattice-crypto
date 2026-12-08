"""End-to-end integration tests for establish_session, recover_session, security hygiene, and CLI."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from pqc import (
    HeaderAuthError,
    HeaderFormatError,
    InvalidKeyError,
    PqcError,
    establish_session,
    generate_keypair,
    recover_session,
)
from pqc.cli import main as pqc_main


@pytest.mark.parametrize("embed_ct", [True, False])
@pytest.mark.parametrize("param_name", ["ML-KEM-512", "ML-KEM-768", "ML-KEM-1024"])
def test_session_roundtrip_key_types_and_tamper_resistance(param_name: str, embed_ct: bool) -> None:
    """Sender and receiver recover bit-identical keys/csqm; any tampering fails cleanly."""
    pub, priv = generate_keypair(param_name)

    # Works with PublicKey/PrivateKey objects as well as raw bytes
    sender = establish_session(pub, param=param_name, embed_ct=embed_ct)
    receiver = recover_session(priv, sender.header_bytes, sidecar_ct=sender.sidecar_ct)
    assert sender.keys == receiver.keys
    assert sender.csqm == receiver.csqm
    assert sender.secret_fingerprint_short == receiver.secret_fingerprint_short

    receiver_raw = recover_session(priv.dk, sender.header_bytes, sidecar_ct=sender.sidecar_ct)
    assert receiver_raw.keys == sender.keys
    assert receiver_raw.csqm == sender.csqm

    sender_raw = establish_session(pub.ek, param=param_name, embed_ct=embed_ct)
    assert recover_session(priv.dk, sender_raw.header_bytes, sidecar_ct=sender_raw.sidecar_ct).keys == sender_raw.keys

    # Tamper: flip 1 bit inside header payload / MAC / version / salt
    for byte_idx in (4, 10, 26, len(sender.header_bytes) - 1):
        tampered_hdr = bytearray(sender.header_bytes)
        tampered_hdr[byte_idx] ^= 0x01
        with pytest.raises((HeaderAuthError, HeaderFormatError)):
            recover_session(priv, bytes(tampered_hdr), sidecar_ct=sender.sidecar_ct)

    # Tamper: out-of-band sidecar ciphertext mismatch -> HeaderAuthError
    if not embed_ct and sender.sidecar_ct is not None:
        tampered_ct = bytearray(sender.sidecar_ct)
        tampered_ct[0] ^= 0x01
        with pytest.raises(HeaderAuthError):
            recover_session(priv, sender.header_bytes, sidecar_ct=bytes(tampered_ct))

    # Wrong recipient private key -> HeaderAuthError
    _, wrong_priv = generate_keypair(param_name)
    with pytest.raises(HeaderAuthError):
        recover_session(wrong_priv, sender.header_bytes, sidecar_ct=sender.sidecar_ct)

    # Mismatched param between PublicKey/PrivateKey and explicit call -> InvalidKeyError
    other_param = "ML-KEM-512" if param_name != "ML-KEM-512" else "ML-KEM-768"
    with pytest.raises(InvalidKeyError):
        establish_session(pub, param=other_param)
    _, other_priv = generate_keypair(other_param)
    with pytest.raises(InvalidKeyError):
        recover_session(other_priv, sender.header_bytes, sidecar_ct=sender.sidecar_ct)


def test_session_determinism_and_secret_hygiene() -> None:
    """Fixed RNG seed makes session deterministic and repr/str never expose secret material."""
    pub, priv = generate_keypair("ML-KEM-768", rand_bytes=lambda n: b"\x21" * n)
    s1 = establish_session(pub, rand_bytes=lambda n: b"\x42" * n)
    s2 = establish_session(pub, rand_bytes=lambda n: b"\x42" * n)
    assert s1.header_bytes == s2.header_bytes
    assert s1.keys == s2.keys
    assert s1.csqm == s2.csqm

    s_rec = recover_session(priv, s1.header_bytes)
    assert s_rec.keys == s1.keys

    # Secret bytes / CSQM floats / dk must never appear in repr or str
    secrets_hex = [
        priv.dk.hex()[:16],
        s1.keys.perm.hex()[:16],
        s1.keys.mac.hex()[:16],
        f"{s1.csqm.a:.4f}",
        f"{s1.csqm.x0:.4f}",
    ]
    for obj in (priv, s1, s1.keys, s1.csqm):
        for txt in (repr(obj), str(obj)):
            for leak in secrets_hex:
                assert leak not in txt


def test_pqc_cli_end_to_end_and_bench(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Verify keygen, encapsulate, decapsulate, info, and bench CLI flows."""
    keys_dir = tmp_path / "keys"
    hdr_path = tmp_path / "header.bin"
    hdr_oob = tmp_path / "header_oob.bin"
    ct_oob = tmp_path / "sidecar.ct"
    bench_csv = tmp_path / "bench.csv"

    # 1. keygen
    assert pqc_main(["keygen", "--param", "ML-KEM-768", "--out-dir", str(keys_dir)]) == 0
    pub_file = keys_dir / "recipient.pqpub"
    priv_file = keys_dir / "recipient.pqkey"
    assert pub_file.is_file() and priv_file.is_file()
    out_kg = capsys.readouterr().out
    assert "Fingerprint:" in out_kg

    # 2. encapsulate (embedded) -> decapsulate -> info
    assert (
        pqc_main(
            [
                "encapsulate",
                "--pub",
                str(pub_file),
                "--out",
                str(hdr_path),
                "--show-secret-fingerprint",
            ]
        )
        == 0
    )
    out_enc = capsys.readouterr().out
    assert "1145 B" in out_enc
    assert "Shared-secret SHA256[:4]:" in out_enc

    assert (
        pqc_main(
            [
                "decapsulate",
                "--priv",
                str(priv_file),
                "--header",
                str(hdr_path),
                "--show-secret-fingerprint",
            ]
        )
        == 0
    )
    out_dec = capsys.readouterr().out
    assert "OK:" in out_dec
    # Shared-secret short fingerprint must match between sender and receiver
    enc_fp = [ln for ln in out_enc.splitlines() if "SHA256[:4]" in ln][0].split(":")[-1].strip()
    dec_fp = [ln for ln in out_dec.splitlines() if "SHA256[:4]" in ln][0].split(":")[-1].strip()
    assert enc_fp == dec_fp

    assert pqc_main(["info", "--header", str(hdr_path), "--budget"]) == 0
    out_info = capsys.readouterr().out
    assert "ML-KEM-768" in out_info
    assert "2016 B @ 1 LSB/px" in out_info

    # 3. out-of-band encapsulate + decapsulate + tamper failure
    assert (
        pqc_main(
            [
                "encapsulate",
                "--pub",
                str(pub_file),
                "--out",
                str(hdr_oob),
                "--sidecar-ct",
                str(ct_oob),
            ]
        )
        == 0
    )
    assert hdr_oob.stat().st_size == 89
    assert ct_oob.stat().st_size == 1088
    assert (
        pqc_main(
            [
                "decapsulate",
                "--priv",
                str(priv_file),
                "--header",
                str(hdr_oob),
                "--sidecar-ct",
                str(ct_oob),
            ]
        )
        == 0
    )

    tampered = bytearray(hdr_path.read_bytes())
    tampered[40] ^= 0x01
    bad_hdr = tmp_path / "bad.bin"
    bad_hdr.write_bytes(bytes(tampered))
    assert pqc_main(["decapsulate", "--priv", str(priv_file), "--header", str(bad_hdr)]) == 1
    assert "FAIL:" in capsys.readouterr().err

    # 4. bench CLI -> writes CSV
    assert (
        pqc_main(
            [
                "bench",
                "--params",
                "ML-KEM-512",
                "ML-KEM-768",
                "--iters",
                "2",
                "--warmup",
                "0",
                "--out",
                str(bench_csv),
            ]
        )
        == 0
    )
    assert bench_csv.is_file()
    with bench_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["param"] for r in rows] == ["ML-KEM-512", "ML-KEM-768"]
    # Never print private key bytes in any CLI output
    priv_raw_snippet = priv_file.read_text(encoding="utf-8").splitlines()[-2][:20]
    assert priv_raw_snippet not in out_kg
    with pytest.raises(SystemExit):
        pqc_main(["--help"])
