"""CLI entrypoint for ML-KEM key generation, encapsulation, inspection, and benchmarks."""

from __future__ import annotations

import argparse
import csv
import io
import statistics
import sys
import time
from pathlib import Path
from typing import Sequence

from .csqm_key import derive_csqm_key
from .exceptions import PqcError
from .header import (
    KeyExchangeHeader,
    format_capacity_budget_table,
)
from .kdf import derive_keys, make_salt
from .kem import DEFAULT_BACKEND, DEFAULT_KEM_PARAM, PARAM_SPECS, get_backend, resolve_param
from .keyfile import (
    PRIVATE_EXT,
    PUBLIC_EXT,
    load_private_key,
    load_public_key,
    save_private_key,
    save_public_key,
)
from .session import establish_session, generate_keypair, recover_session


def _write_text_retry(path: Path, text: str, retries: int = 8, delay_s: float = 0.2) -> None:
    """Write UTF-8 text with brief retries to handle transient Windows/OneDrive file locks."""
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        try:
            path.write_text(text, encoding="utf-8")
            return
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(delay_s)


def _cmd_keygen(args: argparse.Namespace) -> int:
    pub, priv = generate_keypair(args.param, backend=args.backend)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pub_path = save_public_key(pub, out_dir / f"{args.prefix}{PUBLIC_EXT}")
    priv_path = save_private_key(priv, out_dir / f"{args.prefix}{PRIVATE_EXT}", passphrase=args.passphrase)
    print(f"Generated {pub.param.name} keypair (NIST Level {pub.param.nist_level})")
    print(f"  Public key : {pub_path} ({len(pub.ek)} B)")
    print(f"  Private key: {priv_path} ({len(priv.dk)} B, encrypted={args.passphrase is not None})")
    print(f"  Fingerprint: {pub.short_fingerprint} (SHA-256: {pub.fingerprint_sha256})")
    return 0


def _cmd_encapsulate(args: argparse.Namespace) -> int:
    pub = load_public_key(args.pub)
    embed_ct = args.sidecar_ct is None
    session = establish_session(pub, embed_ct=embed_ct, backend=args.backend)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(session.header_bytes)

    print(f"Encapsulated session with {session.param.name}")
    print(f"  Recipient fingerprint : {pub.short_fingerprint}")
    print(f"  Header output         : {out_path} ({len(session.header_bytes)} B)")
    if session.sidecar_ct is not None and args.sidecar_ct is not None:
        sidecar_path = Path(args.sidecar_ct)
        sidecar_path.parent.mkdir(parents=True, exist_ok=True)
        sidecar_path.write_bytes(session.sidecar_ct)
        print(f"  Out-of-band ciphertext: {sidecar_path} ({len(session.sidecar_ct)} B)")
    if args.show_secret_fingerprint:
        print(f"  Shared-secret SHA256[:4]: {session.secret_fingerprint_short}")
    return 0


def _cmd_decapsulate(args: argparse.Namespace) -> int:
    try:
        priv = load_private_key(args.priv, passphrase=args.passphrase)
        hdr_bytes = Path(args.header).read_bytes()
        sidecar_bytes = Path(args.sidecar_ct).read_bytes() if args.sidecar_ct else None
        session = recover_session(priv, hdr_bytes, sidecar_ct=sidecar_bytes, backend=args.backend)
    except (PqcError, OSError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    print(f"OK: authenticated {session.param.name} header ({len(session.header_bytes)} B)")
    print(f"  Recipient fingerprint : {priv.short_fingerprint}")
    print(f"  Out-of-band ct        : {session.header.out_of_band}")
    if args.show_secret_fingerprint:
        print(f"  Shared-secret SHA256[:4]: {session.secret_fingerprint_short}")
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    hdr_bytes = Path(args.header).read_bytes()
    hdr = KeyExchangeHeader.parse(hdr_bytes)
    print("ML-KEM KeyExchangeHeader")
    print(f"  Version     : {hdr.version}")
    print(f"  Param set   : {hdr.param.name} (id={hdr.param.param_id}, NIST Level {hdr.param.nist_level})")
    print(f"  Out-of-band : {hdr.out_of_band}")
    print(f"  Total size  : {hdr.size_bytes()} B (payload={len(hdr.payload)} B)")
    print(f"  Salt (hex)  : {hdr.salt.hex()}")
    print(f"  CT SHA-256  : {hdr.ct_sha256.hex()}")
    print(f"  HMAC-SHA256 : {hdr.header_mac.hex()}")
    if args.budget:
        print()
        print(format_capacity_budget_table())
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    backend = get_backend(args.backend)
    iters = max(1, int(args.iters))
    warmup = max(0, int(args.warmup))
    param_names = [resolve_param(p).name for p in args.params]

    rows: list[dict[str, object]] = []
    print(f"Benchmarking ML-KEM ({backend.name}, iters={iters}, warmup={warmup}):")
    for pname in param_names:
        spec = resolve_param(pname)
        for _ in range(warmup):
            ek, dk = backend.keygen(spec)
            ss, ct = backend.encaps(spec, ek)
            _ = backend.decaps(spec, dk, ct)

        kg_ms: list[float] = []
        enc_ms: list[float] = []
        dec_ms: list[float] = []
        drv_ms: list[float] = []

        for _ in range(iters):
            t0 = time.perf_counter()
            ek, dk = backend.keygen(spec)
            kg_ms.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            ss, ct = backend.encaps(spec, ek)
            enc_ms.append((time.perf_counter() - t1) * 1000.0)

            t2 = time.perf_counter()
            ss_dec = backend.decaps(spec, dk, ct)
            dec_ms.append((time.perf_counter() - t2) * 1000.0)

            salt = make_salt()
            t3 = time.perf_counter()
            keys = derive_keys(ss_dec, salt, ct=ct, param=spec)
            hdr = KeyExchangeHeader.build(param=spec, salt=salt, ct=ct, mac_key=keys.mac)
            _ = derive_csqm_key(keys.csqm_seed, salt, ct_sha256=hdr.ct_sha256, param=spec)
            drv_ms.append((time.perf_counter() - t3) * 1000.0)

        def _mean_std(vals: list[float]) -> tuple[float, float]:
            m = statistics.mean(vals)
            s = statistics.stdev(vals) if len(vals) > 1 else 0.0
            return m, s

        kg_m, kg_s = _mean_std(kg_ms)
        enc_m, enc_s = _mean_std(enc_ms)
        dec_m, dec_s = _mean_std(dec_ms)
        drv_m, drv_s = _mean_std(drv_ms)
        rows.append(
            {
                "backend": backend.name,
                "param": spec.name,
                "nist_level": spec.nist_level,
                "ek_bytes": spec.ek_bytes,
                "dk_bytes": spec.dk_bytes,
                "ct_bytes": spec.ct_bytes,
                "iters": iters,
                "keygen_mean_ms": round(kg_m, 4),
                "keygen_std_ms": round(kg_s, 4),
                "encaps_mean_ms": round(enc_m, 4),
                "encaps_std_ms": round(enc_s, 4),
                "decaps_mean_ms": round(dec_m, 4),
                "decaps_std_ms": round(dec_s, 4),
                "derive_mean_ms": round(drv_m, 4),
                "derive_std_ms": round(drv_s, 4),
            }
        )
        print(
            f"  {spec.name:11s} | keygen={kg_m:6.2f}±{kg_s:4.2f}ms | "
            f"encaps={enc_m:6.2f}±{enc_s:4.2f}ms | decaps={dec_m:6.2f}±{dec_s:4.2f}ms | "
            f"kdf+csqm={drv_m:5.2f}±{drv_s:4.2f}ms"
        )

    out_csv = Path(args.out)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    _write_text_retry(out_csv, buf.getvalue())
    print(f"Wrote benchmark CSV to {out_csv}")
    print()
    print(format_capacity_budget_table())
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct CLI parser for ``python -m pqc``."""
    parser = argparse.ArgumentParser(
        prog="python -m pqc",
        description="Post-quantum ML-KEM (FIPS 203) key exchange & CSQM parameter derivation CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_kg = sub.add_parser("keygen", help="Generate recipient ML-KEM keypair (.pqpub / .pqkey).")
    p_kg.add_argument("--param", default=DEFAULT_KEM_PARAM, help="ML-KEM-512|ML-KEM-768|ML-KEM-1024.")
    p_kg.add_argument("--out-dir", default="keys", help="Output directory for keyfiles (default: keys).")
    p_kg.add_argument("--prefix", default="recipient", help="Filename stem (default: recipient).")
    p_kg.add_argument("--passphrase", default=None, help="Optional passphrase to encrypt .pqkey.")
    p_kg.add_argument("--backend", default=DEFAULT_BACKEND, help="KEM backend (kyber-py|liboqs).")
    p_kg.set_defaults(func=_cmd_keygen)

    p_enc = sub.add_parser("encapsulate", help="Encapsulate a session key and write signed header.")
    p_enc.add_argument("--pub", required=True, help="Path to recipient .pqpub file.")
    p_enc.add_argument("--out", required=True, help="Output path for binary header (.bin).")
    p_enc.add_argument("--sidecar-ct", default=None, help="Optional path for out-of-band ct.")
    p_enc.add_argument("--backend", default=DEFAULT_BACKEND, help="KEM backend (kyber-py|liboqs).")
    p_enc.add_argument(
        "--show-secret-fingerprint",
        action="store_true",
        help="Print first 4 bytes of SHA-256(ss) for verification.",
    )
    p_enc.set_defaults(func=_cmd_encapsulate)

    p_dec = sub.add_parser("decapsulate", help="Decapsulate and verify header MAC.")
    p_dec.add_argument("--priv", required=True, help="Path to recipient .pqkey file.")
    p_dec.add_argument("--header", required=True, help="Path to binary key-exchange header.")
    p_dec.add_argument("--sidecar-ct", default=None, help="Optional out-of-band ct file.")
    p_dec.add_argument("--passphrase", default=None, help="Passphrase if .pqkey is encrypted.")
    p_dec.add_argument("--backend", default=DEFAULT_BACKEND, help="KEM backend (kyber-py|liboqs).")
    p_dec.add_argument(
        "--show-secret-fingerprint",
        action="store_true",
        help="Print first 4 bytes of SHA-256(ss) for verification.",
    )
    p_dec.set_defaults(func=_cmd_decapsulate)

    p_info = sub.add_parser("info", help="Inspect binary key-exchange header without secrets.")
    p_info.add_argument("--header", required=True, help="Path to binary key-exchange header.")
    p_info.add_argument("--budget", action="store_true", help="Also print border capacity table.")
    p_info.set_defaults(func=_cmd_info)

    p_bench = sub.add_parser("bench", help="Benchmark ML-KEM + KDF + CSQM derivation latencies.")
    p_bench.add_argument(
        "--params",
        nargs="+",
        default=list(PARAM_SPECS.keys()),
        help="Parameter sets to benchmark.",
    )
    p_bench.add_argument("--iters", type=int, default=20, help="Measured iterations per parameter set.")
    p_bench.add_argument("--warmup", type=int, default=2, help="Warmup iterations.")
    p_bench.add_argument("--backend", default=DEFAULT_BACKEND, help="KEM backend (kyber-py|liboqs).")
    p_bench.add_argument("--out", default="eval_results/pqc_bench.csv", help="Output CSV path.")
    p_bench.set_defaults(func=_cmd_bench)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return int(args.func(args))
    except PqcError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
