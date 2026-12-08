"""High-level side-effect-free session establishment and recovery API."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Callable

from .csqm_key import DEFAULT_CSQM_TRANSIENT, CsqmKey, derive_csqm_key
from .exceptions import InvalidKeyError
from .header import KeyExchangeHeader
from .kdf import DerivedKeys, derive_keys, make_salt
from .kem import (
    DEFAULT_BACKEND,
    DEFAULT_KEM_PARAM,
    KemBackend,
    KemParamSpec,
    get_backend,
    resolve_param,
)
from .keyfile import PrivateKey, PublicKey


def _resolve_backend(backend: str | KemBackend) -> KemBackend:
    if isinstance(backend, str):
        return get_backend(backend)
    return backend


def generate_keypair(
    param: str | int | KemParamSpec = DEFAULT_KEM_PARAM,
    *,
    backend: str | KemBackend = DEFAULT_BACKEND,
    rand_bytes: Callable[[int], bytes] | None = None,
) -> tuple[PublicKey, PrivateKey]:
    """Generate a validated ``(PublicKey, PrivateKey)`` recipient keypair."""
    spec = resolve_param(param)
    kem = _resolve_backend(backend)
    ek, dk = kem.keygen(spec, rand_bytes=rand_bytes)
    return PublicKey(param=spec, ek=ek), PrivateKey(param=spec, dk=dk)


@dataclass(frozen=True)
class PqcSession:
    """Result of ML-KEM session establishment or recovery with redacted string output."""

    param: KemParamSpec
    keys: DerivedKeys
    csqm: CsqmKey
    header: KeyExchangeHeader
    header_bytes: bytes
    sidecar_ct: bytes | None
    secret_fingerprint_short: str

    def __repr__(self) -> str:
        return (
            f"PqcSession(param={self.param.name!r}, header_bytes={len(self.header_bytes)}B, "
            f"out_of_band={self.header.out_of_band}, keys={self.keys!r}, csqm={self.csqm!r})"
        )

    def __str__(self) -> str:
        return self.__repr__()


def establish_session(
    recipient_pub_key: bytes | PublicKey,
    *,
    param: str | int | KemParamSpec | None = None,
    embed_ct: bool = True,
    backend: str | KemBackend = DEFAULT_BACKEND,
    transient: int = DEFAULT_CSQM_TRANSIENT,
    rand_bytes: Callable[[int], bytes] | None = None,
) -> PqcSession:
    """Establish a fresh ML-KEM session key, KDF subkeys, CSQM key, and signed header."""
    if isinstance(recipient_pub_key, PublicKey):
        spec = recipient_pub_key.param
        if param is not None and resolve_param(param) != spec:
            raise InvalidKeyError(
                f"Requested param={param!r} conflicts with recipient public key {spec.name}"
            )
        ek = recipient_pub_key.ek
    else:
        spec = resolve_param(DEFAULT_KEM_PARAM if param is None else param)
        pub = PublicKey(param=spec, ek=recipient_pub_key)
        ek = pub.ek

    kem = _resolve_backend(backend)
    ss, ct = kem.encaps(spec, ek, rand_bytes=rand_bytes)
    salt = make_salt(rand_bytes=rand_bytes)

    keys = derive_keys(ss, salt, ct=ct, param=spec)
    header = KeyExchangeHeader.build(
        param=spec,
        salt=salt,
        ct=ct,
        mac_key=keys.mac,
        embed_ct=embed_ct,
    )
    csqm = derive_csqm_key(
        keys.csqm_seed,
        salt,
        ct_sha256=header.ct_sha256,
        param=spec,
        transient=transient,
    )
    ss_short = hashlib.sha256(ss).hexdigest()[:8]

    return PqcSession(
        param=spec,
        keys=keys,
        csqm=csqm,
        header=header,
        header_bytes=header.serialize(),
        sidecar_ct=None if embed_ct else ct,
        secret_fingerprint_short=ss_short,
    )


def recover_session(
    recipient_priv_key: bytes | PrivateKey,
    header_bytes: bytes,
    *,
    sidecar_ct: bytes | None = None,
    backend: str | KemBackend = DEFAULT_BACKEND,
    transient: int = DEFAULT_CSQM_TRANSIENT,
) -> PqcSession:
    """Parse header, decapsulate ciphertext, authenticate MAC, and recover identical subkeys."""
    header = KeyExchangeHeader.parse(header_bytes)
    spec = header.param

    if isinstance(recipient_priv_key, PrivateKey):
        if recipient_priv_key.param != spec:
            raise InvalidKeyError(
                f"Private key param {recipient_priv_key.param.name} does not match "
                f"header param {spec.name}"
            )
        dk = recipient_priv_key.dk
    else:
        priv = PrivateKey(param=spec, dk=recipient_priv_key)
        dk = priv.dk

    ct = header.resolve_ciphertext(sidecar_ct=sidecar_ct)
    kem = _resolve_backend(backend)
    ss = kem.decaps(spec, dk, ct)

    keys = derive_keys(ss, header.salt, ct=ct, param=spec)
    header.verify_mac(keys.mac)

    csqm = derive_csqm_key(
        keys.csqm_seed,
        header.salt,
        ct_sha256=header.ct_sha256,
        param=spec,
        transient=transient,
    )
    ss_short = hashlib.sha256(ss).hexdigest()[:8]

    return PqcSession(
        param=spec,
        keys=keys,
        csqm=csqm,
        header=header,
        header_bytes=bytes(header_bytes),
        sidecar_ct=bytes(sidecar_ct) if sidecar_ct is not None else None,
        secret_fingerprint_short=ss_short,
    )
