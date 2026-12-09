"""HKDF-SHA256 domain-separated key schedule with transcript binding."""

from __future__ import annotations

import hashlib
import os
import struct
from dataclasses import dataclass
from typing import Callable

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from .exceptions import InvalidKeyError
from .kem import DEFAULT_KEM_PARAM, KemParamSpec, resolve_param

SALT_BYTES = 16
SUBKEY_BYTES = 32
SHA256_BYTES = 32

LABEL_CSQM_PERM = b"lattice-crypto/v1/csqm-perm"
LABEL_CSQM_DIFFUSE = b"lattice-crypto/v1/csqm-diffuse"
LABEL_CA = b"lattice-crypto/v1/ca"
LABEL_MAC = b"lattice-crypto/v1/mac"
LABEL_STEGO_ORDER = b"lattice-crypto/v1/stego-order"
LABEL_CSQM_SEED = b"lattice-crypto/v1/csqm-seed"


def _check_bytes(value: object, name: str, expected_len: int) -> bytes:
    if not isinstance(value, (bytes, bytearray)):
        raise InvalidKeyError(f"{name} must be bytes, got {type(value).__name__}")
    out = bytes(value)
    if len(out) != expected_len:
        raise InvalidKeyError(
            f"Invalid {name} length: expected {expected_len} bytes, got {len(out)}"
        )
    return out


def make_salt(rand_bytes: Callable[[int], bytes] | None = None) -> bytes:
    """Generate a fresh 16-byte random salt using ``os.urandom`` or injected test RNG."""
    rng = rand_bytes if rand_bytes is not None else os.urandom
    return _check_bytes(rng(SALT_BYTES), "KDF salt", SALT_BYTES)


def compute_ct_digest(ct: bytes) -> bytes:
    """Compute SHA-256 transcript digest of an ML-KEM ciphertext."""
    if not isinstance(ct, (bytes, bytearray)):
        raise InvalidKeyError(f"ct must be bytes, got {type(ct).__name__}")
    return hashlib.sha256(bytes(ct)).digest()


def _hkdf_expand_label(
    ss: bytes,
    salt: bytes,
    label: bytes,
    transcript_ctx: bytes,
    length: int = SUBKEY_BYTES,
) -> bytes:
    """Derive a domain-separated subkey using HKDF-SHA256."""
    info = label + b"\x00" + transcript_ctx
    return HKDF(
        algorithm=hashes.SHA256(),
        length=length,
        salt=salt,
        info=info,
    ).derive(ss)


@dataclass(frozen=True)
class DerivedKeys:
    """32-byte domain-separated subkeys derived from an ML-KEM shared secret."""

    perm: bytes
    diffuse: bytes
    ca: bytes
    mac: bytes
    stego_order: bytes
    csqm_seed: bytes

    def __post_init__(self) -> None:
        for field_name in ("perm", "diffuse", "ca", "mac", "stego_order", "csqm_seed"):
            _check_bytes(getattr(self, field_name), f"DerivedKeys.{field_name}", SUBKEY_BYTES)

    def __repr__(self) -> str:
        return (
            "DerivedKeys(perm=<redacted 32B>, diffuse=<redacted 32B>, ca=<redacted 32B>, "
            "mac=<redacted 32B>, stego_order=<redacted 32B>, csqm_seed=<redacted 32B>)"
        )

    def __str__(self) -> str:
        return self.__repr__()


def derive_keys(
    ss: bytes,
    salt: bytes,
    *,
    ct: bytes | None = None,
    ct_sha256: bytes | None = None,
    param: str | int | KemParamSpec = DEFAULT_KEM_PARAM,
) -> DerivedKeys:
    """Derive all 32-byte subkeys from ``ss`` using HKDF-SHA256 and transcript binding.

    Exactly one of ``ct`` or ``ct_sha256`` must be provided so every derived subkey is
    cryptographically bound to ``(param_id, SHA-256(ct))``.
    """
    spec = resolve_param(param)
    ss_b = _check_bytes(ss, "shared secret", spec.ss_bytes)
    salt_b = _check_bytes(salt, "KDF salt", SALT_BYTES)

    if (ct is None) == (ct_sha256 is None):
        raise InvalidKeyError("Provide exactly one of 'ct' or 'ct_sha256' for transcript binding.")

    if ct is not None:
        ct_b = _check_bytes(ct, f"{spec.name} ciphertext", spec.ct_bytes)
        ct_digest = hashlib.sha256(ct_b).digest()
    else:
        ct_digest = _check_bytes(ct_sha256, "ct_sha256", SHA256_BYTES)

    transcript_ctx = struct.pack(">B", spec.param_id) + ct_digest

    return DerivedKeys(
        perm=_hkdf_expand_label(ss_b, salt_b, LABEL_CSQM_PERM, transcript_ctx),
        diffuse=_hkdf_expand_label(ss_b, salt_b, LABEL_CSQM_DIFFUSE, transcript_ctx),
        ca=_hkdf_expand_label(ss_b, salt_b, LABEL_CA, transcript_ctx),
        mac=_hkdf_expand_label(ss_b, salt_b, LABEL_MAC, transcript_ctx),
        stego_order=_hkdf_expand_label(ss_b, salt_b, LABEL_STEGO_ORDER, transcript_ctx),
        csqm_seed=_hkdf_expand_label(ss_b, salt_b, LABEL_CSQM_SEED, transcript_ctx),
    )
