"""Post-quantum ML-KEM (FIPS 203) key exchange and KDF package."""

from __future__ import annotations

from .exceptions import (
    BackendUnavailableError,
    ChaosKeyDerivationError,
    HeaderAuthError,
    HeaderFormatError,
    InvalidKeyError,
    PqcError,
)
from .kdf import DerivedKeys, SALT_BYTES, SUBKEY_BYTES, compute_ct_digest, derive_keys, make_salt
from .kem import (
    DEFAULT_BACKEND,
    DEFAULT_KEM_PARAM,
    PARAM_BY_ID,
    PARAM_SPECS,
    KemBackend,
    KemParamSpec,
    KyberPyBackend,
    LibOqsBackend,
    get_backend,
    liboqs_available,
    resolve_param,
)

__all__ = [
    "BackendUnavailableError",
    "ChaosKeyDerivationError",
    "DEFAULT_BACKEND",
    "DEFAULT_KEM_PARAM",
    "DerivedKeys",
    "HeaderAuthError",
    "HeaderFormatError",
    "InvalidKeyError",
    "KemBackend",
    "KemParamSpec",
    "KyberPyBackend",
    "LibOqsBackend",
    "PARAM_BY_ID",
    "PARAM_SPECS",
    "PqcError",
    "SALT_BYTES",
    "SUBKEY_BYTES",
    "compute_ct_digest",
    "derive_keys",
    "get_backend",
    "liboqs_available",
    "make_salt",
    "resolve_param",
]
