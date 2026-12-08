"""ML-KEM (FIPS 203) parameter registry, validation, and backend abstractions."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Callable, Protocol, runtime_checkable

from kyber_py.ml_kem import ML_KEM_512, ML_KEM_768, ML_KEM_1024

from .exceptions import BackendUnavailableError, InvalidKeyError

logger = logging.getLogger(__name__)

DEFAULT_KEM_PARAM = "ML-KEM-768"
DEFAULT_BACKEND = "kyber-py"
KEM_SEED_PART_BYTES = 32


@dataclass(frozen=True)
class KemParamSpec:
    """Metadata and FIPS 203 byte sizes for a supported ML-KEM parameter set."""

    name: str
    param_id: int
    nist_level: int
    ek_bytes: int
    dk_bytes: int
    ct_bytes: int
    ss_bytes: int
    oqs_name: str


PARAM_SPECS: dict[str, KemParamSpec] = {
    "ML-KEM-512": KemParamSpec(
        name="ML-KEM-512",
        param_id=1,
        nist_level=1,
        ek_bytes=800,
        dk_bytes=1632,
        ct_bytes=768,
        ss_bytes=32,
        oqs_name="ML-KEM-512",
    ),
    "ML-KEM-768": KemParamSpec(
        name="ML-KEM-768",
        param_id=2,
        nist_level=3,
        ek_bytes=1184,
        dk_bytes=2400,
        ct_bytes=1088,
        ss_bytes=32,
        oqs_name="ML-KEM-768",
    ),
    "ML-KEM-1024": KemParamSpec(
        name="ML-KEM-1024",
        param_id=3,
        nist_level=5,
        ek_bytes=1568,
        dk_bytes=3168,
        ct_bytes=1568,
        ss_bytes=32,
        oqs_name="ML-KEM-1024",
    ),
}

PARAM_BY_ID: dict[int, KemParamSpec] = {spec.param_id: spec for spec in PARAM_SPECS.values()}
_KYBER_IMPL = {
    "ML-KEM-512": ML_KEM_512,
    "ML-KEM-768": ML_KEM_768,
    "ML-KEM-1024": ML_KEM_1024,
}


def resolve_param(param: str | int | KemParamSpec = DEFAULT_KEM_PARAM) -> KemParamSpec:
    """Resolve a parameter set name, numeric ID, or spec instance into ``KemParamSpec``."""
    if isinstance(param, KemParamSpec):
        if param.name not in PARAM_SPECS or PARAM_SPECS[param.name] != param:
            raise InvalidKeyError(f"Unsupported ML-KEM parameter spec: {param!r}")
        return param
    if isinstance(param, int) and not isinstance(param, bool):
        if param not in PARAM_BY_ID:
            raise InvalidKeyError(
                f"Unknown ML-KEM parameter ID {param!r}. Valid IDs: {sorted(PARAM_BY_ID)}"
            )
        return PARAM_BY_ID[param]
    if isinstance(param, str):
        key = param.strip().upper().replace("_", "-")
        if key in PARAM_SPECS:
            return PARAM_SPECS[key]
    raise InvalidKeyError(
        f"Unsupported ML-KEM parameter set {param!r}. Expected one of {sorted(PARAM_SPECS)}"
    )


def _require_bytes(value: object, label: str, expected_len: int) -> bytes:
    """Validate byte-like inputs strictly against an exact expected byte length."""
    if not isinstance(value, (bytes, bytearray)):
        raise InvalidKeyError(f"{label} must be bytes, got {type(value).__name__}")
    raw = bytes(value)
    if len(raw) != expected_len:
        raise InvalidKeyError(
            f"Invalid {label} length: expected {expected_len} bytes, got {len(raw)}"
        )
    return raw


@runtime_checkable
class KemBackend(Protocol):
    """Protocol for ML-KEM cryptographic backends returning ``(ek, dk)`` and ``(ss, ct)``."""

    name: str

    def sizes(self, param: str | int | KemParamSpec) -> KemParamSpec:
        """Return FIPS 203 byte sizes for ``param``."""

    def keygen(
        self,
        param: str | int | KemParamSpec = DEFAULT_KEM_PARAM,
        *,
        rand_bytes: Callable[[int], bytes] | None = None,
    ) -> tuple[bytes, bytes]:
        """Generate ``(ek, dk)`` keypair."""

    def encaps(
        self,
        param: str | int | KemParamSpec,
        ek: bytes,
        *,
        rand_bytes: Callable[[int], bytes] | None = None,
    ) -> tuple[bytes, bytes]:
        """Encapsulate against ``ek`` and return ``(ss, ct)``."""

    def decaps(
        self,
        param: str | int | KemParamSpec,
        dk: bytes,
        ct: bytes,
    ) -> bytes:
        """Decapsulate ``ct`` with ``dk`` and return shared secret ``ss`` (implicit rejection)."""


class KyberPyBackend:
    """Pure-Python FIPS 203 ML-KEM backend backed by ``kyber-py``.

    Note:
        ``kyber-py`` is a reference-style pure-Python implementation and is **not**
        constant-time against timing side channels. Suitable for academic prototypes.
    """

    name = "kyber-py"

    def sizes(self, param: str | int | KemParamSpec = DEFAULT_KEM_PARAM) -> KemParamSpec:
        """Return byte sizes and FIPS 203 metadata for ``param``."""
        return resolve_param(param)

    def _impl(self, spec: KemParamSpec):
        return _KYBER_IMPL[spec.name]

    def keygen_from_seeds(
        self,
        param: str | int | KemParamSpec,
        d: bytes,
        z: bytes,
    ) -> tuple[bytes, bytes]:
        """Deterministic FIPS 203 ``ML-KEM.KeyGen_internal(d, z)`` returning ``(ek, dk)``."""
        spec = resolve_param(param)
        d_b = _require_bytes(d, "keygen seed d", KEM_SEED_PART_BYTES)
        z_b = _require_bytes(z, "keygen seed z", KEM_SEED_PART_BYTES)
        impl = self._impl(spec)
        ek, dk = impl._keygen_internal(d_b, z_b)
        if len(ek) != spec.ek_bytes or len(dk) != spec.dk_bytes:
            raise InvalidKeyError(
                f"Backend produced malformed {spec.name} keypair lengths ({len(ek)}, {len(dk)})"
            )
        logger.debug("Generated %s keypair via %s", spec.name, self.name)
        return ek, dk

    def encaps_from_seed(
        self,
        param: str | int | KemParamSpec,
        ek: bytes,
        m: bytes,
    ) -> tuple[bytes, bytes]:
        """Deterministic FIPS 203 ``ML-KEM.Encaps_internal(ek, m)`` returning ``(ss, ct)``."""
        spec = resolve_param(param)
        ek_b = _require_bytes(ek, f"{spec.name} encapsulation key", spec.ek_bytes)
        m_b = _require_bytes(m, "encaps message seed m", KEM_SEED_PART_BYTES)
        impl = self._impl(spec)
        try:
            ss, ct = impl._encaps_internal(ek_b, m_b)
        except ValueError as exc:
            raise InvalidKeyError(
                f"{spec.name} encapsulation key failed FIPS 203 validation: {exc}"
            ) from exc
        if len(ss) != spec.ss_bytes or len(ct) != spec.ct_bytes:
            raise InvalidKeyError(
                f"Backend produced unexpected {spec.name} encaps sizes ({len(ss)}, {len(ct)})"
            )
        logger.debug("Encapsulated %s secret via %s (ct=%d B)", spec.name, self.name, len(ct))
        return ss, ct

    def keygen(
        self,
        param: str | int | KemParamSpec = DEFAULT_KEM_PARAM,
        *,
        rand_bytes: Callable[[int], bytes] | None = None,
    ) -> tuple[bytes, bytes]:
        """Generate a fresh ML-KEM ``(ek, dk)`` keypair using CSPRNG or injected test RNG."""
        rng = rand_bytes if rand_bytes is not None else os.urandom
        d = rng(KEM_SEED_PART_BYTES)
        z = rng(KEM_SEED_PART_BYTES)
        return self.keygen_from_seeds(param, d, z)

    def encaps(
        self,
        param: str | int | KemParamSpec,
        ek: bytes,
        *,
        rand_bytes: Callable[[int], bytes] | None = None,
    ) -> tuple[bytes, bytes]:
        """Validate ``ek`` and encapsulate a 32-byte shared secret ``(ss, ct)``."""
        rng = rand_bytes if rand_bytes is not None else os.urandom
        m = rng(KEM_SEED_PART_BYTES)
        return self.encaps_from_seed(param, ek, m)

    def decaps(
        self,
        param: str | int | KemParamSpec,
        dk: bytes,
        ct: bytes,
    ) -> bytes:
        """Validate ``(dk, ct)`` lengths/key-hash and decapsulate shared secret ``ss``.

        Uses FIPS 203 implicit rejection: a tampered ``ct`` returns a pseudorandom ``ss``
        rather than raising; integrity checks downstream must verify the MAC.
        """
        spec = resolve_param(param)
        dk_b = _require_bytes(dk, f"{spec.name} decapsulation key", spec.dk_bytes)
        ct_b = _require_bytes(ct, f"{spec.name} ciphertext", spec.ct_bytes)
        impl = self._impl(spec)
        try:
            ss = impl.decaps(dk_b, ct_b)
        except ValueError as exc:
            raise InvalidKeyError(
                f"{spec.name} decapsulation key or ciphertext failed validation: {exc}"
            ) from exc
        if len(ss) != spec.ss_bytes:
            raise InvalidKeyError(f"Expected {spec.ss_bytes} B shared secret, got {len(ss)}")
        logger.debug("Decapsulated %s ciphertext via %s", spec.name, self.name)
        return ss


class LibOqsBackend:
    """Optional native ML-KEM backend powered by ``liboqs-python`` (``oqs``)."""

    name = "liboqs"

    def _import_oqs(self):
        try:
            import oqs  # type: ignore[import-not-found]
        except Exception as exc:  # pragma: no cover - depends on native DLL
            raise BackendUnavailableError(
                "Optional backend 'liboqs' is unavailable (could not import 'oqs')."
            ) from exc
        return oqs

    def sizes(self, param: str | int | KemParamSpec = DEFAULT_KEM_PARAM) -> KemParamSpec:
        """Return FIPS 203 parameter spec and verify support in ``liboqs``."""
        spec = resolve_param(param)
        oqs = self._import_oqs()
        enabled = oqs.get_enabled_kem_mechanisms()
        if spec.oqs_name not in enabled:
            raise BackendUnavailableError(
                f"liboqs build does not enable {spec.oqs_name!r}"
            )
        return spec

    def keygen(
        self,
        param: str | int | KemParamSpec = DEFAULT_KEM_PARAM,
        *,
        rand_bytes: Callable[[int], bytes] | None = None,
    ) -> tuple[bytes, bytes]:
        """Generate ``(ek, dk)`` using ``oqs.KeyEncapsulation``."""
        if rand_bytes is not None:
            raise BackendUnavailableError(
                "LibOqsBackend uses native OS entropy and does not accept injected rand_bytes."
            )
        spec = self.sizes(param)
        oqs = self._import_oqs()
        with oqs.KeyEncapsulation(spec.oqs_name) as kem:
            ek = bytes(kem.generate_keypair())
            dk = bytes(kem.export_secret_key())
        _require_bytes(ek, f"{spec.name} encapsulation key", spec.ek_bytes)
        _require_bytes(dk, f"{spec.name} decapsulation key", spec.dk_bytes)
        return ek, dk

    def encaps(
        self,
        param: str | int | KemParamSpec,
        ek: bytes,
        *,
        rand_bytes: Callable[[int], bytes] | None = None,
    ) -> tuple[bytes, bytes]:
        """Encapsulate against ``ek`` using ``oqs.KeyEncapsulation`` returning ``(ss, ct)``."""
        if rand_bytes is not None:
            raise BackendUnavailableError(
                "LibOqsBackend uses native OS entropy and does not accept injected rand_bytes."
            )
        spec = self.sizes(param)
        ek_b = _require_bytes(ek, f"{spec.name} encapsulation key", spec.ek_bytes)
        oqs = self._import_oqs()
        try:
            with oqs.KeyEncapsulation(spec.oqs_name) as kem:
                ct, ss = kem.encap_secret(ek_b)
        except Exception as exc:
            raise InvalidKeyError(f"liboqs encaps failed for {spec.name}: {exc}") from exc
        ss_b = _require_bytes(bytes(ss), "shared secret", spec.ss_bytes)
        ct_b = _require_bytes(bytes(ct), f"{spec.name} ciphertext", spec.ct_bytes)
        return ss_b, ct_b

    def decaps(
        self,
        param: str | int | KemParamSpec,
        dk: bytes,
        ct: bytes,
    ) -> bytes:
        """Decapsulate ``ct`` with ``dk`` using ``oqs.KeyEncapsulation``."""
        spec = self.sizes(param)
        dk_b = _require_bytes(dk, f"{spec.name} decapsulation key", spec.dk_bytes)
        ct_b = _require_bytes(ct, f"{spec.name} ciphertext", spec.ct_bytes)
        oqs = self._import_oqs()
        try:
            with oqs.KeyEncapsulation(spec.oqs_name, secret_key=dk_b) as kem:
                ss = kem.decap_secret(ct_b)
        except Exception as exc:
            raise InvalidKeyError(f"liboqs decaps failed for {spec.name}: {exc}") from exc
        return _require_bytes(bytes(ss), "shared secret", spec.ss_bytes)


def get_backend(name: str = DEFAULT_BACKEND) -> KemBackend:
    """Instantiate an ML-KEM backend by name (``'kyber-py'`` or ``'liboqs'``)."""
    normalized = name.strip().lower()
    if normalized in ("kyber-py", "kyber_py", "kyber"):
        return KyberPyBackend()
    if normalized in ("liboqs", "oqs", "liboqs-python"):
        backend = LibOqsBackend()
        backend._import_oqs()
        return backend
    raise BackendUnavailableError(
        f"Unknown KEM backend {name!r}. Supported: 'kyber-py', 'liboqs'."
    )


def liboqs_available() -> bool:
    """Return ``True`` iff optional ``oqs`` backend can be imported cleanly."""
    try:
        LibOqsBackend()._import_oqs()
    except BackendUnavailableError:
        return False
    return True
