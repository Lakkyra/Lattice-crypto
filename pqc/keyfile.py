"""Versioned, self-describing ML-KEM public and private key files (.pqpub / .pqkey)."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

from .exceptions import InvalidKeyError
from .kem import KemParamSpec, resolve_param

KEYFILE_VERSION = 1
PUBLIC_FORMAT_TAG = "lattice-crypto-pqpub"
PRIVATE_FORMAT_TAG = "lattice-crypto-pqpriv"
PUBLIC_EXT = ".pqpub"
PRIVATE_EXT = ".pqkey"

_SCRYPT_N = 2**14
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_LEN = 32


def public_key_fingerprint(ek: bytes) -> str:
    """Compute the full lowercase SHA-256 hex fingerprint of an encapsulation key."""
    if not isinstance(ek, (bytes, bytearray)):
        raise InvalidKeyError(f"ek must be bytes, got {type(ek).__name__}")
    return hashlib.sha256(bytes(ek)).hexdigest()


def format_short_fingerprint(full_hex: str) -> str:
    """Format the first 64 bits (16 hex chars) of a fingerprint as ``xxxx:xxxx:xxxx:xxxx``."""
    prefix = full_hex[:16].lower()
    return ":".join(prefix[i : i + 4] for i in range(0, 16, 4))


def _extract_embedded_ek_from_dk(param: KemParamSpec, dk: bytes) -> bytes:
    """Extract and FIPS-203 hash-check the encapsulation key stored inside ``dk``.

    FIPS 203 ``dk = dk_pke || ek_pke || SHA3-256(ek_pke) || z``, where
    ``k = ek_bytes // 384`` so ``ek_pke`` sits at ``dk[384*k : 768*k + 32]`` and
    ``H(ek_pke)`` sits at ``dk[-64:-32]``.
    """
    k = (param.ek_bytes - 32) // 384
    ek_start = 384 * k
    ek_end = ek_start + param.ek_bytes
    ek_pke = dk[ek_start:ek_end]
    h_stored = dk[ek_end : ek_end + 32]
    if hashlib.sha3_256(ek_pke).digest() != h_stored:
        raise InvalidKeyError(
            f"Corrupted {param.name} decapsulation key: embedded H(ek) checksum failed."
        )
    return ek_pke


@dataclass(frozen=True)
class PublicKey:
    """Validated ML-KEM public encapsulation key wrapper."""

    param: KemParamSpec
    ek: bytes

    def __post_init__(self) -> None:
        if not isinstance(self.ek, (bytes, bytearray)):
            raise InvalidKeyError(f"ek must be bytes, got {type(self.ek).__name__}")
        raw = bytes(self.ek)
        if len(raw) != self.param.ek_bytes:
            raise InvalidKeyError(
                f"Invalid {self.param.name} public key length: "
                f"expected {self.param.ek_bytes} bytes, got {len(raw)}"
            )
        object.__setattr__(self, "ek", raw)

    @property
    def fingerprint_sha256(self) -> str:
        """Full 64-char hex SHA-256 fingerprint of ``ek``."""
        return public_key_fingerprint(self.ek)

    @property
    def short_fingerprint(self) -> str:
        """Grouped 16-hex-char fingerprint suitable for manual out-of-band comparison."""
        return format_short_fingerprint(self.fingerprint_sha256)

    def __repr__(self) -> str:
        return f"PublicKey(param={self.param.name!r}, fingerprint={self.short_fingerprint!r})"

    def __str__(self) -> str:
        return self.__repr__()


@dataclass(frozen=True)
class PrivateKey:
    """Validated ML-KEM private decapsulation key wrapper with redacted string output."""

    param: KemParamSpec
    dk: bytes

    def __post_init__(self) -> None:
        if not isinstance(self.dk, (bytes, bytearray)):
            raise InvalidKeyError(f"dk must be bytes, got {type(self.dk).__name__}")
        raw = bytes(self.dk)
        if len(raw) != self.param.dk_bytes:
            raise InvalidKeyError(
                f"Invalid {self.param.name} private key length: "
                f"expected {self.param.dk_bytes} bytes, got {len(raw)}"
            )
        _extract_embedded_ek_from_dk(self.param, raw)
        object.__setattr__(self, "dk", raw)

    @property
    def public_key(self) -> PublicKey:
        """Return the matching ``PublicKey`` derived directly from ``dk``."""
        return PublicKey(param=self.param, ek=_extract_embedded_ek_from_dk(self.param, self.dk))

    @property
    def fingerprint_sha256(self) -> str:
        """Full SHA-256 hex fingerprint of the corresponding public key."""
        return self.public_key.fingerprint_sha256

    @property
    def short_fingerprint(self) -> str:
        """Grouped 16-hex-char fingerprint of the corresponding public key."""
        return format_short_fingerprint(self.fingerprint_sha256)

    def __repr__(self) -> str:
        return (
            f"PrivateKey(param={self.param.name!r}, fingerprint={self.short_fingerprint!r}, "
            f"dk=<redacted {len(self.dk)}B>)"
        )

    def __str__(self) -> str:
        return self.__repr__()


def _derive_keyfile_aes_key(passphrase: str, salt: bytes, n: int, r: int, p: int) -> bytes:
    kdf = Scrypt(salt=salt, length=_SCRYPT_LEN, n=n, r=r, p=p)
    return kdf.derive(passphrase.encode("utf-8"))


def _restrict_private_permissions(path: Path) -> None:
    """Apply owner-only 0600 permissions on POSIX filesystems.

    Note: On Windows (NTFS), ``os.chmod`` only controls the read-only attribute rather than
    full ACLs; protect private key directories using Windows user permissions.
    """
    if os.name != "nt":
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)


def save_public_key(pub: PublicKey, path: str | Path) -> Path:
    """Write a ``PublicKey`` to a self-describing versioned ``.pqpub`` JSON file."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": PUBLIC_FORMAT_TAG,
        "version": KEYFILE_VERSION,
        "param": pub.param.name,
        "param_id": pub.param.param_id,
        "ek_bytes": len(pub.ek),
        "fingerprint_sha256": pub.fingerprint_sha256,
        "ek_b64": base64.b64encode(pub.ek).decode("ascii"),
    }
    dst.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return dst


def load_public_key(path: str | Path) -> PublicKey:
    """Load and strictly validate a ``.pqpub`` file."""
    src = Path(path)
    if not src.is_file():
        raise InvalidKeyError(f"Public key file not found: {src}")
    try:
        data = json.loads(src.read_text(encoding="utf-8"))
    except Exception as exc:
        raise InvalidKeyError(f"Malformed public key JSON in {src}: {exc}") from exc

    if not isinstance(data, dict) or data.get("format") != PUBLIC_FORMAT_TAG:
        raise InvalidKeyError(f"Invalid public key file format tag in {src}")
    if data.get("version") != KEYFILE_VERSION:
        raise InvalidKeyError(f"Unsupported public key file version in {src}")

    spec = resolve_param(data.get("param", ""))
    if data.get("param_id") != spec.param_id:
        raise InvalidKeyError(
            f"Public key param_id={data.get('param_id')!r} conflicts with {spec.name}"
        )
    if data.get("ek_bytes") != spec.ek_bytes:
        raise InvalidKeyError(
            f"Public key declared ek_bytes={data.get('ek_bytes')!r}, expected {spec.ek_bytes}"
        )
    try:
        ek = base64.b64decode(data["ek_b64"], validate=True)
    except Exception as exc:
        raise InvalidKeyError(f"Invalid base64 public key encoding in {src}: {exc}") from exc

    pub = PublicKey(param=spec, ek=ek)
    if data.get("fingerprint_sha256") != pub.fingerprint_sha256:
        raise InvalidKeyError(f"Public key SHA-256 fingerprint mismatch in {src}")
    return pub


def save_private_key(
    priv: PrivateKey,
    path: str | Path,
    *,
    passphrase: str | None = None,
) -> Path:
    """Write a ``PrivateKey`` to a self-describing ``.pqkey`` file (optionally scrypt+AES-GCM encrypted)."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    aad = f"{PRIVATE_FORMAT_TAG}|v{KEYFILE_VERSION}|{priv.param.name}|{priv.fingerprint_sha256}".encode("utf-8")

    if passphrase is not None:
        if not passphrase:
            raise InvalidKeyError("Passphrase cannot be an empty string; pass None for unencrypted key.")
        salt = os.urandom(16)
        nonce = os.urandom(12)
        aes_key = _derive_keyfile_aes_key(passphrase, salt, _SCRYPT_N, _SCRYPT_R, _SCRYPT_P)
        ct = AESGCM(aes_key).encrypt(nonce, priv.dk, aad)
        body: dict[str, object] = {
            "encrypted": True,
            "kdf": "scrypt",
            "kdf_params": {"n": _SCRYPT_N, "r": _SCRYPT_R, "p": _SCRYPT_P},
            "salt_b64": base64.b64encode(salt).decode("ascii"),
            "nonce_b64": base64.b64encode(nonce).decode("ascii"),
            "ciphertext_b64": base64.b64encode(ct).decode("ascii"),
        }
    else:
        body = {
            "encrypted": False,
            "dk_b64": base64.b64encode(priv.dk).decode("ascii"),
        }

    payload = {
        "format": PRIVATE_FORMAT_TAG,
        "version": KEYFILE_VERSION,
        "param": priv.param.name,
        "param_id": priv.param.param_id,
        "dk_bytes": len(priv.dk),
        "fingerprint_sha256": priv.fingerprint_sha256,
        **body,
    }
    dst.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _restrict_private_permissions(dst)
    return dst


def load_private_key(path: str | Path, *, passphrase: str | None = None) -> PrivateKey:
    """Load and validate a ``.pqkey`` file (decrypting with ``passphrase`` if protected)."""
    src = Path(path)
    if not src.is_file():
        raise InvalidKeyError(f"Private key file not found: {src}")
    try:
        data = json.loads(src.read_text(encoding="utf-8"))
    except Exception as exc:
        raise InvalidKeyError(f"Malformed private key JSON in {src}: {exc}") from exc

    if not isinstance(data, dict) or data.get("format") != PRIVATE_FORMAT_TAG:
        raise InvalidKeyError(f"Invalid private key file format tag in {src}")
    if data.get("version") != KEYFILE_VERSION:
        raise InvalidKeyError(f"Unsupported private key file version in {src}")

    spec = resolve_param(data.get("param", ""))
    if data.get("param_id") != spec.param_id:
        raise InvalidKeyError(
            f"Private key param_id={data.get('param_id')!r} conflicts with {spec.name}"
        )
    if data.get("dk_bytes") != spec.dk_bytes:
        raise InvalidKeyError(
            f"Private key declared dk_bytes={data.get('dk_bytes')!r}, expected {spec.dk_bytes}"
        )

    encrypted = bool(data.get("encrypted", False))
    if encrypted:
        if passphrase is None:
            raise InvalidKeyError(f"Private key {src} is passphrase-encrypted; pass passphrase.")
        try:
            kdf_p = data["kdf_params"]
            salt = base64.b64decode(data["salt_b64"], validate=True)
            nonce = base64.b64decode(data["nonce_b64"], validate=True)
            ct = base64.b64decode(data["ciphertext_b64"], validate=True)
            aes_key = _derive_keyfile_aes_key(
                passphrase, salt, int(kdf_p["n"]), int(kdf_p["r"]), int(kdf_p["p"])
            )
            aad = (
                f"{PRIVATE_FORMAT_TAG}|v{KEYFILE_VERSION}|{spec.name}|"
                f"{data.get('fingerprint_sha256', '')}"
            ).encode("utf-8")
            dk = AESGCM(aes_key).decrypt(nonce, ct, aad)
        except InvalidTag as exc:
            raise InvalidKeyError(f"Incorrect passphrase or tampered keyfile: {src}") from exc
        except Exception as exc:
            raise InvalidKeyError(f"Failed to decrypt private key {src}: {exc}") from exc
    else:
        try:
            dk = base64.b64decode(data["dk_b64"], validate=True)
        except Exception as exc:
            raise InvalidKeyError(f"Invalid base64 private key encoding in {src}: {exc}") from exc

    priv = PrivateKey(param=spec, dk=dk)
    if data.get("fingerprint_sha256") and data.get("fingerprint_sha256") != priv.fingerprint_sha256:
        raise InvalidKeyError(f"Private key public fingerprint mismatch in {src}")
    return priv
