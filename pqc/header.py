"""Compact binary key-exchange header, HMAC-SHA256 authentication, and stego border capacity."""

from __future__ import annotations

import hashlib
import hmac as std_hmac
import struct
from dataclasses import dataclass

from cryptography.hazmat.primitives import hashes, hmac as crypto_hmac

from .exceptions import HeaderAuthError, HeaderFormatError, InvalidKeyError
from .kdf import SALT_BYTES, SHA256_BYTES, SUBKEY_BYTES
from .kem import PARAM_BY_ID, PARAM_SPECS, KemParamSpec, resolve_param

HEADER_MAGIC = b"LCPQ"
HEADER_VERSION = 1
FLAG_OUT_OF_BAND_CT = 0x01
ALLOWED_FLAGS = FLAG_OUT_OF_BAND_CT

# magic(4) | version(1) | param_id(1) | flags(1) | salt(16) | payload_len(2)
_PREFIX_STRUCT = struct.Struct(">4sBBB16sH")
HEADER_PREFIX_BYTES = _PREFIX_STRUCT.size  # 25 B
HEADER_MAC_BYTES = 32
HEADER_FIXED_OVERHEAD = HEADER_PREFIX_BYTES + HEADER_MAC_BYTES  # 57 B


def _check_mac_key(mac_key: bytes) -> bytes:
    if not isinstance(mac_key, (bytes, bytearray)):
        raise InvalidKeyError(f"mac_key must be bytes, got {type(mac_key).__name__}")
    raw = bytes(mac_key)
    if len(raw) != SUBKEY_BYTES:
        raise InvalidKeyError(
            f"Invalid mac_key length: expected {SUBKEY_BYTES} bytes, got {len(raw)}"
        )
    return raw


def compute_header_mac(body: bytes, mac_key: bytes) -> bytes:
    """Compute HMAC-SHA256 over all preceding header bytes using ``cryptography``."""
    key_b = _check_mac_key(mac_key)
    h = crypto_hmac.HMAC(key_b, hashes.SHA256())
    h.update(body)
    return h.finalize()


@dataclass(frozen=True)
class KeyExchangeHeader:
    """Versioned big-endian binary key-exchange header authenticated by HMAC-SHA256.

    Wire layout::

        magic(4="LCPQ") | version(1) | kem_param_id(1) | flags(1) | salt(16)
        | payload_len(2) | payload(ct or sha256(ct)) | header_mac(32)
    """

    param: KemParamSpec
    flags: int
    salt: bytes
    payload: bytes
    header_mac: bytes
    version: int = HEADER_VERSION

    def __post_init__(self) -> None:
        if self.version != HEADER_VERSION:
            raise HeaderFormatError(f"Unsupported header version: {self.version!r}")
        if self.flags & ~ALLOWED_FLAGS:
            raise HeaderFormatError(f"Unsupported header flags: 0x{self.flags:02x}")
        if not isinstance(self.salt, (bytes, bytearray)) or len(self.salt) != SALT_BYTES:
            raise HeaderFormatError(f"Header salt must be {SALT_BYTES} bytes")
        expected_len = SHA256_BYTES if self.out_of_band else self.param.ct_bytes
        if not isinstance(self.payload, (bytes, bytearray)) or len(self.payload) != expected_len:
            raise HeaderFormatError(
                f"Header payload length mismatch for {self.param.name} "
                f"(out_of_band={self.out_of_band}): expected {expected_len}, "
                f"got {len(self.payload) if isinstance(self.payload, (bytes, bytearray)) else 'non-bytes'}"
            )
        if (
            not isinstance(self.header_mac, (bytes, bytearray))
            or len(self.header_mac) != HEADER_MAC_BYTES
        ):
            raise HeaderFormatError(f"Header MAC must be {HEADER_MAC_BYTES} bytes")

    @property
    def out_of_band(self) -> bool:
        """Whether ``ct`` is transmitted out-of-band (header carries ``SHA-256(ct)`` only)."""
        return bool(self.flags & FLAG_OUT_OF_BAND_CT)

    @property
    def ciphertext(self) -> bytes | None:
        """Embedded ciphertext bytes, or ``None`` if out-of-band."""
        return None if self.out_of_band else bytes(self.payload)

    @property
    def ct_sha256(self) -> bytes:
        """SHA-256 digest of the ML-KEM ciphertext."""
        if self.out_of_band:
            return bytes(self.payload)
        return hashlib.sha256(self.payload).digest()

    def body_bytes(self) -> bytes:
        """Return the un-MACed header prefix plus payload covered by ``header_mac``."""
        prefix = _PREFIX_STRUCT.pack(
            HEADER_MAGIC,
            self.version,
            self.param.param_id,
            self.flags,
            bytes(self.salt),
            len(self.payload),
        )
        return prefix + bytes(self.payload)

    def serialize(self) -> bytes:
        """Serialize header into compact big-endian binary bytes."""
        return self.body_bytes() + bytes(self.header_mac)

    def size_bytes(self) -> int:
        """Total serialized byte size including framing and HMAC-SHA256 tag."""
        return HEADER_FIXED_OVERHEAD + len(self.payload)

    def verify_mac(self, mac_key: bytes) -> None:
        """Verify ``header_mac`` in constant time or raise ``HeaderAuthError``."""
        expected = compute_header_mac(self.body_bytes(), mac_key)
        if not std_hmac.compare_digest(expected, bytes(self.header_mac)):
            raise HeaderAuthError(
                "Header MAC verification failed: ciphertext, header, or private key is invalid/tampered."
            )

    def resolve_ciphertext(self, sidecar_ct: bytes | None = None) -> bytes:
        """Resolve embedded or sidecar ciphertext and validate out-of-band SHA-256 binding."""
        if self.out_of_band:
            if sidecar_ct is None:
                raise HeaderFormatError(
                    "Header specifies out-of-band ciphertext, but no sidecar_ct was provided."
                )
            if not isinstance(sidecar_ct, (bytes, bytearray)):
                raise InvalidKeyError(
                    f"sidecar_ct must be bytes, got {type(sidecar_ct).__name__}"
                )
            ct_b = bytes(sidecar_ct)
            if len(ct_b) != self.param.ct_bytes:
                raise InvalidKeyError(
                    f"Invalid {self.param.name} sidecar ciphertext length: "
                    f"expected {self.param.ct_bytes}, got {len(ct_b)}"
                )
            if not std_hmac.compare_digest(hashlib.sha256(ct_b).digest(), bytes(self.payload)):
                raise HeaderAuthError(
                    "Out-of-band ciphertext SHA-256 digest does not match authenticated header."
                )
            return ct_b
        if sidecar_ct is not None:
            raise HeaderFormatError(
                "Header contains embedded ciphertext; unexpected sidecar_ct supplied."
            )
        return bytes(self.payload)

    @classmethod
    def build(
        cls,
        *,
        param: str | int | KemParamSpec,
        salt: bytes,
        ct: bytes,
        mac_key: bytes,
        embed_ct: bool = True,
    ) -> KeyExchangeHeader:
        """Construct and authenticate a ``KeyExchangeHeader`` for sender transmission."""
        spec = resolve_param(param)
        if not isinstance(ct, (bytes, bytearray)) or len(ct) != spec.ct_bytes:
            raise InvalidKeyError(
                f"Expected {spec.ct_bytes} B ciphertext for {spec.name}, "
                f"got {len(ct) if isinstance(ct, (bytes, bytearray)) else type(ct).__name__}"
            )
        flags = 0 if embed_ct else FLAG_OUT_OF_BAND_CT
        payload = bytes(ct) if embed_ct else hashlib.sha256(bytes(ct)).digest()
        if not isinstance(salt, (bytes, bytearray)) or len(salt) != SALT_BYTES:
            raise InvalidKeyError(f"salt must be {SALT_BYTES} bytes")

        draft = cls(
            param=spec,
            flags=flags,
            salt=bytes(salt),
            payload=payload,
            header_mac=b"\x00" * HEADER_MAC_BYTES,
        )
        mac = compute_header_mac(draft.body_bytes(), mac_key)
        return cls(
            param=spec,
            flags=flags,
            salt=bytes(salt),
            payload=payload,
            header_mac=mac,
        )

    @classmethod
    def parse(cls, data: bytes) -> KeyExchangeHeader:
        """Parse and structurally validate raw header bytes (before MAC/secret access)."""
        if not isinstance(data, (bytes, bytearray)):
            raise HeaderFormatError(f"Header must be bytes, got {type(data).__name__}")
        raw = bytes(data)
        if len(raw) < HEADER_FIXED_OVERHEAD + SHA256_BYTES:
            raise HeaderFormatError(
                f"Truncated key-exchange header: {len(raw)} bytes < minimum "
                f"{HEADER_FIXED_OVERHEAD + SHA256_BYTES} bytes"
            )

        magic, version, param_id, flags, salt, payload_len = _PREFIX_STRUCT.unpack_from(raw, 0)
        if magic != HEADER_MAGIC:
            raise HeaderFormatError(f"Invalid header magic {magic!r}; expected {HEADER_MAGIC!r}")
        if version != HEADER_VERSION:
            raise HeaderFormatError(
                f"Unsupported key-exchange header version {version}; expected {HEADER_VERSION}"
            )
        if param_id not in PARAM_BY_ID:
            raise HeaderFormatError(f"Unknown ML-KEM parameter ID {param_id}")
        if flags & ~ALLOWED_FLAGS:
            raise HeaderFormatError(f"Unsupported header flags byte 0x{flags:02x}")

        spec = PARAM_BY_ID[param_id]
        expected_len = SHA256_BYTES if (flags & FLAG_OUT_OF_BAND_CT) else spec.ct_bytes
        if payload_len != expected_len:
            raise HeaderFormatError(
                f"Header payload_len={payload_len} disagrees with {spec.name} "
                f"(out_of_band={bool(flags & FLAG_OUT_OF_BAND_CT)}, expected={expected_len})"
            )

        expected_total = HEADER_FIXED_OVERHEAD + payload_len
        if len(raw) != expected_total:
            raise HeaderFormatError(
                f"Header total byte length {len(raw)} does not match expected {expected_total}"
            )

        payload_end = HEADER_PREFIX_BYTES + payload_len
        payload = raw[HEADER_PREFIX_BYTES:payload_end]
        mac = raw[payload_end:]
        return cls(
            param=spec,
            flags=flags,
            salt=salt,
            payload=payload,
            header_mac=mac,
            version=version,
        )

    def __repr__(self) -> str:
        return (
            f"KeyExchangeHeader(version={self.version}, param={self.param.name!r}, "
            f"out_of_band={self.out_of_band}, size_bytes={self.size_bytes()})"
        )


def border_capacity_pixels(h: int, w: int, border_px: int) -> int:
    """Return exact pixel count of the outer ``border_px`` steganography frame."""
    if h <= 0 or w <= 0:
        raise ValueError(f"Image dimensions must be positive, got {(h, w)}")
    if border_px < 0:
        raise ValueError(f"border_px must be non-negative, got {border_px}")
    if border_px == 0:
        return 0
    inner_h = max(0, h - 2 * border_px)
    inner_w = max(0, w - 2 * border_px)
    return h * w - inner_h * inner_w


def border_capacity_bytes(h: int, w: int, border_px: int, bits_per_px: int = 1) -> int:
    """Return usable border payload capacity in whole bytes for ``bits_per_px`` LSB embedding."""
    if not 1 <= bits_per_px <= 8:
        raise ValueError(f"bits_per_px must be in [1, 8], got {bits_per_px}")
    return (border_capacity_pixels(h, w, border_px) * bits_per_px) // 8


def fits_in_border(
    header_len: int,
    polygon_bytes: int,
    hash_bytes: int,
    h: int,
    w: int,
    border_px: int,
    bits_per_px: int = 1,
) -> bool:
    """Check whether header + compressed ROI polygons + integrity hash fit in the border frame."""
    if header_len < 0 or polygon_bytes < 0 or hash_bytes < 0:
        raise ValueError("Payload byte sizes must be non-negative")
    used = header_len + polygon_bytes + hash_bytes
    return used <= border_capacity_bytes(h, w, border_px, bits_per_px=bits_per_px)


def capacity_budget_rows(
    *,
    polygon_bytes: int = 250,
    hash_bytes: int = 32,
    h: int = 512,
    w: int = 512,
    border_px: int = 8,
) -> list[dict[str, object]]:
    """Compute border steganography budget breakdown across all ML-KEM parameter sets."""
    cap_px = border_capacity_pixels(h, w, border_px)
    cap_1lsb = border_capacity_bytes(h, w, border_px, bits_per_px=1)
    cap_2lsb = border_capacity_bytes(h, w, border_px, bits_per_px=2)

    rows: list[dict[str, object]] = []
    for spec in PARAM_SPECS.values():
        for embed_ct in (True, False):
            hdr_len = HEADER_FIXED_OVERHEAD + (spec.ct_bytes if embed_ct else SHA256_BYTES)
            total = hdr_len + polygon_bytes + hash_bytes
            rows.append(
                {
                    "param": spec.name,
                    "mode": "embedded_ct" if embed_ct else "out_of_band_ct",
                    "header_bytes": hdr_len,
                    "polygon_bytes": polygon_bytes,
                    "hash_bytes": hash_bytes,
                    "total_bytes": total,
                    "border_pixels": cap_px,
                    "cap_1lsb_bytes": cap_1lsb,
                    "headroom_1lsb_bytes": cap_1lsb - total,
                    "fits_1lsb": total <= cap_1lsb,
                    "cap_2lsb_bytes": cap_2lsb,
                    "fits_2lsb": total <= cap_2lsb,
                }
            )
    return rows


def format_capacity_budget_table(
    *,
    polygon_bytes: int = 250,
    hash_bytes: int = 32,
    h: int = 512,
    w: int = 512,
    border_px: int = 8,
) -> str:
    """Format a human-readable steganography budget table for docs and CLI output."""
    rows = capacity_budget_rows(
        polygon_bytes=polygon_bytes,
        hash_bytes=hash_bytes,
        h=h,
        w=w,
        border_px=border_px,
    )
    cap1 = rows[0]["cap_1lsb_bytes"]
    cap2 = rows[0]["cap_2lsb_bytes"]
    cap_px = rows[0]["border_pixels"]
    lines = [
        f"Border budget ({h}x{w}, border_px={border_px}: {cap_px} px -> "
        f"{cap1} B @ 1 LSB/px | {cap2} B @ 2 LSB/px)",
        f"{'Param':11s} | {'Mode':14s} | {'Header':6s} | {'Poly+Hash':9s} | {'Total':6s} | {'1-LSB Headroom':14s} | {'Fits 1L/2L':10s}",
        "-" * 84,
    ]
    for r in rows:
        poly_hash = int(r["polygon_bytes"]) + int(r["hash_bytes"])
        fits_str = f"{'YES' if r['fits_1lsb'] else 'NO'} / {'YES' if r['fits_2lsb'] else 'NO'}"
        lines.append(
            f"{str(r['param']):11s} | {str(r['mode']):14s} | {int(r['header_bytes']):5d}B | "
            f"{poly_hash:8d}B | {int(r['total_bytes']):5d}B | "
            f"{int(r['headroom_1lsb_bytes']):+13d}B | {fits_str:10s}"
        )
    return "\n".join(lines)
