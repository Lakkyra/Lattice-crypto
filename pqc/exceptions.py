"""Custom exception hierarchy for the post-quantum key-exchange package."""

from __future__ import annotations


class PqcError(Exception):
    """Base exception for all post-quantum key-exchange errors."""


class InvalidKeyError(PqcError):
    """Raised when an encapsulation key, decapsulation key, ciphertext, or seed fails validation."""


class HeaderFormatError(PqcError):
    """Raised when a binary key-exchange header cannot be parsed or violates framing rules."""


class HeaderAuthError(PqcError):
    """Raised when header MAC authentication or out-of-band ciphertext binding fails."""


class BackendUnavailableError(PqcError):
    """Raised when the requested KEM backend (or optional native library) cannot be loaded."""


class ChaosKeyDerivationError(PqcError):
    """Raised when CSQM parameter rejection sampling exceeds its maximum attempt budget."""
