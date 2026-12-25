"""Typed exception hierarchy for CPATV v0.1."""

from __future__ import annotations


class CPATVError(Exception):
    """Base exception for all CPATV trust and control errors."""


class IdentityError(CPATVError):
    """Raised on unknown, duplicate, or unauthenticated agent identities."""


class CapabilityError(CPATVError):
    """Raised when an agent attempts an action outside its granted capabilities."""


class ReplayError(CPATVError):
    """Raised on duplicate message ID, duplicate nonce, or non-monotonic sequence."""


class ProvenanceError(CPATVError):
    """Raised on invalid provenance links, missing claims/evidence, or circular verification."""


class ValidationError(CPATVError):
    """Raised on invalid schema values, probabilities, or budgets."""


class InterventionError(CPATVError):
    """Raised on unsupported or incompatible intervention requests."""
