"""Core runtime verification primitives decoupled from offline `patchcraft.eval` suites (ARCHITECTURE_REVIEW §4.5)."""

from patchcraft.verification.holdout import (
    HoldoutPatchVerifier,
    PatchVerificationResult,
    is_test_path,
    parse_diff_stats,
)

__all__ = [
    "HoldoutPatchVerifier",
    "PatchVerificationResult",
    "is_test_path",
    "parse_diff_stats",
]
