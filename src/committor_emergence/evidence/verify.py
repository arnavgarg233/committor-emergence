"""Recompute each reported number from its records and compare."""

from __future__ import annotations

import hashlib
import inspect
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ..paths import contained_path, repository_root
from . import derive
from . import derive_attention as _derive_attention
from . import derive_blocks as _derive_blocks
from . import derive_cohorts as _derive_cohorts
from . import derive_comparators as _derive_comparators
from . import derive_core as _derive_core
from . import derive_efficiency as _derive_efficiency
from . import derive_extensions as _derive_extensions
from . import derive_frontier as _derive_frontier
from . import derive_heldout as _derive_heldout
from . import derive_intervention as _derive_intervention
from . import derive_released as _derive_released
from . import derive_representation as _derive_representation
from . import derive_rerun as _derive_rerun
from .carry_reset import score_snapshot

CHECKED_STATUSES = {"main", "appendix", "scope"}
EXPECTED_COUNTS = {
    "claims": 94,
    "checked": 94,
    "foundational": 33,
    "carry_reset": 1,
    "frontier": 60,
}
DEFAULT_TOLERANCE = 1e-12

# imported for their register() calls
_DERIVATION_MODULES = (
    _derive_attention,
    _derive_blocks,
    _derive_cohorts,
    _derive_comparators,
    _derive_core,
    _derive_efficiency,
    _derive_extensions,
    _derive_heldout,
    _derive_intervention,
    _derive_released,
    _derive_representation,
    _derive_frontier,
    _derive_rerun,
)


class VerificationError(RuntimeError):
    """A record, claim file or recomputed value did not match."""


@dataclass(frozen=True)
class ClaimResult:
    id: str
    version: str
    status: str
    checked: bool
    passed: bool
    checks: int
    evidence_sha256: dict[str, str]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _numbers_match(expected: Any, actual: Any, tolerance: float) -> bool:
    if isinstance(expected, bool) or isinstance(actual, bool):
        return expected is actual
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        if isinstance(expected, int) and isinstance(actual, int):
            return expected == actual
        return abs(float(expected) - float(actual)) <= tolerance
    if isinstance(expected, list) and isinstance(actual, (list, tuple)):
        return len(expected) == len(actual) and all(
            _numbers_match(left, right, tolerance)
            for left, right in zip(expected, actual, strict=True)
        )
    return expected == actual


def _load_claims(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text())
    claims = payload.get("claims")
    if not isinstance(claims, list):
        raise VerificationError(f"claim file has no claims list: {path.name}")
    return claims


def _manifest_hashes(root: Path) -> dict[str, str]:
    payload = json.loads((root / "data" / "manifest.json").read_text())
    entries = payload.get("entries", [])
    rows = {entry["path"]: entry for entry in entries}
    if len(rows) != len(entries):
        raise VerificationError("data manifest contains duplicate paths")
    return {path: row["sha256"] for path, row in rows.items()}


def _checked_evidence(
    repository: Path,
    data_root: Path,
    relative: str,
    expected_hashes: dict[str, str],
) -> tuple[Path, str]:
    path = contained_path(data_root, relative)
    if not path.is_file():
        raise VerificationError(f"missing evidence: {relative}")
    manifest_name = str(path.relative_to(repository))
    expected = expected_hashes.get(manifest_name)
    if expected is None:
        raise VerificationError(f"evidence is absent from data manifest: {manifest_name}")
    observed = sha256(path)
    if observed != expected:
        raise VerificationError(f"evidence hash mismatch: {manifest_name}")
    return path, observed


def _verify_claim(
    claim: dict[str, Any],
    *,
    version: str,
    repository: Path,
    data_root: Path,
    expected_hashes: dict[str, str],
    source_root: Path | None = None,
) -> ClaimResult:
    claim_id = claim.get("id")
    status = claim.get("status")
    if not isinstance(claim_id, str) or not claim_id.startswith("C-"):
        raise VerificationError(f"invalid claim identifier in {version}")
    checked = status in CHECKED_STATUSES
    evidence_hashes: dict[str, str] = {}
    if not checked:
        return ClaimResult(claim_id, version, str(status), False, True, 0, evidence_hashes)

    artifacts = claim.get("artifacts")
    expected_values = claim.get("expected")
    derivation_name = claim.get("derivation")
    if not artifacts or not isinstance(expected_values, dict) or not derivation_name:
        raise VerificationError(f"{claim_id}: claim is missing inputs, expected values or analysis")

    for declared in artifacts:
        relative = declared.split(":", 1)[1] if version == "frontier" else declared
        _path, digest = _checked_evidence(repository, data_root, relative, expected_hashes)
        evidence_hashes[declared] = digest

    try:
        function = derive.get(derivation_name)
    except KeyError as error:
        raise VerificationError(f"{claim_id}: {error}") from error
    kwargs: dict[str, Path] = {}
    if "source_root" in inspect.signature(function).parameters:
        kwargs["source_root"] = source_root or data_root
    try:
        actual = function(data_root, claim, **kwargs)
    except Exception as error:
        raise VerificationError(
            f"{claim_id}: derivation raised {type(error).__name__}: {error}"
        ) from error

    tolerances = claim.get("tolerance", {})
    for field, expected in expected_values.items():
        if field not in actual:
            raise VerificationError(f"{claim_id}: derivation omitted {field}")
        tolerance = float(tolerances.get(field, DEFAULT_TOLERANCE))
        if not _numbers_match(expected, actual[field], tolerance):
            raise VerificationError(
                f"{claim_id}: {field} expected {expected!r}, observed {actual[field]!r}"
            )
    return ClaimResult(
        claim_id,
        version,
        str(status),
        True,
        True,
        len(expected_values),
        dict(sorted(evidence_hashes.items())),
    )


def _verify_carry_reset(
    repository: Path, claim: dict[str, Any], expected_hashes: dict[str, str]
) -> ClaimResult:
    protocol = repository / "configs" / "carry_reset_protocol.json"
    evidence_root = repository / "results" / "tables" / "evidence" / "carry_reset"
    snapshot_path = evidence_root / "carry_reset_snapshot.json"
    results_path = evidence_root / "carry_reset_results.json"
    hashes = {}
    for path in (protocol, snapshot_path, results_path):
        relative = str(path.relative_to(repository))
        expected = expected_hashes.get(relative)
        observed = sha256(path)
        if expected is None or observed != expected:
            raise VerificationError(
                f"carry_reset input hash mismatch or missing manifest row: {relative}"
            )
        hashes[relative] = observed

    snapshot = json.loads(snapshot_path.read_text())
    replayed = score_snapshot(protocol, snapshot)
    replayed["snapshot_sha256"] = sha256(snapshot_path)
    committed = json.loads(results_path.read_text())
    if replayed != committed:
        raise VerificationError("carry_reset carry-reset result does not match exact replay")

    sign_test = committed["sign_test"]
    summary = committed["summary"]
    actual = {
        "n_parents": sign_test["n_parents"],
        "n_positive": sign_test["n_positive"],
        "n_tied": sign_test["n_tied"],
        "n_negative": sign_test["n_negative"],
        "one_sided_sign_p": sign_test["one_sided_sign_p"],
        "mean_parent_effect": summary["mean_parent_effect"],
        "median_parent_effect": summary["median_parent_effect"],
        "carry_acquisitions": sum(row["carry_full"]["k"] for row in committed["parents"]),
        "reset_acquisitions": sum(row["reset_full"]["k"] for row in committed["parents"]),
        "branches_per_arm": committed["design"]["branches_per_arm"],
        "horizon": committed["design"]["horizon"],
        "passes": sign_test["passes"],
    }
    if actual != claim["expected"] or committed.get("passes_sign_test") is not True:
        raise VerificationError("carry-reset claim values drifted")
    return ClaimResult(
        claim["id"],
        "carry_reset",
        claim["status"],
        True,
        True,
        len(actual),
        dict(sorted(hashes.items())),
    )


def verify_all(root: Path | None = None) -> dict[str, Any]:
    """Recompute every claim and compare it with its expected values."""
    repository = (root or repository_root()).resolve()
    hashes = _manifest_hashes(repository)
    claims_root = repository / "results" / "tables" / "claims"
    foundational_claims = _load_claims(claims_root / "foundational.json")
    carry_reset_claims = _load_claims(claims_root / "carry_reset.json")
    frontier_claims = _load_claims(claims_root / "frontier.json")
    merged = foundational_claims + carry_reset_claims + frontier_claims
    ids = [claim.get("id") for claim in merged]
    if len(ids) != len(set(ids)):
        raise VerificationError("claim files contain duplicate identifiers")

    observed_counts = {
        "claims": len(merged),
        "checked": sum(claim.get("status") in CHECKED_STATUSES for claim in merged),
        "foundational": sum(
            claim.get("status") in CHECKED_STATUSES for claim in foundational_claims
        ),
        "carry_reset": sum(claim.get("status") in CHECKED_STATUSES for claim in carry_reset_claims),
        "frontier": sum(claim.get("status") in CHECKED_STATUSES for claim in frontier_claims),
    }
    if observed_counts != EXPECTED_COUNTS:
        raise VerificationError(f"unexpected claim counts: {observed_counts}")
    source_root = repository / "results" / "tables" / "evidence" / "foundational"
    frontier_root = repository / "results" / "tables" / "evidence" / "frontier"
    results = [
        _verify_claim(
            claim,
            version="foundational",
            repository=repository,
            data_root=source_root,
            expected_hashes=hashes,
        )
        for claim in foundational_claims
    ]
    results.append(_verify_carry_reset(repository, carry_reset_claims[0], hashes))
    results.extend(
        _verify_claim(
            claim,
            version="frontier",
            repository=repository,
            data_root=frontier_root,
            expected_hashes=hashes,
            source_root=frontier_root,
        )
        for claim in frontier_claims
    )
    passing = sum(result.checked and result.passed for result in results)
    if passing != EXPECTED_COUNTS["checked"]:
        raise VerificationError(f"unexpected number of passing claims: {passing}")
    return {
        "schema": "committor-emergence-claim-verification/1",
        "all_pass": True,
        "n_claims": EXPECTED_COUNTS["claims"],
        "n_passing": passing,
        "breakdown": {
            "foundational": EXPECTED_COUNTS["foundational"],
            "carry_reset": EXPECTED_COUNTS["carry_reset"],
            "frontier": EXPECTED_COUNTS["frontier"],
        },
        "claims": [asdict(result) for result in results],
    }
