"""Carry versus reset continuation experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
from pathlib import Path


class PendingInputError(RuntimeError):
    """A required source artifact is not complete yet."""


class InvalidInputError(ValueError):
    """A source record disagrees with the protocol."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_path(source_root: Path, relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise InvalidInputError(f"source path must be relative and contained: {relative}")
    root = source_root.resolve()
    resolved = (root / path).resolve()
    if resolved != root and root not in resolved.parents:
        raise InvalidInputError(f"source path escapes source root: {relative}")
    return resolved


def _load_json(path: Path, label: str) -> dict:
    if not path.is_file():
        raise PendingInputError(f"missing {label}: {path}")
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise InvalidInputError(f"invalid JSON in {label} {path}: {error}") from error
    if not isinstance(payload, dict):
        raise InvalidInputError(f"{label} must be a JSON object: {path}")
    return payload


def _load_protocol(protocol_path: Path) -> dict:
    protocol = _load_json(protocol_path, "protocol")
    if protocol.get("schema") != "committor-iclr2027-carry-reset-protocol/1":
        raise InvalidInputError("unexpected carry-reset protocol schema")
    try:
        selection = protocol["selection"]
        design = protocol["design"]
        sign_test = protocol["analysis"]["parent_sign_test"]
        parents = selection["parents"]
        manifests = design["source_manifests"]
        required_values = (
            protocol["source_revision"],
            protocol["source_prediction_sidecar"],
            protocol["source_prediction_sidecar_sha256"],
            selection["required_parent_count"],
            selection["parent_step"],
            design["arms"],
            design["branch_protocol"],
            design["branches_per_arm"],
            design["horizon"],
            sign_test["required_complete_parents"],
            sign_test["min_positive_parents"],
            sign_test["max_one_sided_sign_p"],
        )
        for parent in parents:
            _ = (
                parent["parent_id"],
                parent["selection_q_hat"],
                parent["source_file_sha256"],
                parent["source_checkpoint_sha256"],
                parent["endpoint_namespace"],
            )
        for manifest in manifests:
            _ = (manifest["path"], manifest["sha256"])
    except (KeyError, TypeError) as error:
        raise InvalidInputError(f"malformed carry-reset protocol: {error}") from error
    if not isinstance(parents, list) or not isinstance(manifests, list):
        raise InvalidInputError("malformed carry-reset protocol lists")
    if any(value is None for value in required_values):
        raise InvalidInputError("malformed carry-reset protocol value")
    return protocol


def _check_hash(path: Path, expected: str, label: str) -> None:
    if not path.is_file():
        raise PendingInputError(f"missing {label}: {path}")
    observed = _sha256(path)
    if observed != expected:
        raise InvalidInputError(f"{label} hash mismatch: expected {expected}, observed {observed}")


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise PendingInputError(f"missing endpoint sidecar: {path}")
    rows: list[dict] = []
    try:
        lines = path.read_text().splitlines()
    except OSError as error:
        raise InvalidInputError(f"cannot read endpoint sidecar {path}: {error}") from error
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise InvalidInputError(
                f"invalid JSON in endpoint sidecar {path}:{line_number}: {error}"
            ) from error
        if not isinstance(row, dict):
            raise InvalidInputError(f"endpoint row must be an object at {path}:{line_number}")
        rows.append(row)
    if not rows:
        raise PendingInputError(f"empty endpoint sidecar: {path}")
    return rows


def _derive_selection(protocol: dict, predictions: dict) -> list[dict]:
    selection = protocol["selection"]
    if predictions.get("checkpoint_step") != selection["parent_step"]:
        raise InvalidInputError("selection sidecar checkpoint step drift")
    if predictions.get("protocol") != "reset":
        raise InvalidInputError("selection sidecar must use the reset protocol")
    states = predictions.get("states")
    if not isinstance(states, list):
        raise InvalidInputError("selection sidecar states must be a list")
    interior = [
        state
        for state in states
        if isinstance(state, dict)
        and isinstance(state.get("q_hat"), (int, float))
        and 0.0 < float(state["q_hat"]) < 1.0
    ]
    observed_ids = [state.get("state_id") for state in interior]
    selected = selection["parents"]
    selected_ids = [state["parent_id"] for state in selected]
    if observed_ids != selected_ids:
        raise InvalidInputError(
            "selected parents are not the exact interior-state set: "
            f"observed {observed_ids}, selected {selected_ids}"
        )
    required = selection["required_parent_count"]
    if len(selected) != required:
        raise InvalidInputError(
            f"selected parent count mismatch: expected {required}, found {len(selected)}"
        )
    for source_state, selected_state in zip(interior, selected):
        if float(source_state["q_hat"]) != selected_state["selection_q_hat"]:
            raise InvalidInputError(f"{selected_state['parent_id']}: selection q_hat mismatch")
    return selected


def _load_manifests(protocol: dict, source_root: Path) -> list[tuple[Path, dict]]:
    manifests = []
    for record in protocol["design"]["source_manifests"]:
        path = _source_path(source_root, record["path"])
        _check_hash(path, record["sha256"], "source manifest")
        manifests.append((path, _load_json(path, "source manifest")))
    return manifests


def _state_endpoint_records(
    manifests: list[tuple[Path, dict]], parent_id: str, namespace: str
) -> tuple[Path, dict, dict[str, dict]]:
    expected_experiment = {
        "X28": "x28_moment_decomp",
        "X28B": "x28b_moment_cube",
    }.get(namespace)
    if expected_experiment is None:
        raise InvalidInputError(f"{parent_id}: unknown endpoint namespace {namespace}")
    matches = []
    for manifest_path, manifest in manifests:
        if manifest.get("experiment") != expected_experiment:
            continue
        for state in manifest.get("states", []):
            if state.get("state_id") == parent_id:
                matches.append((manifest_path, manifest, state))
    if len(matches) != 1:
        raise InvalidInputError(
            f"{parent_id}: expected one {namespace} state manifest, found {len(matches)}"
        )
    manifest_path, manifest, state = matches[0]
    if manifest.get("branch_protocol") != "carry":
        raise InvalidInputError(f"{parent_id}: source manifest branch protocol drift")
    records = state.get("hybrids") if namespace == "X28" else state.get("corners")
    key = "variant" if namespace == "X28" else "corner"
    if not isinstance(records, list):
        raise InvalidInputError(f"{parent_id}: endpoint records are missing")
    by_arm = {record.get(key): record for record in records}
    if len(by_arm) != len(records):
        raise InvalidInputError(f"{parent_id}: duplicate endpoint records")
    return manifest_path, state, by_arm


def _validate_endpoint(
    parent: dict, arm: str, state: dict, endpoint: dict, parent_step: int
) -> None:
    parent_id = parent["parent_id"]
    if state.get("checkpoint_step") != parent_step:
        raise InvalidInputError(f"{parent_id}: checkpoint step drift")
    manifest_file_hash = state.get("source_file_sha256")
    if manifest_file_hash is not None and manifest_file_hash != parent["source_file_sha256"]:
        raise InvalidInputError(f"{parent_id}: source file hash drift in manifest")
    source_sha = state.get("source_sha256")
    if source_sha != parent["source_checkpoint_sha256"]:
        raise InvalidInputError(f"{parent_id}: source checkpoint hash drift")

    zero = arm == "reset_full"
    for field in ("zero_m", "zero_v", "zero_t"):
        if endpoint.get(field) is not zero:
            raise InvalidInputError(f"{parent_id} {arm}: endpoint {field} drift")
    if parent["endpoint_namespace"] == "X28B":
        for field in ("carry_m", "carry_v", "carry_t"):
            if endpoint.get(field) is not (not zero):
                raise InvalidInputError(f"{parent_id} {arm}: endpoint {field} drift")
    if arm == "carry_full":
        if endpoint.get("sha256") != source_sha:
            raise InvalidInputError(f"{parent_id}: carry-full is not the source state")
        if endpoint.get("sha256_equals_source") is not True:
            raise InvalidInputError(f"{parent_id}: carry-full source identity drift")
    else:
        if endpoint.get("sha256") == source_sha:
            raise InvalidInputError(f"{parent_id}: reset-full equals the source state")
        if endpoint.get("sha256_equals_source") is not False:
            raise InvalidInputError(f"{parent_id}: reset-full source identity drift")


def _validate_rows(
    rows: list[dict],
    *,
    tag: str,
    checkpoint_sha: str,
    parent_step: int,
    branches: int,
    horizon: int,
    protocol: str,
) -> dict:
    if any(type(row.get("branch")) is not int for row in rows):
        raise InvalidInputError(f"{tag}: branch must be an integer")
    ordered = sorted(rows, key=lambda row: row["branch"])
    observed_branches = [row["branch"] for row in ordered]
    expected_branches = list(range(branches))
    if observed_branches != expected_branches:
        raise InvalidInputError(f"{tag}: expected branches 0 through {branches - 1} exactly once")
    identity = {
        "state_id": tag,
        "checkpoint_step": parent_step,
        "checkpoint_sha256": checkpoint_sha,
        "horizon": horizon,
        "B": branches,
        "protocol": protocol,
    }
    config_hashes = set()
    seeds = []
    outcomes = []
    seed0s = set()
    for row in ordered:
        mismatches = {
            field: {"observed": row.get(field), "expected": value}
            for field, value in identity.items()
            if row.get(field) != value
        }
        if mismatches:
            raise InvalidInputError(f"{tag}: identity mismatch {mismatches}")
        if not isinstance(row.get("config_hash"), str) or not row["config_hash"]:
            raise InvalidInputError(f"{tag}: invalid config hash")
        config_hashes.add(row["config_hash"])
        seed = row.get("seed")
        if not isinstance(seed, int):
            raise InvalidInputError(f"{tag}: branch seed must be an integer")
        seeds.append(seed)
        seed0s.add(seed - row["branch"])
        acquired = row.get("icl_acquired")
        if not isinstance(acquired, bool) or row.get("grokked") is not acquired:
            raise InvalidInputError(f"{tag}: invalid or inconsistent outcome alias")
        outcomes.append(acquired)
    if len(config_hashes) != 1:
        raise InvalidInputError(f"{tag}: mixed config hashes")
    if len(seed0s) != 1 or len(set(seeds)) != branches:
        raise InvalidInputError(f"{tag}: seeds are not one unique contiguous block")
    return {
        "tag": tag,
        "checkpoint_sha256": checkpoint_sha,
        "config_hash": config_hashes.pop(),
        "seed0": seed0s.pop(),
        "seeds": seeds,
        "k": sum(outcomes),
        "B": branches,
        "q_hat": sum(outcomes) / branches,
        "rows": ordered,
    }


def collect_source(
    protocol_path: Path | str,
    source_root: Path | str,
    sidecar_root: Path | str | None = None,
) -> dict:
    """Check the source records and return a compact snapshot."""
    protocol_path = Path(protocol_path)
    source_root = Path(source_root)
    sidecar_root = Path(sidecar_root) if sidecar_root is not None else None
    protocol = _load_protocol(protocol_path)
    predictions_path = _source_path(source_root, protocol["source_prediction_sidecar"])
    _check_hash(
        predictions_path,
        protocol["source_prediction_sidecar_sha256"],
        "selection sidecar",
    )
    predictions = _load_json(predictions_path, "selection sidecar")
    parents = _derive_selection(protocol, predictions)
    manifests = _load_manifests(protocol, source_root)
    design = protocol["design"]

    snapshot_parents = []
    for parent in parents:
        parent_id = parent["parent_id"]
        manifest_path, state, endpoints = _state_endpoint_records(
            manifests, parent_id, parent["endpoint_namespace"]
        )
        source_checkpoint = _source_path(source_root, state["source_ckpt"])
        _check_hash(
            source_checkpoint,
            parent["source_file_sha256"],
            f"{parent_id} source checkpoint",
        )
        arms = {}
        for arm in design["arms"]:
            endpoint = endpoints.get(arm)
            if endpoint is None:
                raise InvalidInputError(f"{parent_id}: missing {arm} endpoint record")
            _validate_endpoint(parent, arm, state, endpoint, protocol["selection"]["parent_step"])
            tag = endpoint.get("tag")
            if not isinstance(tag, str) or not tag:
                raise InvalidInputError(f"{parent_id} {arm}: invalid endpoint tag")
            sidecar = manifest_path.parent / "committors" / tag / f"{tag}_branches.jsonl"
            sidecar_origin = "source"
            if not sidecar.is_file() and sidecar_root is not None:
                override = _source_path(sidecar_root, f"{tag}/{tag}_branches.jsonl")
                if override.is_file():
                    sidecar = override
                    sidecar_origin = "completion_override"
            rows = _read_jsonl(sidecar)
            arms[arm] = _validate_rows(
                rows,
                tag=tag,
                checkpoint_sha=endpoint["sha256"],
                parent_step=protocol["selection"]["parent_step"],
                branches=design["branches_per_arm"],
                horizon=design["horizon"],
                protocol=design["branch_protocol"],
            )
            arms[arm]["sidecar_origin"] = sidecar_origin
            arms[arm]["sidecar_sha256"] = _sha256(sidecar)
        if arms["carry_full"]["config_hash"] != arms["reset_full"]["config_hash"]:
            raise InvalidInputError(f"{parent_id}: config hashes differ across arms")
        carry_seeds = set(arms["carry_full"]["seeds"])
        reset_seeds = set(arms["reset_full"]["seeds"])
        if carry_seeds & reset_seeds:
            raise InvalidInputError(f"{parent_id}: overlapping branch seeds across arms")
        snapshot_parents.append(
            {
                "parent_id": parent_id,
                "selection_q_hat": parent["selection_q_hat"],
                "source_checkpoint_sha256": parent["source_checkpoint_sha256"],
                "arms": arms,
            }
        )

    return {
        "schema": "committor-iclr2027-carry-reset-snapshot/1",
        "status": "complete",
        "protocol_sha256": _sha256(protocol_path),
        "source_revision": protocol["source_revision"],
        "parents": snapshot_parents,
    }


def exact_one_sided_sign_p(n_positive: int, n_total: int) -> float:
    """Fair-sign probability of at least ``n_positive`` positives."""
    if n_total <= 0 or not 0 <= n_positive <= n_total:
        raise ValueError("invalid exact sign-test counts")
    return sum(math.comb(n_total, value) for value in range(n_positive, n_total + 1)) / 2**n_total


def parent_sign_test(effects: list[float], min_positive: int, max_one_sided_sign_p: float) -> dict:
    """Parent-level sign test; ties count as failures."""
    n_positive = sum(effect > 0 for effect in effects)
    n_negative = sum(effect < 0 for effect in effects)
    n_tied = len(effects) - n_positive - n_negative
    sign_p = exact_one_sided_sign_p(n_positive, len(effects))
    return {
        "passes": (n_positive >= min_positive and sign_p <= max_one_sided_sign_p),
        "n_parents": len(effects),
        "n_positive": n_positive,
        "n_tied": n_tied,
        "n_negative": n_negative,
        "one_sided_sign_p": sign_p,
        "min_positive_parents": min_positive,
        "max_one_sided_sign_p": max_one_sided_sign_p,
        "unit": "parent",
        "tie_rule": "zero and negative effects are failures",
    }


def _validate_snapshot_arm(
    arm: dict, *, parent_id: str, branches: int, horizon: int, parent_step: int, protocol: str
) -> dict:
    required = {"tag", "checkpoint_sha256", "rows", "seeds", "k", "B", "q_hat"}
    missing = sorted(required - set(arm))
    if missing:
        raise InvalidInputError(f"{parent_id}: snapshot arm missing fields {missing}")
    checked = _validate_rows(
        arm["rows"],
        tag=arm["tag"],
        checkpoint_sha=arm["checkpoint_sha256"],
        parent_step=parent_step,
        branches=branches,
        horizon=horizon,
        protocol=protocol,
    )
    for field in ("seeds", "k", "B", "q_hat"):
        if arm[field] != checked[field]:
            raise InvalidInputError(f"{parent_id}: snapshot arm {field} mismatch")
    return checked


def score_snapshot(protocol_path: Path | str, snapshot: dict) -> dict:
    """Revalidate a complete snapshot and score only at the parent level."""
    protocol_path = Path(protocol_path)
    protocol = _load_protocol(protocol_path)
    protocol_hash = _sha256(protocol_path)
    if snapshot.get("schema") != "committor-iclr2027-carry-reset-snapshot/1":
        raise InvalidInputError("unexpected carry-reset snapshot schema")
    if snapshot.get("status") != "complete":
        raise PendingInputError("carry-reset snapshot is not complete")
    if snapshot.get("protocol_sha256") != protocol_hash:
        raise InvalidInputError("snapshot protocol hash mismatch")

    expected_ids = [row["parent_id"] for row in protocol["selection"]["parents"]]
    observed_ids = [row.get("parent_id") for row in snapshot.get("parents", [])]
    if observed_ids != expected_ids:
        raise InvalidInputError(f"snapshot parent roster drift: {observed_ids} != {expected_ids}")
    required_count = protocol["analysis"]["parent_sign_test"]["required_complete_parents"]
    if len(observed_ids) != required_count:
        raise InvalidInputError(
            f"snapshot requires {required_count} complete parents, found {len(observed_ids)}"
        )

    design = protocol["design"]
    parent_rows = []
    effects = []
    for parent in snapshot["parents"]:
        parent_id = parent["parent_id"]
        arms = parent.get("arms", {})
        if set(arms) != set(design["arms"]):
            raise InvalidInputError(f"{parent_id}: snapshot arm pair is incomplete")
        checked = {
            arm: _validate_snapshot_arm(
                arms[arm],
                parent_id=f"{parent_id} {arm}",
                branches=design["branches_per_arm"],
                horizon=design["horizon"],
                parent_step=protocol["selection"]["parent_step"],
                protocol=design["branch_protocol"],
            )
            for arm in design["arms"]
        }
        if checked["carry_full"]["config_hash"] != checked["reset_full"]["config_hash"]:
            raise InvalidInputError(f"{parent_id}: config hashes differ across arms")
        if set(checked["carry_full"]["seeds"]) & set(checked["reset_full"]["seeds"]):
            raise InvalidInputError(f"{parent_id}: overlapping branch seeds across arms")
        effect = checked["carry_full"]["q_hat"] - checked["reset_full"]["q_hat"]
        effects.append(effect)
        parent_rows.append(
            {
                "parent_id": parent_id,
                "selection_q_hat": parent["selection_q_hat"],
                "carry_full": {
                    "k": checked["carry_full"]["k"],
                    "B": checked["carry_full"]["B"],
                    "q_hat": checked["carry_full"]["q_hat"],
                },
                "reset_full": {
                    "k": checked["reset_full"]["k"],
                    "B": checked["reset_full"]["B"],
                    "q_hat": checked["reset_full"]["q_hat"],
                },
                "effect": effect,
                "positive": effect > 0,
            }
        )

    spec = protocol["analysis"]["parent_sign_test"]
    sign_test = parent_sign_test(
        effects,
        spec["min_positive_parents"],
        spec["max_one_sided_sign_p"],
    )
    return {
        "schema": "committor-iclr2027-carry-reset-results/1",
        "status": "complete",
        "protocol_sha256": protocol_hash,
        "design": {
            "n_parents": len(parent_rows),
            "branches_per_arm": design["branches_per_arm"],
            "horizon": design["horizon"],
            "branch_protocol": design["branch_protocol"],
            "parent_unit": "independently trained state",
        },
        "parents": parent_rows,
        "summary": {
            "mean_parent_effect": statistics.fmean(effects),
            "median_parent_effect": statistics.median(effects),
        },
        "sign_test": sign_test,
        "passes_sign_test": sign_test["passes"],
    }


def _json_bytes(payload: dict) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()


def _write_pair_atomic(
    snapshot_path: Path, snapshot_bytes: bytes, results_path: Path, results_bytes: bytes
) -> None:
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot_tmp = snapshot_path.with_name(snapshot_path.name + ".tmp")
    results_tmp = results_path.with_name(results_path.name + ".tmp")
    try:
        snapshot_tmp.write_bytes(snapshot_bytes)
        results_tmp.write_bytes(results_bytes)
        os.replace(snapshot_tmp, snapshot_path)
        os.replace(results_tmp, results_path)
    finally:
        snapshot_tmp.unlink(missing_ok=True)
        results_tmp.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument(
        "--sidecar-root",
        type=Path,
        default=None,
        help="read a locally completed sidecar only when its original source file is absent",
    )
    parser.add_argument("--snapshot-out", type=Path, required=True)
    parser.add_argument("--results-out", type=Path, required=True)
    args = parser.parse_args(argv)

    try:
        snapshot = collect_source(args.protocol, args.source_root, args.sidecar_root)
        results = score_snapshot(args.protocol, snapshot)
    except (PendingInputError, InvalidInputError) as error:
        print(json.dumps({"status": "not_scored", "error": str(error)}), file=sys.stderr)
        return 2

    snapshot_bytes = _json_bytes(snapshot)
    results["snapshot_sha256"] = hashlib.sha256(snapshot_bytes).hexdigest()
    results_bytes = _json_bytes(results)
    _write_pair_atomic(args.snapshot_out, snapshot_bytes, args.results_out, results_bytes)
    print(json.dumps(results["sign_test"], indent=2, sort_keys=True))
    return 0 if results["sign_test"]["passes"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
