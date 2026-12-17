"""Recomputation of the reported numbers and rejection of altered records."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from committor_emergence.evidence.verify import VerificationError, verify_all

ROOT = Path(__file__).resolve().parents[1]


def _copy_replay_surface(destination: Path) -> Path:
    for name in ("configs", "data"):
        shutil.copytree(ROOT / name, destination / name)
    (destination / "results").mkdir()
    shutil.copytree(ROOT / "results" / "tables", destination / "results" / "tables")
    return destination


def test_claims_replay() -> None:
    report = verify_all()
    assert report["all_pass"] is True
    assert report["n_claims"] == report["n_passing"] == 94
    assert report["breakdown"] == {"foundational": 33, "carry_reset": 1, "frontier": 60}
    checked = [row for row in report["claims"] if row["checked"]]
    assert len(checked) == 94
    assert all(row["passed"] and row["checks"] > 0 for row in checked)


def test_carry_reset_parent_level_intervention_values_are_preserved() -> None:
    report = verify_all()
    row = next(claim for claim in report["claims"] if claim["id"] == "C-CARRY-RESET")
    assert row["version"] == "carry_reset"
    assert row["checks"] == 12
    results = json.loads(
        (ROOT / "results/tables/evidence/carry_reset/carry_reset_results.json").read_text()
    )
    assert results["sign_test"]["n_positive"] == 7
    assert results["sign_test"]["n_tied"] == 1
    assert results["sign_test"]["n_negative"] == 0
    assert results["sign_test"]["one_sided_sign_p"] == 9 / 256
    assert results["summary"]["mean_parent_effect"] == 0.2109375
    assert results["summary"]["median_parent_effect"] == 0.15625


@pytest.mark.parametrize(
    ("relative", "needle", "replacement"),
    [
        (
            "results/tables/evidence/foundational/core/forecast_rows.csv",
            "0.0625",
            "0.0626",
        ),
        (
            "results/tables/evidence/carry_reset/carry_reset_snapshot.json",
            '"q_hat": 0.1875',
            '"q_hat": 0.1876',
        ),
        (
            "results/tables/evidence/frontier/core/modadd_field_cache.json",
            '"q_hat": 0.0',
            '"q_hat": 0.1',
        ),
        (
            "results/tables/evidence/frontier/cascade/panel_readout_branches.json",
            '"own_outcome": 1',
            '"own_outcome": 0',
        ),
        (
            "results/tables/evidence/frontier/intervention/block_parents.csv",
            "seed_1401,1400s,1",
            "seed_1401,1400s,0",
        ),
        (
            "results/tables/evidence/frontier/heldout/wider_model_pulse.csv",
            "seed_7104,pulse,0,1",
            "seed_7104,pulse,0,0",
        ),
        (
            "results/tables/evidence/frontier/calibration/carrier_factorial_parents.csv",
            ",1,1,7,8,11011111",
            ",1,0,7,8,11011111",
        ),
        (
            "results/tables/evidence/foundational/core/s5_second_cohort.csv",
            "seed_604,init_604,1,16,0,",
            "seed_604,init_604,1,16,1,",
        ),
        (
            "results/tables/evidence/frontier/intervention/reversed_target_results.json",
            '"acquired_by_20000": false',
            '"acquired_by_20000": true',
        ),
    ],
)
def test_altered_records_are_rejected(
    tmp_path: Path, relative: str, needle: str, replacement: str
) -> None:
    replay = _copy_replay_surface(tmp_path / "replay")
    path = replay / relative
    original = path.read_text()
    assert needle in original
    path.write_text(original.replace(needle, replacement, 1))
    with pytest.raises(VerificationError, match="hash mismatch"):
        verify_all(replay)


def test_changed_expected_value_is_rejected(tmp_path: Path) -> None:
    replay = _copy_replay_surface(tmp_path / "replay")
    claims_file = replay / "results/tables/claims/foundational.json"
    payload = json.loads(claims_file.read_text())
    claim = next(claim for claim in payload["claims"] if claim["id"] == "C-PRED-CAL")
    claim["expected"]["pooled_n"] += 1
    claims_file.write_text(json.dumps(payload, indent=2) + "\n")
    with pytest.raises(VerificationError, match="pooled_n expected"):
        verify_all(replay)
