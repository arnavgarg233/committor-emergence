"""Tables and figures regenerate byte for byte."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from committor_emergence.regenerate import check_generated, generate

ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_outputs_regenerate_byte_identically(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    first_manifest = generate(first)
    second_manifest = generate(second)
    assert first_manifest["all_stages_completed"] is True
    assert second_manifest["all_stages_completed"] is True
    check_generated(first)
    check_generated(second)

    for entry in first_manifest["outputs"]:
        relative = Path(entry["path"])
        generated_relative = Path(relative.parts[1], *relative.parts[2:])
        first_path = first / generated_relative
        second_path = second / generated_relative
        stored = ROOT / relative
        assert first_path.read_bytes() == second_path.read_bytes() == stored.read_bytes()
        assert first_path.stat().st_size == entry["bytes"]
        assert _sha256(first_path) == entry["sha256"]


def test_generator_refuses_nonempty_output_directory(tmp_path: Path) -> None:
    output = tmp_path / "occupied"
    output.mkdir()
    (output / "unexpected.txt").write_text("not a generated output\n")
    with pytest.raises(ValueError, match="must be empty"):
        generate(output)
