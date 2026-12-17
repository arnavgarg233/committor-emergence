#!/usr/bin/env bash
set -euo pipefail

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
TMP_ROOT=$(mktemp -d "${TMPDIR:-/tmp}/committor-replay.XXXXXX")
trap 'rm -rf "$TMP_ROOT"' EXIT

export SOURCE_DATE_EPOCH=0
export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0
export MPLCONFIGDIR="$TMP_ROOT/matplotlib"

cd "$ROOT"

uv sync --locked
uv lock --check
uv run --frozen --no-sync python scripts/verify_claims.py \
  --output "$TMP_ROOT/claim_verification.json" >/dev/null
uv run --frozen --no-sync ruff check src scripts tests
uv run --frozen --no-sync ruff format --check src scripts tests
uv run --frozen --no-sync pytest -q -p no:cacheprovider | tee "$TMP_ROOT/pytest.txt"
uv run --frozen --no-sync python scripts/regenerate_results.py --check >"$TMP_ROOT/regenerated.json"
uv run --frozen --no-sync python scripts/verify_repository.py >"$TMP_ROOT/repository_checks.json"
shasum -a 256 -c results/CHECKSUMS.txt

if [ -d .git ]; then
  git diff --check
  test -z "$(git status --porcelain --untracked-files=all)"
fi

uv run --frozen --no-sync python - "$TMP_ROOT" <<'PY'
import json
import re
import sys
from pathlib import Path

tmp = Path(sys.argv[1])
claims = json.loads((tmp / "claim_verification.json").read_text())
outputs = json.loads((tmp / "regenerated.json").read_text())["outputs"]
tests = re.findall(r"(\d+) passed", (tmp / "pytest.txt").read_text())
print("claims checked:", claims["n_claims"])
print("claims passing:", claims["n_passing"])
print("tests passed:", tests[-1] if tests else 0)
print("result tables regenerated:", sum(row["path"].startswith("results/tables/") for row in outputs))
print("figures regenerated:", sum(row["path"].startswith("results/figures/") for row in outputs))
print("committor replay: PASS")
PY
