"""Command-line entry points."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from .evidence.verify import verify_all
from .regenerate import check_generated, generate


def verify_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Recompute every reported number")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    report = verify_all()
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    print(text, end="")
    return 0


def regenerate_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Regenerate the result tables and figures")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.out is not None:
        manifest = generate(args.out)
        if args.check:
            check_generated(args.out)
    else:
        with tempfile.TemporaryDirectory(prefix="committor-regenerate-") as temporary:
            generated = Path(temporary)
            manifest = generate(generated)
            if args.check:
                check_generated(generated)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0
