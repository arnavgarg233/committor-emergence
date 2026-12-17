#!/usr/bin/env python3
"""Check file layout, checksums and the pinned environment."""

import json

from committor_emergence.repository_checks import run_all

if __name__ == "__main__":
    print(json.dumps(run_all(), indent=2, sort_keys=True))
