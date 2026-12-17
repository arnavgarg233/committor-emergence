"""Inventory of result records and their external sources."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .paths import repository_root

PROJECT_SOURCE = {
    "id": "project_generated",
    "stable_identifier": "committor-emergence results",
    "version": "1.0",
    "url": None,
    "license": "MIT",
    "license_basis": "released with this repository",
    "access_terms": "derived tables included",
    "redistribution": "released with this repository under the MIT License",
}
EXTERNAL_SOURCES = {
    "polypythias_evals": {
        "id": "polypythias_evals",
        "stable_identifier": "EleutherAI/polypythias-evals",
        "version": "0ed1e408923479f8bb89333a21f8638a3077a7ea",
        "url": "https://huggingface.co/datasets/EleutherAI/polypythias-evals/tree/0ed1e408923479f8bb89333a21f8638a3077a7ea",
        "license": "none stated",
        "license_basis": "the dataset at this revision has no dataset card and no license file",
        "access_terms": "public dataset snapshot; only derived CSV and JSON summaries are included",
        "redistribution": "derived summary statistics only; the source states no license",
    },
    "pythia_evaluations": {
        "id": "pythia_evaluations",
        "stable_identifier": "EleutherAI/pythia evals/pythia-v1",
        "version": "main@a19eecb807ec2c79a39ebf18108816e6ffffc1d5",
        "url": "https://github.com/EleutherAI/pythia/tree/a19eecb807ec2c79a39ebf18108816e6ffffc1d5/evals/pythia-v1",
        "license": "Apache-2.0",
        "license_basis": "LICENSE file of the EleutherAI/pythia repository at this revision",
        "access_terms": "public released evaluations; only derived JSON summaries are included",
        "redistribution": "derived summary statistics only; permitted under Apache-2.0 with attribution",
    },
    "datadecide_evaluations": {
        "id": "datadecide_evaluations",
        "stable_identifier": "allenai/DataDecide-eval-results split train",
        "version": "9919b5a0e61e57a85021263918fa82d6ceaee038",
        "url": "https://huggingface.co/datasets/allenai/DataDecide-eval-results/tree/9919b5a0e61e57a85021263918fa82d6ceaee038",
        "license": "ODC-BY",
        "license_basis": "license: odc-by in the dataset card at this revision",
        "access_terms": "public dataset; only derived JSON and CSV summaries are included",
        "redistribution": "derived summary statistics only; permitted under ODC-BY with attribution",
    },
    "k2_public_logs": {
        "id": "k2_public_logs",
        "stable_identifier": "LLM360 K2 per-checkpoint evaluation logs (K2 and K2-V2)",
        "version": "K2 card 400af6cd7de09fc9349cc6b5b24db20f778d5b72; K2-V2 card 0c2e25ad8b299fabf13d5d8daa9e08cac79c2d2c",
        "url": "https://huggingface.co/LLM360/K2",
        "license": "Apache-2.0 for the models; none stated for the logs",
        "license_basis": "the model cards state apache-2.0 and link the Weights and Biases logs, "
        "which carry no license of their own",
        "access_terms": "public logs; only derived JSON summaries are included",
        "redistribution": "derived summary statistics only; the source states no license",
    },
    "fineweb_edu": {
        "id": "fineweb_edu",
        "stable_identifier": "HuggingFaceFW/fineweb-edu config sample-10BT",
        "version": "main@87f09149ef4734204d70ed1d046ddc9ca3f2b8f9, the head of main when "
        "the text was streamed in July 2026 without a pinned revision",
        "url": "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
        "license": "ODC-BY",
        "license_basis": "license: odc-by in the dataset card at this revision",
        "access_terms": "public dataset; the text trained the language model upstream; "
        "no text or tokens are included",
        "redistribution": "derived summary statistics only; permitted under ODC-BY with attribution",
    },
    "pico_decoder": {
        "id": "pico_decoder",
        "stable_identifier": "pico-lm/pico-decoder-small",
        "version": "step2000=9f1ca389bbb1cc08b42a32bfe58fb818b24b3490;step3000=f2269f20ce160cf71bea0a02ccf685e126dd2dc1;step4000=10da1c98e1cd32fc61ab4ced31075c08cf699861;step5000=be2865b5;step6000=496ea478;step7000=c5bddf28",
        "url": "https://huggingface.co/pico-lm/pico-decoder-small",
        "license": "Apache-2.0",
        "license_basis": "license: apache-2.0 in the model card at main revision "
        "91945315d63fd169a5facbe87ed334b3e1d87241",
        "access_terms": "released checkpoints were used upstream; no checkpoint or model weight is included",
        "redistribution": "derived summary statistics only; permitted under Apache-2.0 with attribution",
    },
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_id(relative: str) -> str:
    if "/intervention/pico" in relative:
        return "pico_decoder"
    if "/released/datadecide" in relative:
        return "datadecide_evaluations"
    if "/released/k2" in relative or "/released/rescale_fits" in relative:
        return "k2_public_logs"
    if "/released/polypythias" in relative:
        return "polypythias_evals"
    if "/estimator/lm_" in relative:
        return "fineweb_edu"
    if "/released/onset_scaling" in relative or "/released/loso_metrics" in relative:
        return "pythia_evaluations"
    return "project_generated"


def build_manifest(root: Path | None = None) -> dict[str, Any]:
    """Inventory every committed claim input and bind it to source terms."""
    repository = (root or repository_root()).resolve()
    eligible_options = [
        repository / "configs" / "carry_reset_protocol.json",
        repository / "configs" / "frontier_protocol.json",
        *(repository / "results" / "tables" / "evidence").rglob("*"),
    ]
    files = sorted(path for path in eligible_options if path.is_file())
    entries = []
    for path in files:
        relative = str(path.relative_to(repository))
        source_id = _source_id(relative)
        source = PROJECT_SOURCE if source_id == "project_generated" else EXTERNAL_SOURCES[source_id]
        entries.append(
            {
                "path": relative,
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
                "role": "claim_protocol" if relative.startswith("configs/") else "claim_evidence",
                "source_id": source_id,
                "stable_identifier": source["stable_identifier"],
                "version": source["version"],
                "license": source["license"],
                "access_terms": source["access_terms"],
                "redistribution": source["redistribution"],
            }
        )
    return {
        "schema": "committor-emergence-data-manifest/1",
        "entry_count": len(entries),
        "total_bytes": sum(entry["bytes"] for entry in entries),
        "entries": entries,
        "sources": [PROJECT_SOURCE, *EXTERNAL_SOURCES.values()],
        "policy": "Only derived summaries of external data are included; no raw data or model weights.",
    }


def write_manifest(path: Path, root: Path | None = None) -> None:
    path.write_text(json.dumps(build_manifest(root), indent=2, sort_keys=True) + "\n")
