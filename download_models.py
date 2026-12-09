#!/usr/bin/env python3
"""Download the tested models into library/weights/.

    python download_models.py            # SmolLM2-1.7B and Qwen2.5-1.5B
    python download_models.py --smollm2  # SmolLM2-1.7B only (the default recipient)
    python download_models.py --qwen     # Qwen2.5-1.5B only

The folders are plain Hugging Face snapshots. Any other causal LM folder in
library/weights/ also shows up in the dashboard's model menus.
"""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "library" / "weights"

MODELS = {
    "smollm2": ("HuggingFaceTB/SmolLM2-1.7B", "SmolLM2-1.7B"),
    "qwen": ("Qwen/Qwen2.5-1.5B", "Qwen2.5-1.5B"),
}
PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken", "*.py"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--smollm2", action="store_true", help="Only SmolLM2-1.7B.")
    p.add_argument("--qwen", action="store_true", help="Only Qwen2.5-1.5B.")
    args = p.parse_args()
    wanted = [k for k in MODELS if getattr(args, k)] or list(MODELS)

    from huggingface_hub import snapshot_download

    WEIGHTS.mkdir(parents=True, exist_ok=True)
    for key in wanted:
        repo, folder = MODELS[key]
        dest = WEIGHTS / folder
        print(f"{key}: {repo} -> {dest}")
        snapshot_download(repo_id=repo, local_dir=dest, allow_patterns=PATTERNS)
    print("Done.")


if __name__ == "__main__":
    main()
