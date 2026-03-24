"""Kaggle 2x T4 / Colab T4 1-command fine-tuning wrapper (fp16 + GradScaler)."""

from __future__ import annotations

import os
from pathlib import Path

from bakeoff.cli import cmd_eval, cmd_finetune
from bakeoff.data import build_and_freeze_splits
from bakeoff.memo import generate_evidence_and_memo


def main() -> int:
    root = Path.cwd()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if not (root / "data" / "manifest.json").exists():
        build_and_freeze_splits(root, include_live=False)

    model_id = os.environ.get("BAKEOFF_MODEL_ID", "Qwen/Qwen3-0.6B")
    # Turing SM75 (T4) lacks native bf16; default to fp16_lora or nf4_qlora.
    precision = os.environ.get("BAKEOFF_PRECISION", "fp16_lora")
    rc = cmd_finetune(
        root=root,
        model_id=model_id,
        precision_mode=precision,  # type: ignore[arg-type]
        seeds=(101, 202, 303),
        curve_sizes=("50", "200", "1000", "all"),
    )
    if rc != 0:
        return rc
    cmd_eval(root, split="test")
    generate_evidence_and_memo(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
