"""Cross-platform Makefile-compatible task runner for Windows and Linux."""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

from bakeoff import cli


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bakeoff task runner")
    parser.add_argument(
        "target",
        choices=[
            "setup",
            "test",
            "check",
            "data",
            "demo",
            "run",
            "sweep",
            "finetune",
            "eval",
            "evidence",
            "clean",
        ],
    )
    parser.add_argument("--arm", default="all")
    parser.add_argument("--split", default="test")
    args, extra = parser.parse_known_args(argv)
    root = Path.cwd()

    if args.target == "setup":
        return subprocess.run(["uv", "sync", "--all-groups"], cwd=root, check=False).returncode
    if args.target == "clean":
        for d in (".pytest_cache", ".ruff_cache", ".pyrefly"):
            if (root / d).exists():
                shutil.rmtree(root / d)
        return 0
    if args.target == "run":
        return cli.main(["run", "--arm", args.arm, "--split", args.split, *extra])
    if args.target == "eval":
        return cli.main(["eval", "--split", args.split, *extra])
    if args.target == "sweep":
        return cli.main(["sweep", *extra])
    return cli.main([args.target, *extra])


if __name__ == "__main__":
    raise SystemExit(main())
