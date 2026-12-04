"""Command-line entry point for synthetic dataset generation."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.acquisition import run_stage4, run_stage5
from src.dataset import generate_dataset
from src.pipeline import run_stage2
from src.validation import run_stage3


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate the synthetic dataset and run numerical validation/FMC."
    )
    parser.add_argument(
        "--stage",
        required=True,
        choices=("1", "2", "3", "4", "5", "3-5"),
        help="1: geometry, 2: diagnostic FDTD, 3: validation, 4: transducers, 5: FMC, 3-5: integrated.",
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--case", type=str, help="Configured specimen ID for stage 2 (default: D00).")
    args = parser.parse_args()

    if args.stage == "1":
        if args.case is not None:
            parser.error("--case is only available for --stage 2.")
        generate_dataset(args.config)
    elif args.stage == "2":
        run_stage2(args.config, args.case)
    elif args.case is not None:
        parser.error("--case is only available for --stage 2.")
    elif args.stage == "3":
        run_stage3(args.config)
    elif args.stage == "4":
        run_stage4(args.config)
    elif args.stage == "5":
        run_stage5(args.config)
    else:
        validation = run_stage3(args.config)
        run_stage4(args.config)
        run_stage5(args.config, validation)


if __name__ == "__main__":
    main()
