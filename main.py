"""Command-line entry point for synthetic dataset generation."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.acquisition import run_stage4, run_stage5
from src.dataset import generate_dataset
from src.pipeline import run_stage2
from src.metrics import run_stage7
from src.paper_figures import run_stage8
from src.reconstruction import run_stage6
from src.validation import run_stage3


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic FMC data, reconstruct it with TFM, and evaluate results."
    )
    parser.add_argument(
        "--stage",
        required=True,
        choices=("1", "2", "3", "4", "5", "3-5", "6", "7", "8", "6-8"),
        help=(
            "1: geometry, 2: diagnostic FDTD, 3: validation, 4: transducers, 5: FMC, "
            "3-5: integrated acquisition, 6: TFM, 7: quantitative metrics, "
            "8: paper figures/report, 6-8: integrated post-processing."
        ),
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
    elif args.stage == "6":
        run_stage6(args.config)
    elif args.stage == "7":
        run_stage7(args.config)
    elif args.stage == "8":
        run_stage8(args.config)
    else:
        if args.stage == "3-5":
            validation = run_stage3(args.config)
            run_stage4(args.config)
            run_stage5(args.config, validation)
        else:
            run_stage6(args.config)
            run_stage7(args.config)
            run_stage8(args.config)


if __name__ == "__main__":
    main()
