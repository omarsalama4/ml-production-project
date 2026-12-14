"""Entry point: `python run.py train` or `python run.py predict --input FILE.csv`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from production_app.config import ConfigError
from production_app.logging_config import get_logger, setup_logging
from production_app.main import init_app, run_prediction, run_training
from production_app.model_service import InvalidInputError, ModelNotFoundError

logger = get_logger("run")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Breast cancer classifier")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("train", help="train, evaluate and save the pipeline")
    predict_parser = commands.add_parser("predict", help="predict with the saved pipeline")
    predict_parser.add_argument(
        "--input",
        type=Path,
        default=Path("samples/sample_input.csv"),
        help="CSV file with the 30 feature columns (default: samples/sample_input.csv)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging()  # so a bad setting is logged too; init_app() then applies LOG_LEVEL
    try:
        settings = init_app()
        if args.command == "train":
            result = run_training(settings)
            logger.info("Classification report:\n%s", result.report)
        else:
            for i, row in enumerate(run_prediction(settings, args.input), start=1):
                logger.info(
                    "Row %d: %s (probability %.4f)", i, row["prediction"], row["probability"]
                )
    except (ConfigError, ModelNotFoundError, InvalidInputError, FileNotFoundError) as exc:
        # Expected failures: say what went wrong and exit with an error code.
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
