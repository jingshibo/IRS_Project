import argparse
from pathlib import Path

from raw_data_algorithm import PipelineConfig, run_pipeline


def _sheet_name(value: str):
    try:
        return int(value)
    except ValueError:
        return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the standalone raw-signal classification algorithm."
    )
    parser.add_argument("--input", required=True, help="Path to the input Excel workbook.")
    parser.add_argument("--sheet", default=0, type=_sheet_name, help="Sheet index or name (default: 0).")
    parser.add_argument("--output", default="runs/latest", help="Directory for results and checkpoints.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow writing into a non-empty output directory.",
    )
    parser.add_argument("--quiet", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = PipelineConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        patience=args.patience,
        n_splits=args.folds,
        device=args.device,
        num_workers=args.num_workers,
        verbose=not args.quiet,
    )
    result = run_pipeline(
        input_path=args.input,
        output_directory=args.output,
        sheet_name=args.sheet,
        config=config,
        overwrite=args.overwrite,
    )
    print(f"Mean best validation accuracy: {result['train_output']['mean_best_val_acc']:.6f}")
    print(f"Ensemble holdout accuracy: {result['holdout']['accuracy']:.6f}")
    print(f"Results saved to: {Path(result['output_directory'])}")


if __name__ == "__main__":
    main()
