"""Unified CLI for Challenger Training and Model Benchmarking."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from credit_risk.models.benchmark import evaluate_benchmark
from credit_risk.models.dataset import prepare_dataset_matrices
from credit_risk.models.train_challenger import run_dual_protocol_training, train_challenger
from credit_risk.models.tuner import run_hyperparameter_tuning


def parse_args(args: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Credit Risk Model Training & Benchmark CLI",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Subcommand: train
    train_parser = subparsers.add_parser("train", help="Train Challenger LightGBM model")
    train_parser.add_argument(
        "--protocol",
        choices=["clean_3way", "sample_parity", "dual"],
        default="dual",
        help="Training protocol (clean_3way, sample_parity, or dual)",
    )
    train_parser.add_argument(
        "--output-dir",
        type=str,
        default="models/challenger_v2",
        help="Output directory for model artifacts",
    )
    train_parser.add_argument(
        "--tune",
        action="store_true",
        help="Run hyperparameter tuning on train_stop before training",
    )
    train_parser.add_argument(
        "--trials",
        type=int,
        default=15,
        help="Number of parameter search trials if --tune is enabled",
    )

    # Subcommand: benchmark
    bench_parser = subparsers.add_parser(
        "benchmark",
        help="Run Champion vs Challenger head-to-head benchmark",
    )
    bench_parser.add_argument(
        "--output-dir",
        type=str,
        default="reports/benchmarks",
        help="Output directory for benchmark reports",
    )

    # Subcommand: run-all
    run_all_parser = subparsers.add_parser(
        "run-all",
        help="Execute both training (dual protocol) and benchmarking pipeline",
    )
    run_all_parser.add_argument(
        "--output-dir",
        type=str,
        default="models/challenger_v2",
        help="Output directory for model artifacts",
    )
    run_all_parser.add_argument(
        "--tune",
        action="store_true",
        help="Run hyperparameter tuning on train_stop before training",
    )
    run_all_parser.add_argument(
        "--trials",
        type=int,
        default=15,
        help="Number of parameter search trials if --tune is enabled",
    )

    return parser.parse_args(args)


def main(args: list[str] | None = None) -> int:
    ns = parse_args(args)

    if ns.command == "train":
        print("Loading dataset matrices from Gold release...")
        data = prepare_dataset_matrices()

        tuned_params = None
        if ns.tune:
            print(f"\n>>> Running Hyperparameter Tuning ({ns.trials} trials on train_stop)...")
            tuned_params, _ = run_hyperparameter_tuning(dataset=data, n_trials=ns.trials)

        if ns.protocol == "dual":
            run_dual_protocol_training(
                dataset=data,
                output_dir=ns.output_dir,
                params=tuned_params,
            )
        else:
            train_challenger(
                protocol=ns.protocol,
                dataset=data,
                output_dir=ns.output_dir,
                params=tuned_params,
            )
        print("\nTraining completed successfully.")
        return 0

    elif ns.command == "benchmark":
        print("Evaluating Champion vs Challenger benchmark...")
        evaluate_benchmark(output_dir=ns.output_dir)
        print("Benchmark completed successfully.")
        return 0

    elif ns.command == "run-all":
        print("Loading dataset matrices from Gold release...")
        data = prepare_dataset_matrices()

        tuned_params = None
        if ns.tune:
            print(f"\n>>> Running Hyperparameter Tuning ({ns.trials} trials on train_stop)...")
            tuned_params, _ = run_hyperparameter_tuning(dataset=data, n_trials=ns.trials)

        print("\n>>> STEP 1: Running Dual-Protocol Challenger Training...")
        run_dual_protocol_training(
            dataset=data,
            output_dir=ns.output_dir,
            params=tuned_params,
        )

        print("\n>>> STEP 2: Running Champion vs Challenger Benchmark...")
        evaluate_benchmark()

        print("\nAll pipeline steps completed successfully!")
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
