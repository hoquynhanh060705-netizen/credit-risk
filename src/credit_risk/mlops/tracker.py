"""Credit Risk MLflow Tracker and Model Registry interface.

Provides local SQLite-backed experiment tracking, domain metric logging,
multi-model registration, and Champion vs Challenger evaluation.
"""

from __future__ import annotations

import subprocess
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Generator
import numpy as np

import mlflow
import mlflow.sklearn
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from credit_risk.mlops.bundle import ModelBundle, load_model_bundle
from credit_risk.mlops.config import MLflowConfig
from credit_risk.mlops.metrics import compute_credit_risk_metrics


def _get_current_git_commit(cwd: str | None = None) -> str:
    """Safely obtain current git HEAD commit SHA."""
    try:
        output = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return output if output else "UNKNOWN_COMMIT"
    except Exception:
        return "UNKNOWN_COMMIT"


@dataclass
class ModelComparisonResult:
    """Structured evaluation comparing Champion and Challenger models."""

    champion_uri: str
    challenger_uri: str
    champion_metrics: dict[str, float]
    challenger_metrics: dict[str, float]
    deltas: dict[str, float]
    verdict: str  # "PROMOTE_CHALLENGER", "RETAIN_CHAMPION", "INCONCLUSIVE"
    rationale: str

    def summary(self) -> str:
        """Return human-readable markdown comparison summary."""
        lines = [
            f"### Model Comparison Verdict: **{self.verdict}**",
            f"- **Champion**: `{self.champion_uri}`",
            f"- **Challenger**: `{self.challenger_uri}`",
            f"- **Rationale**: {self.rationale}",
            "",
            "| Metric | Champion | Challenger | Delta (Challenger - Champion) |",
            "| :--- | :--- | :--- | :--- |",
            f"| ROC-AUC | {self.champion_metrics.get('roc_auc', 0.0):.6f} | "
            f"{self.challenger_metrics.get('roc_auc', 0.0):.6f} | "
            f"{self.deltas.get('roc_auc', 0.0):+.6f} |",
            f"| Gini | {self.champion_metrics.get('gini', 0.0):.6f} | "
            f"{self.challenger_metrics.get('gini', 0.0):.6f} | "
            f"{self.deltas.get('gini', 0.0):+.6f} |",
            f"| Brier Score | {self.champion_metrics.get('brier_score', 0.0):.6f} | "
            f"{self.challenger_metrics.get('brier_score', 0.0):.6f} | "
            f"{self.deltas.get('brier_score', 0.0):+.6f} (lower is better) |",
            f"| KS Statistic | {self.champion_metrics.get('ks_statistic', 0.0):.6f} | "
            f"{self.challenger_metrics.get('ks_statistic', 0.0):.6f} | "
            f"{self.deltas.get('ks_statistic', 0.0):+.6f} |",
        ]
        return "\n".join(lines)


class CreditRiskTracker:
    """Manages experiment runs, metric logging, and Model Registry."""

    def __init__(self, config: MLflowConfig | None = None) -> None:
        self.config = config or MLflowConfig()
        self.config.setup_environment()
        mlflow.set_tracking_uri(self.config.tracking_uri)
        self.client = MlflowClient(tracking_uri=self.config.tracking_uri)
        self._default_exp_id = self.get_or_create_experiment(
            self.config.default_experiment_name
        )

    def get_or_create_experiment(self, experiment_name: str) -> str:
        """Get existing experiment ID or create a new one with configured artifact store."""
        exp = self.client.get_experiment_by_name(experiment_name)
        if exp is not None:
            return exp.experiment_id
        return self.client.create_experiment(
            experiment_name,
            artifact_location=self.config.artifact_uri,
        )

    @contextmanager
    def start_run(
        self,
        run_name: str,
        gold_release_id: str,
        split_name: str = "TRAIN_FIT",
        tags: dict[str, Any] | None = None,
        experiment_name: str | None = None,
    ) -> Generator[Any, None, None]:
        """Context manager to start and manage an MLflow tracking run.

        Enforces mandatory lineage tags and fail-closed error handling.
        """
        exp_id = (
            self.get_or_create_experiment(experiment_name)
            if experiment_name
            else self._default_exp_id
        )

        all_tags = {
            "gold_release_id": str(gold_release_id),
            "split_name": str(split_name),
            "git_commit": _get_current_git_commit(cwd=str(self.config.repo_root)),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        if tags:
            for k, v in tags.items():
                all_tags[str(k)] = str(v)

        run = mlflow.start_run(
            experiment_id=exp_id,
            run_name=run_name,
            tags=all_tags,
        )
        try:
            yield run
        except Exception as exc:
            mlflow.end_run(status="FAILED")
            raise exc
        else:
            mlflow.end_run(status="FINISHED")

    def log_params(self, params: dict[str, Any]) -> None:
        """Log hyperparameters to the currently active MLflow run."""
        for k, v in params.items():
            mlflow.log_param(str(k), v)

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        """Log key-value metrics to the currently active MLflow run."""
        for k, v in metrics.items():
            mlflow.log_metric(str(k), float(v), step=step)

    def log_credit_metrics(
        self,
        y_true: Any,
        y_prob: Any,
        prefix: str = "val",
    ) -> dict[str, float]:
        """Compute and log domain credit risk metrics with given prefix."""
        metrics = compute_credit_risk_metrics(y_true, y_prob)
        prefixed = {f"{prefix}_{k}": v for k, v in metrics.items()}
        self.log_metrics(prefixed)
        return metrics

    def log_model(
        self,
        model: Any,
        name: str = "model",
        registered_model_name: str | None = None,
        signature: Any = None,
        input_example: Any = None,
        serialization_format: str = "cloudpickle",
    ) -> Any:
        """Log model to active run with cloudpickle serialization for Windows compatibility."""
        return mlflow.sklearn.log_model(
            sk_model=model,
            name=name,
            registered_model_name=registered_model_name,
            signature=signature,
            input_example=input_example,
            serialization_format=serialization_format,
        )

    def log_model_bundle(self, bundle_dir: Any, artifact_path: str = "model_bundle") -> None:
        """Attach a verified no-pickle bundle (see mlops.bundle) to the active run."""
        load_model_bundle(bundle_dir)  # refuse to log a broken bundle
        mlflow.log_artifacts(str(bundle_dir), artifact_path=artifact_path)

    def load_model_bundle(self, run_id: str, artifact_path: str = "model_bundle") -> ModelBundle:
        """Download a run's bundle and verify its SHA-256 manifest before loading."""
        with tempfile.TemporaryDirectory() as tmp:
            local = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=artifact_path, dst_path=tmp)
            return load_model_bundle(local)

    def register_model_bundle(
        self,
        run_id: str,
        model_name: str,
        *,
        alias: str | None = "Candidate",
        artifact_path: str = "model_bundle",
        description: str = "",
        tags: dict[str, Any] | None = None,
    ) -> ModelVersion:
        """Register a pickle-free `ModelBundle` artifact cleanly on MLflow 3.x without sklearn/logged_model lookup."""
        try:
            self.client.get_registered_model(model_name)
        except MlflowException:
            self.client.create_registered_model(model_name)

        run = self.client.get_run(run_id)
        artifact_uri = str(run.info.artifact_uri).rstrip("/")
        clean_path = artifact_path.strip("/")
        source = f"{artifact_uri}/{clean_path}" if clean_path else artifact_uri

        mv = self.client.create_model_version(
            name=model_name,
            source=source,
            run_id=run_id,
            description=description or None,
        )
        if tags:
            for k, v in tags.items():
                self.client.set_model_version_tag(
                    name=model_name,
                    version=str(mv.version),
                    key=str(k),
                    value=str(v),
                )
        if alias:
            self.set_model_alias(model_name, alias, str(mv.version))
        return mv

    def load_registered_bundle(
        self,
        model_name: str,
        alias: str = "Candidate",
    ) -> ModelBundle:
        """Download and verify a SHA-256 `ModelBundle` referenced by Registry alias (`models:/name@alias`)."""
        with tempfile.TemporaryDirectory() as tmp:
            local = mlflow.artifacts.download_artifacts(
                artifact_uri=f"models:/{model_name}@{alias}",
                dst_path=tmp,
            )
            return load_model_bundle(local)

    def register_model_version(
        self,
        run_id: str,
        model_name: str,
        alias: str | None = "Challenger",
        description: str = "",
        tags: dict[str, Any] | None = None,
        artifact_name: str = "model",
    ) -> ModelVersion:
        """Register a model run into the MLflow Model Registry and assign an alias."""
        model_uri = f"runs:/{run_id}/{artifact_name}"
        mv = mlflow.register_model(model_uri=model_uri, name=model_name)

        if description:
            self.client.update_model_version(
                name=model_name,
                version=str(mv.version),
                description=description,
            )

        if tags:
            for k, v in tags.items():
                self.client.set_model_version_tag(
                    name=model_name,
                    version=str(mv.version),
                    key=str(k),
                    value=str(v),
                )

        if alias:
            self.set_model_alias(model_name, alias, str(mv.version))

        return mv

    def set_model_alias(self, model_name: str, alias: str, version: int | str) -> None:
        """Assign an alias (e.g. 'Champion', 'Challenger') to a specific model version."""
        self.client.set_registered_model_alias(model_name, alias, str(version))

    def get_model_version_by_alias(self, model_name: str, alias: str) -> ModelVersion:
        """Retrieve model version metadata using an alias."""
        return self.client.get_model_version_by_alias(model_name, alias)

    def load_model(self, model_uri: str) -> Any:
        """Load registered or run model using MLflow sklearn flavor."""
        return mlflow.sklearn.load_model(model_uri)

    def compare_models(
        self,
        champion_uri: str,
        challenger_uri: str,
        X_eval: Any,
        y_eval: Any,
        min_auc_gain: float = 0.005,
    ) -> ModelComparisonResult:
        """Compare Champion vs Challenger models on an evaluation dataset.

        Args:
            champion_uri: Model URI for Champion (e.g. 'models:/pd_lgb@Champion').
            challenger_uri: Model URI for Challenger (e.g. 'models:/pd_lgb@Challenger').
            X_eval: Feature matrix for evaluation.
            y_eval: True binary default labels.
            min_auc_gain: Minimum ROC-AUC gain required to recommend promotion.

        Returns:
            ModelComparisonResult containing metrics, deltas, and promotion verdict.
        """
        champ_model = self.load_model(champion_uri)
        chall_model = self.load_model(challenger_uri)

        def _predict_prob(model: Any, X: Any) -> np.ndarray:
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(X)
                return probs[:, 1] if probs.ndim == 2 else probs.ravel()
            preds = model.predict(X)
            return np.asarray(preds, dtype=np.float64).ravel()

        p_champ = _predict_prob(champ_model, X_eval)
        p_chall = _predict_prob(chall_model, X_eval)

        champ_metrics = compute_credit_risk_metrics(y_eval, p_champ)
        chall_metrics = compute_credit_risk_metrics(y_eval, p_chall)

        delta_auc = chall_metrics["roc_auc"] - champ_metrics["roc_auc"]
        delta_gini = chall_metrics["gini"] - champ_metrics["gini"]
        delta_brier = chall_metrics["brier_score"] - champ_metrics["brier_score"]
        delta_ks = chall_metrics["ks_statistic"] - champ_metrics["ks_statistic"]

        deltas = {
            "roc_auc": round(delta_auc, 6),
            "gini": round(delta_gini, 6),
            "brier_score": round(delta_brier, 6),
            "ks_statistic": round(delta_ks, 6),
        }

        # Decision Logic:
        # 1. If Challenger outperforms Champion by at least min_auc_gain AND calibration doesn't severely degrade:
        if delta_auc >= min_auc_gain and delta_brier <= 0.01:
            verdict = "PROMOTE_CHALLENGER"
            rationale = (
                f"Challenger shows significant AUC improvement (+{delta_auc:.4f} >= {min_auc_gain}) "
                f"without calibration degradation (Brier delta: {delta_brier:+.4f})."
            )
        elif delta_auc < 0:
            verdict = "RETAIN_CHAMPION"
            rationale = (
                f"Champion outperforms Challenger on ROC-AUC "
                f"({champ_metrics['roc_auc']:.4f} vs {chall_metrics['roc_auc']:.4f}, delta: {delta_auc:+.4f})."
            )
        else:
            verdict = "INCONCLUSIVE"
            rationale = (
                f"Challenger improvement ({delta_auc:+.4f}) did not satisfy the minimum promotion "
                f"threshold ({min_auc_gain:.4f}) or calibration degraded."
            )

        return ModelComparisonResult(
            champion_uri=champion_uri,
            challenger_uri=challenger_uri,
            champion_metrics=champ_metrics,
            challenger_metrics=chall_metrics,
            deltas=deltas,
            verdict=verdict,
            rationale=rationale,
        )
