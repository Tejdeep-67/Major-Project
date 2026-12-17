import os
import pandas as pd
import uuid
from datetime import datetime
from typing import Dict, Any, Optional
from sklearn.model_selection import train_test_split

from experiment_runner import ExperimentRunner
from shap_explainability import compute_shap_importance
from statistics import compare_models


class ResearchRunner:
    """
    Executes a Grouped Research Run:
    - Controlled mode: Baseline -> Corrupted -> Remediated (3 streams)
    - Direct mode (Already-Corrupted dataset): Raw (As-Uploaded) -> Remediated (2 streams)
    """
    def __init__(self):
        self.experiment_runner = ExperimentRunner()

    def run_grouped(
        self,
        df: pd.DataFrame,
        target_col: str,
        corruption_type: str,
        corruption_severity: float,
        remediation_strategy: str,
        model_name: str,
        random_seed: int = 42,
        dataset_name: str = "unknown",
        run_mode: str = "controlled",
        export_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        run_id = str(uuid.uuid4())
        timestamp = datetime.utcnow().isoformat()
        mode = run_mode.lower() if run_mode else "controlled"
        if mode not in ("controlled", "direct"):
            raise ValueError(f"Unsupported run_mode: {run_mode}. Expected 'controlled' or 'direct'.")

        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found in dataset.")

        df_clean = df.dropna(subset=[target_col]).copy().reset_index(drop=True)
        if len(df_clean) < 10:
            raise ValueError("Dataset is too small to split and evaluate (minimum 10 valid rows).")

        class_counts = df_clean[target_col].value_counts()
        stratify_param = df_clean[target_col] if len(class_counts) > 1 and int(class_counts.min()) >= 2 else None

        df_train, df_test = train_test_split(
            df_clean, test_size=0.2, random_state=random_seed, stratify=stratify_param
        )
        df_train = df_train.reset_index(drop=True)
        df_test = df_test.reset_index(drop=True)

        remediated_download_available = False

        if mode == "direct":
            # Measure pre-existing defects in the uploaded dataset
            feature_cols = [c for c in df_clean.columns if c != target_col]
            existing_missing = int(df_clean[feature_cols].isna().sum().sum()) if feature_cols else 0
            existing_duplicates = int(df_clean.duplicated().sum())

            b_res = None
            b_clf, b_X, b_y, b_pred = None, None, None, None

            # 1. Raw (As-Uploaded) stream
            c_res, c_clf, c_X, c_y, c_pred = self.experiment_runner.run_split(
                df_train=df_train, df_test=df_test, target_col=target_col,
                corruption_type='Existing', corruption_severity=0.0,
                remediation_strategy='None', model_name=model_name,
                random_seed=random_seed, dataset_name=dataset_name,
                corrupt_test=False, return_internal=True
            )
            c_res["corruption_metadata"] = {
                "corruption_type": "Existing (As-Uploaded)",
                "existing_missing_cells": existing_missing,
                "existing_duplicate_rows": existing_duplicates,
                "total_rows": len(df_clean),
            }

            # 2. Remediated stream
            r_res, r_clf, r_X, r_y, r_pred = self.experiment_runner.run_split(
                df_train=df_train, df_test=df_test, target_col=target_col,
                corruption_type='Existing', corruption_severity=0.0,
                remediation_strategy=remediation_strategy, model_name=model_name,
                random_seed=random_seed, dataset_name=dataset_name,
                corrupt_test=False, return_internal=True
            )

            stats_results = {}
            if c_res["experiment_status"] == "SUCCESS" and r_res["experiment_status"] == "SUCCESS":
                stats_results["corrupted_vs_remediated"] = compare_models(
                    c_y, c_pred, r_pred, "Raw Dataset", "Remediated"
                )

            shap_results = {}
            if c_clf is not None:
                shap_results["corrupted"] = compute_shap_importance(c_clf, c_X, random_state=random_seed)
            if r_clf is not None:
                shap_results["remediated"] = compute_shap_importance(r_clf, r_X, random_state=random_seed)

            if "corrupted" in shap_results:
                c_res["shap_results"] = shap_results["corrupted"]
            if "remediated" in shap_results:
                r_res["shap_results"] = shap_results["remediated"]

            overall_status = (
                "SUCCESS"
                if (c_res["experiment_status"] == "SUCCESS" and r_res["experiment_status"] == "SUCCESS")
                else "FAILED"
            )
            error_msg = r_res.get("error_message") or c_res.get("error_message")

            if overall_status == "SUCCESS" and export_dir and remediation_strategy != 'None':
                try:
                    remediator = self.experiment_runner._build_remediator(
                        'Existing', remediation_strategy, random_seed, {}
                    )
                    if remediator is not None:
                        df_full_rem, _ = remediator.remediate(df_clean, target_col=target_col)
                        os.makedirs(export_dir, exist_ok=True)
                        df_full_rem.to_csv(os.path.join(export_dir, f"remediated_{run_id}.csv"), index=False)
                        remediated_download_available = True
                except Exception:
                    remediated_download_available = False

            effective_corruption_type = "Existing"
            effective_severity = 0.0

        else:
            corrupt_test = corruption_type in ('MissingValues', 'Outliers')

            # 1. Baseline
            b_res, b_clf, b_X, b_y, b_pred = self.experiment_runner.run_split(
                df_train=df_train, df_test=df_test, target_col=target_col,
                corruption_type='None', corruption_severity=0.0,
                remediation_strategy='None', model_name=model_name,
                random_seed=random_seed, dataset_name=dataset_name,
                corrupt_test=False, return_internal=True
            )

            # 2. Corrupted
            c_res, c_clf, c_X, c_y, c_pred = self.experiment_runner.run_split(
                df_train=df_train, df_test=df_test, target_col=target_col,
                corruption_type=corruption_type, corruption_severity=corruption_severity,
                remediation_strategy='None', model_name=model_name,
                random_seed=random_seed, dataset_name=dataset_name,
                corrupt_test=corrupt_test, return_internal=True
            )

            # 3. Remediated
            r_res, r_clf, r_X, r_y, r_pred = self.experiment_runner.run_split(
                df_train=df_train, df_test=df_test, target_col=target_col,
                corruption_type=corruption_type, corruption_severity=corruption_severity,
                remediation_strategy=remediation_strategy, model_name=model_name,
                random_seed=random_seed, dataset_name=dataset_name,
                corrupt_test=corrupt_test, return_internal=True
            )

            # 4. Statistical Analysis (Paired McNemar's Tests)
            stats_results = {}
            if b_res["experiment_status"] == "SUCCESS" and c_res["experiment_status"] == "SUCCESS":
                stats_results["baseline_vs_corrupted"] = compare_models(b_y, b_pred, c_pred, "Baseline", "Corrupted")

            if c_res["experiment_status"] == "SUCCESS" and r_res["experiment_status"] == "SUCCESS":
                stats_results["corrupted_vs_remediated"] = compare_models(c_y, c_pred, r_pred, "Corrupted", "Remediated")

            if b_res["experiment_status"] == "SUCCESS" and r_res["experiment_status"] == "SUCCESS":
                stats_results["baseline_vs_remediated"] = compare_models(b_y, b_pred, r_pred, "Baseline", "Remediated")

            # 5. SHAP Explainability
            shap_results = {}
            if b_clf is not None:
                shap_results["baseline"] = compute_shap_importance(b_clf, b_X, random_state=random_seed)
            if c_clf is not None:
                shap_results["corrupted"] = compute_shap_importance(c_clf, c_X, random_state=random_seed)
            if r_clf is not None:
                shap_results["remediated"] = compute_shap_importance(r_clf, r_X, random_state=random_seed)

            if "baseline" in shap_results:
                b_res["shap_results"] = shap_results["baseline"]
            if "corrupted" in shap_results:
                c_res["shap_results"] = shap_results["corrupted"]
            if "remediated" in shap_results:
                r_res["shap_results"] = shap_results["remediated"]

            overall_status = (
                "SUCCESS"
                if (b_res["experiment_status"] == "SUCCESS"
                    and c_res["experiment_status"] == "SUCCESS"
                    and r_res["experiment_status"] == "SUCCESS")
                else "FAILED"
            )
            error_msg = (
                r_res.get("error_message")
                or c_res.get("error_message")
                or b_res.get("error_message")
            )
            effective_corruption_type = corruption_type
            effective_severity = corruption_severity

        payload: Dict[str, Any] = {
            "research_run_id": run_id,
            "run_mode": mode,
            "timestamp": timestamp,
            "dataset_info": (b_res or c_res).get("dataset_info"),
            "dataset_name": dataset_name,
            "target_column": target_col,
            "corruption_type": effective_corruption_type,
            "corruption_severity": effective_severity,
            "remediation_strategy": remediation_strategy,
            "model_name": model_name,
            "random_seed": random_seed,
            "baseline": b_res,
            "corrupted": c_res,
            "remediated": r_res,
            "statistical_analysis_results": stats_results,
            "shap_results": shap_results,
            "remediated_download_available": remediated_download_available,
            "experiment_status": overall_status,
        }
        if error_msg:
            payload["error_message"] = error_msg
        return payload
