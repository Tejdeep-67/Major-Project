import pandas as pd
import uuid
from datetime import datetime
from typing import Dict, Any, Optional

from corruption import (
    MissingValueCorruptor,
    OutlierCorruptor,
    ClassImbalanceCorruptor,
    DuplicateRecordCorruptor,
    MislabeledDataCorruptor,
)
from remediation import (
    MissingValueRemediator,
    OutlierRemediator,
    ClassImbalanceRemediator,
    DuplicateRecordRemediator,
    MislabeledDataRemediator,
    AutoRemediator,
)
from ml_pipeline import MLEvaluator


COMPATIBLE_REMEDIATIONS = {
    'MissingValues': ['mean', 'median', 'knn'],
    'Outliers': ['iqr', 'z-score', 'isolation_forest'],
    'ClassImbalance': ['random_oversampling', 'random_undersampling', 'smote'],
    'DuplicateRecords': ['exact_deduplication', 'feature_deduplication'],
    'MislabeledData': ['noise_filtering', 'knn_relabeling'],
}


class ExperimentRunner:
    """
    Executes an end-to-end reproducible experiment:
    Clean Dataset -> Corruption -> Remediation -> ML Evaluation.
    """
    def __init__(self):
        pass

    @staticmethod
    def _build_corruptor(
        corruption_type: str,
        corruption_severity: float,
        random_seed: int,
        corruption_kwargs: Dict[str, Any],
    ):
        if corruption_type == 'MissingValues':
            return MissingValueCorruptor(severity=corruption_severity, random_state=random_seed, **corruption_kwargs)
        if corruption_type == 'Outliers':
            return OutlierCorruptor(severity=corruption_severity, random_state=random_seed, **corruption_kwargs)
        if corruption_type == 'ClassImbalance':
            return ClassImbalanceCorruptor(severity=corruption_severity, random_state=random_seed, **corruption_kwargs)
        if corruption_type == 'DuplicateRecords':
            return DuplicateRecordCorruptor(severity=corruption_severity, random_state=random_seed, **corruption_kwargs)
        if corruption_type == 'MislabeledData':
            return MislabeledDataCorruptor(severity=corruption_severity, random_state=random_seed, **corruption_kwargs)
        if corruption_type in ('None', 'Existing'):
            return None
        raise ValueError(f"Unknown corruption_type: {corruption_type}")

    @staticmethod
    def _build_remediator(
        corruption_type: str,
        remediation_strategy: str,
        random_seed: int,
        remediation_kwargs: Dict[str, Any],
    ):
        if remediation_strategy == 'None':
            return None
        if remediation_strategy == 'auto_remediate':
            return AutoRemediator(random_state=random_seed, **remediation_kwargs)

        # Validate compatibility if a specific synthetic corruption_type is selected
        if corruption_type in COMPATIBLE_REMEDIATIONS:
            allowed = COMPATIBLE_REMEDIATIONS[corruption_type]
            if remediation_strategy not in allowed:
                raise ValueError(
                    f"Remediation strategy '{remediation_strategy}' is incompatible with corruption '{corruption_type}'. Allowed: {allowed}"
                )

        if remediation_strategy in ('mean', 'median', 'knn'):
            return MissingValueRemediator(strategy=remediation_strategy, **remediation_kwargs)
        if remediation_strategy in ('iqr', 'z-score', 'isolation_forest'):
            return OutlierRemediator(strategy=remediation_strategy, random_state=random_seed, **remediation_kwargs)
        if remediation_strategy in ('random_oversampling', 'random_undersampling', 'smote'):
            return ClassImbalanceRemediator(strategy=remediation_strategy, random_state=random_seed, **remediation_kwargs)
        if remediation_strategy in ('exact_deduplication', 'feature_deduplication'):
            return DuplicateRecordRemediator(strategy=remediation_strategy, **remediation_kwargs)
        if remediation_strategy in ('noise_filtering', 'knn_relabeling'):
            return MislabeledDataRemediator(strategy=remediation_strategy, random_state=random_seed, **remediation_kwargs)

        raise ValueError(f"Unknown remediation strategy: {remediation_strategy}")

    def run_split(
        self,
        df_train: pd.DataFrame,
        df_test: pd.DataFrame,
        target_col: str,
        corruption_type: str,
        corruption_severity: float,
        remediation_strategy: str,
        model_name: str,
        random_seed: int = 42,
        corruption_kwargs: Optional[Dict[str, Any]] = None,
        remediation_kwargs: Optional[Dict[str, Any]] = None,
        dataset_name: str = "unknown",
        corrupt_test: bool = False,
        return_internal: bool = False,
    ) -> Any:
        """
        Executes a leakage-free experiment on pre-split train/test sets so test observations
        remain identically paired across Baseline, Corrupted, and Remediated streams.
        """
        experiment_id = str(uuid.uuid4())
        timestamp = datetime.utcnow().isoformat()

        corruption_kwargs = corruption_kwargs or {}
        remediation_kwargs = remediation_kwargs or {}

        try:
            corruptor = self._build_corruptor(corruption_type, corruption_severity, random_seed, corruption_kwargs)
            if corruptor is not None:
                df_train_corr, corruption_metadata = corruptor.corrupt(df_train, target_col=target_col)
                if "error" in corruption_metadata:
                    raise ValueError(f"Corruption failed: {corruption_metadata['error']}")
                if corrupt_test and corruption_type in ('MissingValues', 'Outliers'):
                    test_corruptor = self._build_corruptor(
                        corruption_type, corruption_severity, random_seed + 1000, corruption_kwargs
                    )
                    df_test_corr, _ = test_corruptor.corrupt(df_test, target_col=target_col)
                else:
                    df_test_corr = df_test.copy()
            else:
                df_train_corr = df_train.copy()
                df_test_corr = df_test.copy()
                corruption_metadata = {"corruption_type": corruption_type}

            remediator = self._build_remediator(
                corruption_type, remediation_strategy, random_seed, remediation_kwargs
            )
            if remediator is not None:
                df_train_rem, df_test_rem, remediation_metadata = remediator.remediate_split(
                    df_train_corr, df_test_corr, target_col=target_col
                )
                if "error" in remediation_metadata:
                    raise ValueError(f"Remediation failed: {remediation_metadata['error']}")
            else:
                df_train_rem = df_train_corr.copy()
                df_test_rem = df_test_corr.copy()
                remediation_metadata = {"strategy": "None"}

            evaluator = MLEvaluator(model_name=model_name, random_state=random_seed)
            ml_metadata, clf, X_test, y_test, y_pred = evaluator.evaluate_split(
                df_train_rem, df_test_rem, target_col=target_col
            )

            status = "SUCCESS"
            error_message = None

        except Exception as e:
            status = "FAILED"
            error_message = str(e)
            corruption_metadata = locals().get('corruption_metadata', {})
            remediation_metadata = locals().get('remediation_metadata', {})
            ml_metadata = {}
            clf, X_test, y_test, y_pred = None, None, None, None

        total_rows = len(df_train) + len(df_test)
        result = {
            "experiment_id": experiment_id,
            "timestamp": timestamp,
            "dataset_info": {
                "name": dataset_name,
                "original_shape": (total_rows, df_train.shape[1])
            },
            "target_column": target_col,
            "corruption_type": corruption_type,
            "corruption_severity": corruption_severity,
            "remediation_strategy": remediation_strategy,
            "model_name": model_name,
            "random_seed": random_seed,
            "corruption_metadata": corruption_metadata,
            "remediation_metadata": remediation_metadata,
            "ml_evaluation": ml_metadata,
            "experiment_status": status
        }

        if error_message:
            result["error_message"] = error_message

        if return_internal:
            return result, clf, X_test, y_test, y_pred
        return result

    def run(self,
            df: pd.DataFrame,
            target_col: str,
            corruption_type: str,
            corruption_severity: float,
            remediation_strategy: str,
            model_name: str,
            random_seed: int = 42,
            corruption_kwargs: Optional[Dict[str, Any]] = None,
            remediation_kwargs: Optional[Dict[str, Any]] = None,
            dataset_name: str = "unknown",
            return_internal: bool = False) -> Any:
        """
        Runs the full end-to-end experiment on a single dataframe.
        Returns a structured, serializable experiment result.
        """
        experiment_id = str(uuid.uuid4())
        timestamp = datetime.utcnow().isoformat()

        corruption_kwargs = corruption_kwargs or {}
        remediation_kwargs = remediation_kwargs or {}

        try:
            # 1. Corruption Phase
            corruptor = self._build_corruptor(corruption_type, corruption_severity, random_seed, corruption_kwargs)
            if corruptor:
                df_corrupted, corruption_metadata = corruptor.corrupt(df, target_col=target_col)
                if "error" in corruption_metadata:
                    raise ValueError(f"Corruption failed: {corruption_metadata['error']}")
            else:
                df_corrupted = df.copy()
                corruption_metadata = {"corruption_type": corruption_type}

            # 2. Remediation Phase
            remediator = self._build_remediator(
                corruption_type, remediation_strategy, random_seed, remediation_kwargs
            )
            if remediator:
                df_remediated, remediation_metadata = remediator.remediate(df_corrupted, target_col=target_col)
                if "error" in remediation_metadata:
                    raise ValueError(f"Remediation failed: {remediation_metadata['error']}")
            else:
                df_remediated = df_corrupted.copy()
                remediation_metadata = {"strategy": "None"}

            # 3. ML Evaluation Phase
            evaluator = MLEvaluator(model_name=model_name, random_state=random_seed)
            ml_metadata, clf, X_test, y_test, y_pred = evaluator.evaluate(df_remediated, target_col=target_col)

            status = "SUCCESS"
            error_message = None

        except Exception as e:
            status = "FAILED"
            error_message = str(e)
            corruption_metadata = locals().get('corruption_metadata', {})
            remediation_metadata = locals().get('remediation_metadata', {})
            ml_metadata = {}
            clf, X_test, y_test, y_pred = None, None, None, None

        # 4. Compile structured serializable result
        result = {
            "experiment_id": experiment_id,
            "timestamp": timestamp,
            "dataset_info": {
                "name": dataset_name,
                "original_shape": df.shape
            },
            "target_column": target_col,
            "corruption_type": corruption_type,
            "corruption_severity": corruption_severity,
            "remediation_strategy": remediation_strategy,
            "model_name": model_name,
            "random_seed": random_seed,
            "corruption_metadata": corruption_metadata,
            "remediation_metadata": remediation_metadata,
            "ml_evaluation": ml_metadata,
            "experiment_status": status
        }

        if error_message:
            result["error_message"] = error_message

        if return_internal:
            return result, clf, X_test, y_test, y_pred
        return result
