import pandas as pd
import numpy as np
from abc import ABC, abstractmethod
from typing import Tuple, Dict, Any, Optional, List

from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from scipy.stats import zscore
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.under_sampling import RandomUnderSampler

class BaseRemediator(ABC):
    """
    Abstract base class for data quality remediators.
    """
    @abstractmethod
    def remediate(self, df: pd.DataFrame, target_col: Optional[str] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        pass

    def remediate_split(
        self,
        df_train: pd.DataFrame,
        df_test: pd.DataFrame,
        target_col: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
        """
        Default split-safe remediation: remediates df_train only and leaves df_test untouched.
        Feature-level remediators override this to transform df_test using train-fitted statistics.
        """
        df_train_rem, meta = self.remediate(df_train, target_col=target_col)
        return df_train_rem, df_test.copy(), meta

class MissingValueRemediator(BaseRemediator):
    def __init__(self, strategy: str = 'mean', n_neighbors: int = 5):
        self.strategy = strategy.lower()
        self.n_neighbors = n_neighbors
        if self.strategy not in ['mean', 'median', 'knn']:
            raise ValueError("Strategy must be one of: 'mean', 'median', 'knn'.")

    def _fit_transform_pair(
        self,
        df_train: pd.DataFrame,
        df_test: Optional[pd.DataFrame],
        target_col: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], Dict[str, Any]]:
        df_train_rem = df_train.copy()
        df_test_rem = df_test.copy() if df_test is not None else None

        numerical_cols = df_train_rem.select_dtypes(include=[np.number]).columns.tolist()
        if target_col and target_col in numerical_cols:
            numerical_cols.remove(target_col)

        categorical_cols = df_train_rem.select_dtypes(exclude=[np.number]).columns.tolist()
        if target_col and target_col in categorical_cols:
            categorical_cols.remove(target_col)

        if not numerical_cols and not categorical_cols:
            return df_train_rem, df_test_rem, {"strategy": self.strategy, "error": "No feature columns to impute."}

        remediated_cols: List[str] = []
        if numerical_cols:
            df_train_rem[numerical_cols] = df_train_rem[numerical_cols].astype(float)
            if df_test_rem is not None:
                df_test_rem[numerical_cols] = df_test_rem[numerical_cols].astype(float)
            if self.strategy in ['mean', 'median']:
                imputer = SimpleImputer(strategy=self.strategy)
            else:
                n_nb = max(1, min(self.n_neighbors, len(df_train_rem)))
                imputer = KNNImputer(n_neighbors=n_nb)
            df_train_rem[numerical_cols] = imputer.fit_transform(df_train_rem[numerical_cols])
            if df_test_rem is not None:
                df_test_rem[numerical_cols] = imputer.transform(df_test_rem[numerical_cols])
            remediated_cols.extend(numerical_cols)

        # Also handle missing values in categorical columns cleanly if present
        cat_cols_with_na = [
            c for c in categorical_cols
            if df_train_rem[c].isna().any() or (df_test_rem is not None and df_test_rem[c].isna().any())
        ]
        if cat_cols_with_na:
            cat_imputer = SimpleImputer(strategy='most_frequent')
            df_train_rem[cat_cols_with_na] = cat_imputer.fit_transform(df_train_rem[cat_cols_with_na])
            if df_test_rem is not None:
                df_test_rem[cat_cols_with_na] = cat_imputer.transform(df_test_rem[cat_cols_with_na])
            remediated_cols.extend(cat_cols_with_na)

        metadata: Dict[str, Any] = {
            "remediation_type": "MissingValues",
            "strategy": self.strategy,
            "columns_remediated": remediated_cols
        }
        if self.strategy == 'knn':
            metadata['n_neighbors'] = self.n_neighbors

        return df_train_rem, df_test_rem, metadata

    def remediate(self, df: pd.DataFrame, target_col: Optional[str] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        df_rem, _, metadata = self._fit_transform_pair(df, None, target_col=target_col)
        return df_rem, metadata

    def remediate_split(
        self,
        df_train: pd.DataFrame,
        df_test: pd.DataFrame,
        target_col: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
        df_train_rem, df_test_rem, metadata = self._fit_transform_pair(df_train, df_test, target_col=target_col)
        return df_train_rem, df_test_rem, metadata

class OutlierRemediator(BaseRemediator):
    def __init__(self, strategy: str = 'iqr', threshold: float = 1.5, contamination: float = 0.05, random_state: int = 42):
        self.strategy = strategy.lower()
        self.threshold = threshold
        self.contamination = contamination
        self.random_state = random_state
        
        if self.strategy not in ['iqr', 'z-score', 'isolation_forest']:
            raise ValueError("Strategy must be one of: 'iqr', 'z-score', 'isolation_forest'.")

    def remediate(self, df: pd.DataFrame, target_col: Optional[str] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        df_rem, _, metadata = self._remediate_internal(df, None, target_col=target_col)
        return df_rem, metadata

    def remediate_split(
        self,
        df_train: pd.DataFrame,
        df_test: pd.DataFrame,
        target_col: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
        # For capping strategies (IQR, Z-score), apply train-derived bounds to test set;
        # for row-dropping (IsolationForest), drop from train only so test set remains paired.
        df_train_rem, df_test_rem, metadata = self._remediate_internal(df_train, df_test, target_col=target_col)
        return df_train_rem, df_test_rem, metadata

    def _remediate_internal(
        self,
        df_train: pd.DataFrame,
        df_test: Optional[pd.DataFrame],
        target_col: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], Dict[str, Any]]:
        df_remediated = df_train.copy()
        df_test_rem = df_test.copy() if df_test is not None else None
        
        numerical_cols = df_remediated.select_dtypes(include=[np.number]).columns.tolist()
        if target_col and target_col in numerical_cols:
            numerical_cols.remove(target_col)
            
        if not numerical_cols:
            return df_remediated, df_test_rem, {"strategy": self.strategy, "error": "No numerical columns for outlier detection."}

        initial_len = len(df_remediated)
        
        if self.strategy == 'iqr':
            for col in numerical_cols:
                df_remediated[col] = df_remediated[col].astype(float)
                if df_test_rem is not None:
                    df_test_rem[col] = df_test_rem[col].astype(float)
                q1 = df_remediated[col].quantile(0.25)
                q3 = df_remediated[col].quantile(0.75)
                iqr = q3 - q1
                lower_bound = float(q1 - self.threshold * iqr)
                upper_bound = float(q3 + self.threshold * iqr)
                df_remediated[col] = df_remediated[col].clip(lower=lower_bound, upper=upper_bound)
                if df_test_rem is not None:
                    df_test_rem[col] = df_test_rem[col].clip(lower=lower_bound, upper=upper_bound)
                
        elif self.strategy == 'z-score':
            for col in numerical_cols:
                df_remediated[col] = df_remediated[col].astype(float)
                if df_test_rem is not None:
                    df_test_rem[col] = df_test_rem[col].astype(float)
                mean_val = df_remediated[col].mean()
                std_val = df_remediated[col].std()
                if pd.isna(std_val) or std_val == 0:
                    continue
                lower_bound = float(mean_val - self.threshold * std_val)
                upper_bound = float(mean_val + self.threshold * std_val)
                df_remediated[col] = df_remediated[col].clip(lower=lower_bound, upper=upper_bound)
                if df_test_rem is not None:
                    df_test_rem[col] = df_test_rem[col].clip(lower=lower_bound, upper=upper_bound)
                
        elif self.strategy == 'isolation_forest':
            df_clean = df_remediated.dropna(subset=numerical_cols)
            if len(df_clean) >= 5:
                clf = IsolationForest(contamination=self.contamination, random_state=self.random_state)
                preds = clf.fit_predict(df_clean[numerical_cols])
                normal_indices = df_clean.index[preds == 1]
                nan_indices = df_remediated[df_remediated[numerical_cols].isna().any(axis=1)].index
                all_keep_indices = normal_indices.union(nan_indices)
                df_remediated = df_remediated.loc[all_keep_indices].reset_index(drop=True)
            
        metadata = {
            "remediation_type": "Outliers",
            "strategy": self.strategy,
            "threshold": self.threshold,
            "contamination": self.contamination,
            "rows_modified": initial_len - len(df_remediated) if self.strategy == 'isolation_forest' else "Capped values"
        }
        return df_remediated, df_test_rem, metadata

class ClassImbalanceRemediator(BaseRemediator):
    def __init__(self, strategy: str = 'smote', random_state: int = 42):
        self.strategy = strategy.lower()
        self.random_state = random_state
        if self.strategy not in ['random_oversampling', 'random_undersampling', 'smote']:
            raise ValueError("Strategy must be one of: 'random_oversampling', 'random_undersampling', 'smote'.")

    def remediate(self, df: pd.DataFrame, target_col: Optional[str] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        if not target_col or target_col not in df.columns:
            raise ValueError("Target column must be specified for class imbalance remediation.")
            
        # Drop rows with NaN in target
        df_remediated = df.dropna(subset=[target_col]).copy()
        
        # Check if we have missing values in features, as SMOTE fails with NaNs
        # In a real pipeline, imputation should happen first
        X = df_remediated.drop(columns=[target_col])
        y = df_remediated[target_col]
        
        has_nans = X.isna().any().any()
        
        if self.strategy == 'smote':
            if has_nans:
                raise ValueError("SMOTE cannot handle missing values. Apply MissingValueRemediator first.")
            min_class_count = int(y.value_counts().min())
            if min_class_count < 2:
                raise ValueError("SMOTE requires at least 2 samples in the minority class.")
            k_neighbors = min(5, min_class_count - 1)
            resampler = SMOTE(random_state=self.random_state, k_neighbors=k_neighbors)
            
        elif self.strategy == 'random_oversampling':
            resampler = RandomOverSampler(random_state=self.random_state)
            
        elif self.strategy == 'random_undersampling':
            resampler = RandomUnderSampler(random_state=self.random_state)

        # Apply resampling (Note: RandomUnderSampler/OverSampler can handle categorical if configured, 
        # but SMOTE only handles numerical natively unless SMOTENC is used. Assuming numerical for MVP)
        # Select numerical columns for simplicity if needed, or just let imblearn try.
        # Random samplers handle all data because they just duplicate/drop rows.
        if self.strategy == 'smote':
            num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
            if not num_cols:
                 return df, {"strategy": self.strategy, "error": "No numerical columns for SMOTE."}
            X_num = X[num_cols]
            X_res, y_res = resampler.fit_resample(X_num, y)
            # Combine back (dropping non-numerical for simplicity during SMOTE in MVP)
            df_remediated = pd.concat([X_res, y_res], axis=1)
        else:
            X_res, y_res = resampler.fit_resample(X, y)
            df_remediated = pd.concat([X_res, y_res], axis=1)
            
        metadata = {
            "remediation_type": "ClassImbalance",
            "strategy": self.strategy,
            "original_shape": df.shape,
            "new_shape": df_remediated.shape,
            "random_state": self.random_state
        }
        return df_remediated, metadata


class DuplicateRecordRemediator(BaseRemediator):
    """
    Removes duplicate observations using exact or feature-level deduplication strategies.
    """
    def __init__(self, strategy: str = 'exact_deduplication'):
        self.strategy = strategy.lower()
        if self.strategy not in ['exact_deduplication', 'feature_deduplication']:
            raise ValueError("Strategy must be one of: 'exact_deduplication', 'feature_deduplication'.")

    def remediate(self, df: pd.DataFrame, target_col: Optional[str] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        df_remediated = df.copy()
        initial_len = len(df_remediated)

        if self.strategy == 'exact_deduplication':
            df_remediated = df_remediated.drop_duplicates(keep='first').reset_index(drop=True)
        elif self.strategy == 'feature_deduplication':
            feature_cols = [c for c in df_remediated.columns if c != target_col]
            if not feature_cols:
                df_remediated = df_remediated.drop_duplicates(keep='first').reset_index(drop=True)
            elif target_col and target_col in df_remediated.columns:
                # Remove exact duplicates first, then resolve feature-identical rows via majority target vote
                df_remediated = df_remediated.drop_duplicates(keep='first').copy()
                # Group by feature columns (treating NaNs as equal) to resolve any label conflicts
                grouped = df_remediated.groupby(feature_cols, dropna=False, sort=False)
                kept_rows = []
                for _, group in grouped:
                    if len(group) == 1:
                        kept_rows.append(group.iloc[0])
                    else:
                        counts = group[target_col].value_counts()
                        if len(counts) > 1 and counts.iloc[0] == counts.iloc[1]:
                            # Exact label tie among identical feature vectors -> drop ambiguous rows
                            continue
                        majority_label = counts.index[0]
                        row = group.iloc[0].copy()
                        row[target_col] = majority_label
                        kept_rows.append(row)
                df_remediated = pd.DataFrame(kept_rows).reset_index(drop=True) if kept_rows else df_remediated.iloc[0:0].copy()
            else:
                df_remediated = df_remediated.drop_duplicates(subset=feature_cols, keep='first').reset_index(drop=True)

        rows_removed = initial_len - len(df_remediated)
        metadata = {
            "remediation_type": "DuplicateRecords",
            "strategy": self.strategy,
            "original_rows": initial_len,
            "remaining_rows": len(df_remediated),
            "rows_removed": rows_removed
        }
        return df_remediated, metadata


def _build_feature_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=[np.number]).columns.tolist()

    transformers = []
    if numeric_features:
        transformers.append((
            'num',
            Pipeline(steps=[('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())]),
            numeric_features
        ))
    if categorical_features:
        transformers.append((
            'cat',
            Pipeline(steps=[('imputer', SimpleImputer(strategy='most_frequent')), ('onehot', OneHotEncoder(handle_unknown='ignore'))]),
            categorical_features
        ))
    return ColumnTransformer(transformers=transformers)


class MislabeledDataRemediator(BaseRemediator):
    """
    Mitigates target label noise using either out-of-fold confident noise filtering
    or distance-weighted k-Nearest Neighbors consensus relabeling.
    """
    def __init__(self, strategy: str = 'noise_filtering', n_neighbors: int = 5, confidence_threshold: float = 0.6, random_state: int = 42):
        self.strategy = strategy.lower()
        self.n_neighbors = n_neighbors
        self.confidence_threshold = confidence_threshold
        self.random_state = random_state
        if self.strategy not in ['noise_filtering', 'knn_relabeling']:
            raise ValueError("Strategy must be one of: 'noise_filtering', 'knn_relabeling'.")

    def remediate(self, df: pd.DataFrame, target_col: Optional[str] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        if not target_col or target_col not in df.columns:
            raise ValueError("Target column must be specified for mislabeled data remediation.")

        df_remediated = df.dropna(subset=[target_col]).copy().reset_index(drop=True)
        initial_len = len(df_remediated)
        y = df_remediated[target_col]
        class_counts = y.value_counts()

        if len(class_counts) < 2 or initial_len < 6:
            return df_remediated, {
                "remediation_type": "MislabeledData",
                "strategy": self.strategy,
                "rows_modified": 0,
                "note": "Dataset too small or single-class for label-noise remediation."
            }

        X = df_remediated.drop(columns=[target_col])
        preprocessor = _build_feature_preprocessor(X)
        X_proc = preprocessor.fit_transform(X)
        if hasattr(X_proc, 'toarray'):
            X_proc = X_proc.toarray()

        classes = np.unique(y)
        class_to_idx = {c: i for i, c in enumerate(classes)}
        y_idx = np.array([class_to_idx[val] for val in y])

        if self.strategy == 'noise_filtering':
            min_count = int(class_counts.min())
            n_splits = min(3, min_count)
            if n_splits < 2:
                return df_remediated, {
                    "remediation_type": "MislabeledData",
                    "strategy": self.strategy,
                    "rows_modified": 0,
                    "note": "Insufficient minority samples for cross-validated noise filtering."
                }

            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
            oof_probs = np.zeros((initial_len, len(classes)))
            for train_idx, val_idx in skf.split(X_proc, y_idx):
                clf = RandomForestClassifier(n_estimators=30, random_state=self.random_state, n_jobs=-1)
                clf.fit(X_proc[train_idx], y_idx[train_idx])
                probs = clf.predict_proba(X_proc[val_idx])
                for col_i, cls_val in enumerate(clf.classes_):
                    oof_probs[val_idx, cls_val] = probs[:, col_i]

            pred_idx = np.argmax(oof_probs, axis=1)
            pred_conf = np.max(oof_probs, axis=1)
            suspected_noise = (pred_idx != y_idx) & (pred_conf >= self.confidence_threshold)

            keep_mask = ~suspected_noise
            # Safeguard: ensure every class keeps at least 2 samples
            for cls_i in range(len(classes)):
                cls_positions = np.where(y_idx == cls_i)[0]
                kept_cls = np.where((y_idx == cls_i) & keep_mask)[0]
                if len(kept_cls) < 2:
                    # Keep highest confidence samples for this class
                    cls_own_conf = oof_probs[cls_positions, cls_i]
                    top_keep = cls_positions[np.argsort(cls_own_conf)[-min(2, len(cls_positions)):]]
                    keep_mask[top_keep] = True

            df_remediated = df_remediated.loc[keep_mask].reset_index(drop=True)
            rows_filtered = initial_len - len(df_remediated)
            return df_remediated, {
                "remediation_type": "MislabeledData",
                "strategy": self.strategy,
                "original_rows": initial_len,
                "remaining_rows": len(df_remediated),
                "rows_filtered": rows_filtered
            }

        else:  # knn_relabeling
            k = min(self.n_neighbors, initial_len - 1)
            knn = KNeighborsClassifier(n_neighbors=k, weights='distance')
            knn.fit(X_proc, y_idx)
            # Query k+1 neighbors and exclude self (index 0 when distance==0 or exact match)
            dists, nbr_idxs = knn.kneighbors(X_proc, n_neighbors=k + 1)

            labels_corrected = 0
            new_y = y.to_numpy().copy()
            for i in range(initial_len):
                nbrs = [idx for idx in nbr_idxs[i] if idx != i][:k]
                nbr_dists = [d for idx, d in zip(nbr_idxs[i], dists[i]) if idx != i][:k]
                if not nbrs:
                    continue
                weights = np.array([1.0 / (d + 1e-6) for d in nbr_dists])
                class_weights = np.zeros(len(classes))
                for n_idx, w in zip(nbrs, weights):
                    class_weights[y_idx[n_idx]] += w
                total_w = class_weights.sum()
                if total_w <= 0:
                    continue
                best_cls_idx = int(np.argmax(class_weights))
                conf = class_weights[best_cls_idx] / total_w
                if best_cls_idx != y_idx[i] and conf >= self.confidence_threshold:
                    new_y[i] = classes[best_cls_idx]
                    labels_corrected += 1

            df_remediated[target_col] = new_y
            return df_remediated, {
                "remediation_type": "MislabeledData",
                "strategy": self.strategy,
                "total_rows": initial_len,
                "labels_corrected": labels_corrected,
                "n_neighbors": k
            }


class AutoRemediator(BaseRemediator):
    """
    Sequential automated remediation pipeline for already-corrupted real-world datasets.
    Detects and fixes duplicates, missing values, numerical outliers, and severe class imbalance.
    """
    def __init__(self, random_state: int = 42):
        self.random_state = random_state

    def _run_pipeline(
        self,
        df_train: pd.DataFrame,
        df_test: Optional[pd.DataFrame],
        target_col: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], Dict[str, Any]]:
        df_tr = df_train.copy()
        df_te = df_test.copy() if df_test is not None else None
        steps_applied: List[str] = []
        details: Dict[str, Any] = {}

        # 1. Exact Deduplication (train only)
        dup_count = int(df_tr.duplicated().sum())
        if dup_count > 0:
            dedup = DuplicateRecordRemediator(strategy='exact_deduplication')
            df_tr, dedup_meta = dedup.remediate(df_tr, target_col=target_col)
            steps_applied.append('exact_deduplication')
            details['deduplication'] = dedup_meta

        # 2. Missing Value Imputation (fit on train, transform test)
        feature_cols = [c for c in df_tr.columns if c != target_col]
        has_na = df_tr[feature_cols].isna().any().any() or (df_te is not None and df_te[feature_cols].isna().any().any())
        if has_na:
            has_num = len(df_tr[feature_cols].select_dtypes(include=[np.number]).columns) > 0
            mv_strategy = 'knn' if has_num and len(df_tr) >= 10 else 'median'
            mv_rem = MissingValueRemediator(strategy=mv_strategy)
            df_tr, df_te, mv_meta = mv_rem._fit_transform_pair(df_tr, df_te, target_col=target_col)
            steps_applied.append(f'missing_values ({mv_strategy})')
            details['missing_values'] = mv_meta

        # 3. Outlier Clipping via IQR (fit bounds on train, clip test)
        num_cols = [c for c in df_tr.select_dtypes(include=[np.number]).columns if c != target_col]
        has_outliers = False
        for col in num_cols:
            q1, q3 = df_tr[col].quantile(0.25), df_tr[col].quantile(0.75)
            iqr = q3 - q1
            if iqr > 0 and ((df_tr[col] < q1 - 1.5 * iqr) | (df_tr[col] > q3 + 1.5 * iqr)).any():
                has_outliers = True
                break
        if has_outliers:
            out_rem = OutlierRemediator(strategy='iqr')
            df_tr, df_te, out_meta = out_rem._remediate_internal(df_tr, df_te, target_col=target_col)
            steps_applied.append('outliers (iqr)')
            details['outliers'] = out_meta

        # 4. Class Imbalance Rebalancing (train only, if minority ratio < 0.5 and sufficient samples)
        if target_col and target_col in df_tr.columns:
            counts = df_tr[target_col].value_counts()
            if len(counts) >= 2:
                ratio = float(counts.min()) / float(counts.max())
                if ratio < 0.5 and int(counts.min()) >= 2:
                    imb_strategy = 'random_oversampling'
                    if len(df_tr.drop(columns=[target_col]).select_dtypes(exclude=[np.number]).columns) == 0 and not df_tr.drop(columns=[target_col]).isna().any().any():
                        imb_strategy = 'smote'
                    imb_rem = ClassImbalanceRemediator(strategy=imb_strategy, random_state=self.random_state)
                    df_tr, imb_meta = imb_rem.remediate(df_tr, target_col=target_col)
                    steps_applied.append(f'class_imbalance ({imb_strategy})')
                    details['class_imbalance'] = imb_meta

        metadata = {
            "remediation_type": "AutoRemediate",
            "strategy": "auto_remediate",
            "steps_applied": steps_applied if steps_applied else ["no_defects_detected"],
            "details": details
        }
        return df_tr, df_te, metadata

    def remediate(self, df: pd.DataFrame, target_col: Optional[str] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        df_rem, _, metadata = self._run_pipeline(df, None, target_col=target_col)
        return df_rem, metadata

    def remediate_split(
        self,
        df_train: pd.DataFrame,
        df_test: pd.DataFrame,
        target_col: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
        df_tr, df_te, metadata = self._run_pipeline(df_train, df_test, target_col=target_col)
        return df_tr, df_te, metadata
