import os
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

class MLEvaluator:
    """
    Machine Learning Evaluation Pipeline for tabular datasets.
    Handles train/test splitting, numerical/categorical preprocessing (without leakage),
    model training, and evaluation across five supervised classifiers.
    """
    SUPPORTED_MODELS = [
        'logistic_regression',
        'decision_tree',
        'random_forest',
        'svm',
        'xgboost',
    ]

    def __init__(self, model_name: str = 'logistic_regression', test_size: float = 0.2, random_state: int = 42):
        self.model_name = model_name.lower()
        self.test_size = test_size
        self.random_state = random_state

        n_jobs = 1 if os.environ.get('RENDER') else -1
        if self.model_name == 'logistic_regression':
            self.model = LogisticRegression(random_state=random_state, max_iter=1000)
        elif self.model_name == 'decision_tree':
            self.model = DecisionTreeClassifier(random_state=random_state)
        elif self.model_name == 'random_forest':
            self.model = RandomForestClassifier(n_estimators=50, random_state=random_state, n_jobs=n_jobs)
        elif self.model_name == 'svm':
            self.model = SVC(kernel='rbf', probability=True, random_state=random_state)
        elif self.model_name == 'xgboost':
            self.model = XGBClassifier(n_estimators=50, max_depth=4, random_state=random_state, eval_metric='logloss', n_jobs=n_jobs)
        else:
            raise ValueError(
                "Unsupported model. Choose from: 'logistic_regression', 'decision_tree', 'random_forest', 'svm', 'xgboost'."
            )

    def _fit_and_evaluate(
        self,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_train: pd.Series,
        y_test: pd.Series,
        target_col: str,
        original_shape: tuple,
    ):
        numeric_features = X_train.select_dtypes(include=[np.number]).columns.tolist()
        categorical_features = X_train.select_dtypes(exclude=[np.number]).columns.tolist()

        # Align X_test columns to X_train columns in case remediation dropped/selected columns (e.g. SMOTE)
        common_cols = [c for c in X_train.columns if c in X_test.columns]
        X_train = X_train[common_cols]
        X_test = X_test[common_cols]
        numeric_features = [c for c in numeric_features if c in common_cols]
        categorical_features = [c for c in categorical_features if c in common_cols]

        # Exclude high-cardinality unique identifier columns (e.g. customerID) consistently across streams
        if len(X_train) >= 50:
            id_cols = [
                c for c in categorical_features
                if (X_train[c].nunique(dropna=True) > 50 and (X_train[c].nunique(dropna=True) / max(len(X_train), 1)) >= 0.90)
                or (len(X_test) >= 20 and X_test[c].nunique(dropna=True) > 15 and (X_test[c].nunique(dropna=True) / max(len(X_test), 1)) >= 0.90)
            ]
            if id_cols:
                categorical_features = [c for c in categorical_features if c not in id_cols]
                common_cols = [c for c in common_cols if c not in id_cols]
                X_train = X_train[common_cols]
                X_test = X_test[common_cols]

        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])

        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', max_categories=30))
        ])

        transformers = []
        if numeric_features:
            transformers.append(('num', numeric_transformer, numeric_features))
        if categorical_features:
            transformers.append(('cat', categorical_transformer, categorical_features))

        preprocessor = ColumnTransformer(transformers=transformers)

        clf = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', self.model)
        ])

        label_encoder: Optional[LabelEncoder] = None
        if self.model_name == 'xgboost':
            label_encoder = LabelEncoder()
            label_encoder.fit(np.concatenate([np.asarray(y_train), np.asarray(y_test)]))
            y_train_fit = label_encoder.transform(np.asarray(y_train))
            clf.fit(X_train, y_train_fit)
            y_pred_raw = clf.predict(X_test)
            y_pred = label_encoder.inverse_transform(np.asarray(y_pred_raw, dtype=int))
        else:
            clf.fit(X_train, y_train)
            y_pred = clf.predict(X_test)

        y_test_arr = np.asarray(y_test)
        y_pred_arr = np.asarray(y_pred)
        classes = np.unique(np.concatenate([np.asarray(y_train), y_test_arr]))
        is_binary = len(classes) == 2
        average_method = 'binary' if is_binary else 'macro'

        # Ensure pos_label handles non-0/1 binary targets safely
        pos_label = classes[1] if is_binary else 1
        if is_binary and set(classes.tolist()) == {0, 1}:
            pos_label = 1

        if is_binary:
            precision_val = precision_score(y_test_arr, y_pred_arr, average='binary', pos_label=pos_label, zero_division=0)
            recall_val = recall_score(y_test_arr, y_pred_arr, average='binary', pos_label=pos_label, zero_division=0)
            f1_val = f1_score(y_test_arr, y_pred_arr, average='binary', pos_label=pos_label, zero_division=0)
        else:
            precision_val = precision_score(y_test_arr, y_pred_arr, average=average_method, zero_division=0)
            recall_val = recall_score(y_test_arr, y_pred_arr, average=average_method, zero_division=0)
            f1_val = f1_score(y_test_arr, y_pred_arr, average=average_method, zero_division=0)

        metrics: Dict[str, Any] = {
            'accuracy': float(accuracy_score(y_test_arr, y_pred_arr)),
            'precision': float(precision_val),
            'recall': float(recall_val),
            'f1_score': float(f1_val),
        }

        if hasattr(clf, "predict_proba"):
            try:
                y_proba = clf.predict_proba(X_test)
                if is_binary and y_proba.shape[1] >= 2:
                    pos_idx = 1
                    if label_encoder is not None:
                        pos_idx = int(label_encoder.transform([pos_label])[0])
                    elif hasattr(clf, 'classes_') and pos_label in clf.classes_:
                        pos_idx = int(list(clf.classes_).index(pos_label))
                    y_test_bin = (y_test_arr == pos_label).astype(int)
                    metrics['roc_auc'] = float(roc_auc_score(y_test_bin, y_proba[:, pos_idx]))
                elif not is_binary and len(np.unique(y_test_arr)) > 1:
                    metrics['roc_auc'] = float(roc_auc_score(y_test_arr, y_proba, multi_class='ovr', average='macro'))
                else:
                    metrics['roc_auc'] = None
            except ValueError:
                metrics['roc_auc'] = None
        else:
            metrics['roc_auc'] = None

        y_correct = [int(a == b) for a, b in zip(y_test_arr, y_pred_arr)]

        metrics_dict = {
            "model_name": self.model_name,
            "target_column": target_col,
            "dataset_shape": original_shape,
            "train_size": len(X_train),
            "test_size": len(X_test),
            "metrics": metrics,
            "y_correct": y_correct,
            "parameters": {
                "test_size": self.test_size,
                "random_state": self.random_state
            }
        }

        return metrics_dict, clf, X_test, y_test_arr, y_pred_arr

    def evaluate_split(self, df_train: pd.DataFrame, df_test: pd.DataFrame, target_col: str):
        """
        Evaluates the chosen model using pre-split training and test dataframes.
        Ensures identical paired test sets across experimental conditions.
        """
        if target_col not in df_train.columns or target_col not in df_test.columns:
            raise ValueError(f"Target column '{target_col}' not found in dataset.")

        df_tr = df_train.dropna(subset=[target_col]).copy()
        df_te = df_test.dropna(subset=[target_col]).copy()

        if len(df_tr) < 5 or len(df_te) < 2:
            raise ValueError("Dataset split is too small to train and evaluate.")

        X_train = df_tr.drop(columns=[target_col])
        y_train = df_tr[target_col]
        X_test = df_te.drop(columns=[target_col])
        y_test = df_te[target_col]

        return self._fit_and_evaluate(
            X_train, X_test, y_train, y_test,
            target_col=target_col,
            original_shape=(len(df_tr) + len(df_te), df_tr.shape[1]),
        )

    def evaluate(self, df: pd.DataFrame, target_col: str):
        """
        Evaluates the chosen model on the provided dataset (80:20 stratified split).
        Returns a structured dictionary of results alongside fitted pipeline and test predictions.
        """
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found in dataset.")

        df_clean = df.dropna(subset=[target_col]).copy()

        if len(df_clean) < 10:
            raise ValueError("Dataset is too small to split and evaluate.")

        X = df_clean.drop(columns=[target_col])
        y = df_clean[target_col]

        class_counts = y.value_counts()
        stratify_param = y if len(class_counts) > 1 and int(class_counts.min()) >= 2 else None

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state, stratify=stratify_param
        )

        return self._fit_and_evaluate(
            X_train, X_test, y_train, y_test,
            target_col=target_col,
            original_shape=df.shape,
        )
