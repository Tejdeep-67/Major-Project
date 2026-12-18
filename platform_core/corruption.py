import pandas as pd
import numpy as np
from abc import ABC, abstractmethod
from typing import Tuple, Dict, Any, Optional, List

class BaseCorruptor(ABC):
    """
    Abstract base class for all data quality corruptors.
    """
    def __init__(self, random_state: int = 42):
        self.random_state = random_state

    @abstractmethod
    def corrupt(self, df: pd.DataFrame, target_col: Optional[str] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Corrupts the dataframe and returns the corrupted dataframe along with metadata.
        """
        pass

class MissingValueCorruptor(BaseCorruptor):
    """
    Injects missing values (NaNs) into the dataset at a given severity rate.
    Adapts the concept from DQ4AI's completeness/missing value polluters.
    """
    def __init__(self, severity: float = 0.1, random_state: int = 42):
        super().__init__(random_state)
        if not 0 <= severity <= 1:
            raise ValueError("Severity must be between 0 and 1.")
        self.severity = severity

    def corrupt(self, df: pd.DataFrame, target_col: Optional[str] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        df_corrupted = df.copy().reset_index(drop=True)
        np.random.seed(self.random_state)
        
        cols_to_corrupt = df_corrupted.columns.tolist()
        if target_col and target_col in cols_to_corrupt:
            cols_to_corrupt.remove(target_col)
            
        total_cells = df_corrupted.shape[0] * len(cols_to_corrupt)
        n_missing = int(total_cells * self.severity)
        
        if n_missing > 0:
            # Cast integer columns to float upfront so NaN assignment works in strict pandas 3.0+
            for c_name in cols_to_corrupt:
                if pd.api.types.is_integer_dtype(df_corrupted[c_name]):
                    df_corrupted[c_name] = df_corrupted[c_name].astype(float)
            # Flatten indices, sample, and convert back to 2D coordinates
            flat_indices = np.random.choice(total_cells, n_missing, replace=False)
            rows = flat_indices // len(cols_to_corrupt)
            cols = flat_indices % len(cols_to_corrupt)
            
            # Assign NaNs
            for r, c in zip(rows, cols):
                df_corrupted.iat[r, df_corrupted.columns.get_loc(cols_to_corrupt[c])] = np.nan
                
        metadata = {
            "corruption_type": "MissingValues",
            "severity": self.severity,
            "cells_corrupted": n_missing,
            "random_state": self.random_state
        }
        return df_corrupted, metadata

class OutlierCorruptor(BaseCorruptor):
    """
    Injects outliers into numerical columns of the dataset.
    Severity dictates the percentage of rows that will receive an outlier in a random numerical column.
    """
    def __init__(self, severity: float = 0.05, random_state: int = 42, multiplier: float = 5.0):
        super().__init__(random_state)
        if not 0 <= severity <= 1:
            raise ValueError("Severity must be between 0 and 1.")
        self.severity = severity
        self.multiplier = multiplier

    def corrupt(self, df: pd.DataFrame, target_col: Optional[str] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        df_corrupted = df.copy().reset_index(drop=True)
        np.random.seed(self.random_state)
        
        numerical_cols = df_corrupted.select_dtypes(include=[np.number]).columns.tolist()
        if target_col and target_col in numerical_cols:
            numerical_cols.remove(target_col)
            
        if not numerical_cols:
            return df_corrupted, {"corruption_type": "Outliers", "severity": self.severity, "cells_corrupted": 0, "random_state": self.random_state, "error": "No numerical columns found."}

        n_rows = df_corrupted.shape[0]
        n_outliers = int(n_rows * self.severity)
        
        outliers_injected = 0
        if n_outliers > 0:
            # Cast integer columns to float upfront so float outlier values do not fail in pandas 3.0+
            for col in numerical_cols:
                if pd.api.types.is_integer_dtype(df_corrupted[col]):
                    df_corrupted[col] = df_corrupted[col].astype(float)
            row_indices = np.random.choice(n_rows, n_outliers, replace=False)
            
            for row_idx in row_indices:
                col = np.random.choice(numerical_cols)
                val = df_corrupted.at[row_idx, col]
                
                # If NaN, we skip or use a default baseline. We'll skip for simplicity.
                if pd.isna(val):
                    continue
                    
                col_std = df_corrupted[col].std()
                col_mean = df_corrupted[col].mean()
                
                if col_std == 0 or pd.isna(col_std):
                    col_std = 1.0
                
                # Create outlier by shifting value far away from mean
                direction = np.random.choice([1, -1])
                new_val = col_mean + direction * self.multiplier * col_std
                
                df_corrupted.at[row_idx, col] = new_val
                outliers_injected += 1
                
        metadata = {
            "corruption_type": "Outliers",
            "severity": self.severity,
            "cells_corrupted": outliers_injected,
            "multiplier": self.multiplier,
            "random_state": self.random_state
        }
        return df_corrupted, metadata


class ClassImbalanceCorruptor(BaseCorruptor):
    """
    Modifies the dataset to artificially create or exacerbate class imbalance.
    Severity specifies the fraction of the MINORITY class to remove. 
    e.g. Severity = 0.5 removes 50% of the minority class samples.
    Adapts the basic idea of DQ4AI's classbalance polluter.
    """
    def __init__(self, severity: float = 0.5, random_state: int = 42):
        super().__init__(random_state)
        if not 0 <= severity < 1:
            raise ValueError("Severity must be between 0 and 0.99 for class imbalance.")
        self.severity = severity

    def corrupt(self, df: pd.DataFrame, target_col: Optional[str] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        if not target_col or target_col not in df.columns:
            raise ValueError("A valid target_col must be provided for Class Imbalance corruption.")
            
        df_corrupted = df.copy()
        np.random.seed(self.random_state)
        
        class_counts = df_corrupted[target_col].value_counts()
        if len(class_counts) < 2:
            return df_corrupted, {"corruption_type": "ClassImbalance", "error": "Target must have at least 2 classes."}
            
        minority_class = class_counts.idxmin()
        minority_indices = df_corrupted[df_corrupted[target_col] == minority_class].index.tolist()
        
        n_to_drop = int(len(minority_indices) * self.severity)
        
        if n_to_drop > 0:
            indices_to_drop = np.random.choice(minority_indices, n_to_drop, replace=False)
            df_corrupted = df_corrupted.drop(index=indices_to_drop).reset_index(drop=True)
            
        metadata = {
            "corruption_type": "ClassImbalance",
            "severity": self.severity,
            "rows_dropped": n_to_drop,
            "minority_class": minority_class,
            "original_distribution": class_counts.to_dict(),
            "new_distribution": df_corrupted[target_col].value_counts().to_dict(),
            "random_state": self.random_state
        }
        return df_corrupted, metadata


class DuplicateRecordCorruptor(BaseCorruptor):
    """
    Injects exact duplicate observations into the dataset at a given severity rate.
    Severity determines the proportion of additional duplicated rows relative to dataset length.
    """
    def __init__(self, severity: float = 0.1, random_state: int = 42):
        super().__init__(random_state)
        if not 0 <= severity <= 1:
            raise ValueError("Severity must be between 0 and 1.")
        self.severity = severity

    def corrupt(self, df: pd.DataFrame, target_col: Optional[str] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        df_corrupted = df.copy()
        rng = np.random.default_rng(self.random_state)

        original_rows = len(df_corrupted)
        n_duplicates = int(original_rows * self.severity)

        if n_duplicates > 0 and original_rows > 0:
            dup_indices = rng.choice(df_corrupted.index.to_numpy(), size=n_duplicates, replace=True)
            df_dups = df_corrupted.loc[dup_indices].copy()
            df_corrupted = pd.concat([df_corrupted, df_dups], ignore_index=True)
            df_corrupted = df_corrupted.sample(frac=1.0, random_state=self.random_state).reset_index(drop=True)

        metadata = {
            "corruption_type": "DuplicateRecords",
            "severity": self.severity,
            "rows_duplicated": n_duplicates,
            "original_rows": original_rows,
            "new_rows": len(df_corrupted),
            "random_state": self.random_state
        }
        return df_corrupted, metadata


class MislabeledDataCorruptor(BaseCorruptor):
    """
    Injects target label noise by flipping target values for a severity-controlled fraction of rows.
    """
    def __init__(self, severity: float = 0.1, random_state: int = 42):
        super().__init__(random_state)
        if not 0 <= severity <= 1:
            raise ValueError("Severity must be between 0 and 1.")
        self.severity = severity

    def corrupt(self, df: pd.DataFrame, target_col: Optional[str] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        if not target_col or target_col not in df.columns:
            raise ValueError("A valid target_col must be provided for Mislabeled Data corruption.")

        df_corrupted = df.copy()
        rng = np.random.default_rng(self.random_state)

        valid_mask = df_corrupted[target_col].notna()
        valid_indices = df_corrupted.index[valid_mask].to_numpy()
        unique_classes = df_corrupted.loc[valid_indices, target_col].unique().tolist()

        if len(unique_classes) < 2:
            return df_corrupted, {
                "corruption_type": "MislabeledData",
                "severity": self.severity,
                "labels_flipped": 0,
                "error": "Target column must contain at least 2 distinct classes."
            }

        n_flip = int(len(valid_indices) * self.severity)
        flipped = 0
        if n_flip > 0:
            chosen_indices = rng.choice(valid_indices, size=n_flip, replace=False)
            for idx in chosen_indices:
                current_val = df_corrupted.at[idx, target_col]
                other_classes = [c for c in unique_classes if c != current_val]
                new_val = other_classes[int(rng.integers(0, len(other_classes)))]
                df_corrupted.at[idx, target_col] = new_val
                flipped += 1

        metadata = {
            "corruption_type": "MislabeledData",
            "severity": self.severity,
            "labels_flipped": flipped,
            "total_rows": len(df_corrupted),
            "random_state": self.random_state
        }
        return df_corrupted, metadata
