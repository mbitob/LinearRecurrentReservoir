"""
ETTh1 Dataset Preprocessing
Replicates the C++ preprocessing pipeline from the benchmarks.hpp code.
"""

import os
import numpy as np
import pandas as pd
import torch


DATA_DIR = 'datasets/regression/ETT-small/'
DELAYS = [1, 96, 192, 336, 720]

class ETTLoader:    
    def __init__(
        self,
        name: str,
        delay: int,
        washout: int = 500,
    ):
        if delay not in DELAYS:
            raise ValueError(f"Unsupported delay: {delay}. Supported delays: {DELAYS}")
        
        self.name = name
        self.delay = delay
        self.washout = washout

        self.path = os.path.abspath(
            os.path.join(
                os.path.dirname(__file__), "..", "..", f"{DATA_DIR}", f"{name}.csv"
            )
        )

        # multivariate
        self.features = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
        
        if name in ['ETTh1', 'ETTh2']:
            train_end = 12 * 30 * 24
            val_end = train_end + 4 * 30 * 24
            test_end = val_end + 4 * 30 * 24
        elif name in ['ETTm1', 'ETTm2']:
            train_end = 12 * 30 * 24 * 4
            val_end = train_end + 4 * 30 * 24 * 4
            test_end = val_end + 4 * 30 * 24 * 4
        else:
            raise ValueError(f"Unsupported dataset: {name}")
        
        self.train_end = train_end
        self.valid_end = val_end
        self.test_end = test_end
        
        self.train_mean_ = None
        self.train_std_ = None
        
    def _load_data(self) -> pd.DataFrame:
        """Load the CSV file and extract relevant features."""
        df = pd.read_csv(self.path)
        
        # extract only the features we need (skip 'date' column)
        df = df[self.features]
        
        print(f"Loaded {self.name} dataset.")
        print(f"# samples: {len(df)}")
        print(f"# features: {len(self.features)}")
        print(f"features: {', '.join(self.features)}")
        
        return df
    
    def _split_data(
        self,
        df: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split data into train/valid/test sets."""

        train = df.iloc[:self.train_end].copy()
        valid = df.iloc[self.train_end:self.valid_end].copy()
        test = df.iloc[self.valid_end:self.test_end].copy()
        
        print(f"Dataset train has {len(train)} points.")
        print(f"Dataset valid has {len(valid)} points.")
        print(f"Dataset test has {len(test)} points.")
        
        return train, valid, test
    
    def _normalize(
        self,
        train: pd.DataFrame,
        valid: pd.DataFrame,
        test: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Normalize data using training set statistics.
        
        Uses z-score normalization: (x - mean) / std
        Uses population std (ddof=0) to match C++ AF_VARIANCE_POPULATION
        
        Parameters
        ----------
        train : pd.DataFrame
            Training data
        valid : pd.DataFrame
            Validation data
        test : pd.DataFrame
            Test data
            
        Returns
        -------
        train_norm : pd.DataFrame
            Normalized training data
        valid_norm : pd.DataFrame
            Normalized validation data
        test_norm : pd.DataFrame
            Normalized test data
        """
        # compute statistics from training data only
        self.train_mean_ = train.mean(axis=0)
        self.train_std_ = train.std(axis=0, ddof=0)  # ddof=0 for population std
        
        # apply normalization to all splits
        train_norm = (train - self.train_mean_) / self.train_std_
        valid_norm = (valid - self.train_mean_) / self.train_std_
        test_norm = (test - self.train_mean_) / self.train_std_
        
        return train_norm, valid_norm, test_norm
    
    def _clamp_outliers(self, data: pd.DataFrame) -> pd.DataFrame:
        """Clip outliers in data to [-10, 10] range."""
        return data.clip(lower=-10.0, upper=10.0)
    
    def _preprocess(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Complete preprocessing pipeline.
        
        Returns
        -------
        train : pd.DataFrame
            Preprocessed training data (normalized + clamped)
        valid : pd.DataFrame
            Preprocessed validation data (normalized only)
        test : pd.DataFrame
            Preprocessed test data (normalized only)
        """
        # load data
        df = self._load_data()
        
        # split into train/valid/test
        train, valid, test = self._split_data(df)
        
        # normalize using training statistics
        train, valid, test = self._normalize(train, valid, test)
        
        # clip outliers in training data only
        train = self._clamp_outliers(train)

        return train, valid, test
    
    def get_data(self,) -> tuple[np.ndarray, np.ndarray]:
        train_df, val_df, test_df = self._preprocess()
    
        # convert dataframes to tensors
        train_array = train_df.values
        val_array = val_df.values
        test_array = test_df.values
        
        # create feature-target pairs with washout and delay offset
        # features: from start to (end - delay)
        # targets: from (washout + delay) to end
        x_train = torch.tensor(train_array[:-self.delay], dtype=torch.float32)
        y_train = torch.tensor(train_array[self.washout + self.delay:], dtype=torch.float32)
        
        x_val = torch.tensor(val_array[:-self.delay], dtype=torch.float32)
        y_val = torch.tensor(val_array[self.delay:], dtype=torch.float32)
        
        x_test = torch.tensor(test_array[:-self.delay], dtype=torch.float32)
        y_test = torch.tensor(test_array[self.delay:], dtype=torch.float32)
        
        train = (x_train, y_train)
        val = (x_val, y_val)
        test = (x_test, y_test)
        
        return train, val, test