"""Utilities for data loading of memory-based tasks."""
# TODO: for the clean code release, consider create a common interface for memory and #
# forecasting dataset, as there is a lot of duplicate code.

__all__ = ["MemoryDataset"]

from dataclasses import dataclass
from enum import Enum

import pandas as pd
from torch import Tensor


@dataclass
class MemoryDatasetConfig:
    """Configuration for a memory-based dataset.

    Attributes
    ----------
    name : str
        Name of the dataset.
    delays : list[int]
        List of valid delays for the dataset.
    n_features : int
        Number of features in the dataset.
    path : str
        Template path for the dataset files, formatted with name and delay.
    train_size : int
        Number of training samples.
    val_size : int
        Number of validation samples.
    test_size : int
        Number of test samples.
    """

    name: str
    delays: list[int]
    n_features: int = 1
    path: str = "../datasets/memory/{name}/{name}{delay}.csv"
    
    # splits
    train_size: int = 4000
    val_size: int = 1000
    test_size: int = 1000

    def _validate_delay(self, delay: int) -> None:
        """Check whether the given delay is valid for this dataset.

        Raises
        ------
        ValueError
            If the delay is not in the list of valid delays for this dataset.
        """
        if delay not in self.delays:
            raise ValueError(
                f"Invalid dataset {self.name} with delay {delay}. "
                f"Options are {self.delays}."
            )

    def get_file_path(self, delay: int) -> str:
        """Get the file path for a specific delay."""
        self._validate_delay(delay)
        return self.path.format(name=self.name, delay=delay)

    def end_train(self) -> int:
        """Return the end index for the trainign set."""
        return self.train_size

    def end_val(self) -> int:
        """Return the end index for the validation set."""
        return self.train_size + self.val_size

    def end_test(self) -> int:
        """Return the end index for the test set."""
        return self.train_size + self.val_size + self.test_size


class MemoryDataset(Enum):
    """Enum containing available memory-based datasets.

    Available memory-based datasets are 'ctXOR' [1]_ and 'SinMem' [2]_, each with their
    respective delays.

    The ctXOR task consists in predicting
        y[t] = sign(r[t - delay]) * abs(r[t - delay])^2,
    where r[t - delay] = x[t - delay - 1] * x[t - delay].

    The SinMem task consists in predicting
        y[t] = sin(pi * x[t - delay]).

    Attributes
    ----------
    CTXOR : MemoryDatasetConfig
        Configuration for the ctXOR dataset.
    SINMEM : MemoryDatasetConfig
        Configuration for the SinMem dataset.

    References
    .. [1] Verstraeten, David, et al. "Memory versus non-linearity in reservoirs." The
    2010 international joint conference on neural networks (IJCNN). IEEE, 2010.
    .. [2] Inubushi, Masanobu, and Kazuyuki Yoshimura. "Reservoir computing beyond
    memory-nonlinearity trade-off." Scientific reports 7.1 (2017): 10199.
    """

    CTXOR = MemoryDatasetConfig(name="ctxor", delays=[5, 10])
    SINMEM = MemoryDatasetConfig(name="sinmem", delays=[10, 20])

    def load_data(
        self, device, delay: int, washout: int = 200
    ) -> tuple[tuple[Tensor, Tensor], ...]:
        """Load data for a specific delay and return train-val-test splits.

        Parameters
        ----------
        name : str
            Name of the dataset.
        delay : int
            Delay to use for loading the dataset (i.e., how many steps in the past to
            predict).
        washout : int, optional
            Number of initial steps to discard for the training set, to warmup the
            reservoir.

        Returns
        -------
        tuple[tuple[Tensor, Tensor], ...]
            A tuple containing data and labels for train, validation and test splits,
            respectively.
        """
        print(f"Loading {self} with delay {delay}")
        config = self.value
        path = config.get_file_path(delay)

        data = pd.read_csv(path, header=None).transpose()

        # 6k steps
        x = Tensor(data.iloc[0].values).float().reshape(-1, config.n_features)
        y = Tensor(data.iloc[1].values).float()

        # 4k train
        x_train = x[: config.end_train()]
        y_train = y[washout : config.end_train()]

        # 1k validation
        x_val = x[config.end_train() : config.end_val()]
        y_val = y[config.end_train() + washout : config.end_val()]

        # 1k test
        x_test = x[config.end_val() : config.end_test()]
        y_test = y[config.end_val() + washout : config.end_test()]

        x_train = x_train.to(device)
        y_train = y_train.to(device)
        x_val = x_val.to(device)
        y_val = y_val.to(device)
        x_test = x_test.to(device)
        y_test = y_test.to(device)

        return (x_train, y_train), (x_val, y_val), (x_test, y_test)
