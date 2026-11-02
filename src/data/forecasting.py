"""Utilities for data loading of forecasting tasks."""
# TODO: for the clean code release, consider create a common interface for memory and #
# forecasting dataset, as there is a lot of duplicate code.
# TODO: consider converting NARMA to a unique file where we delay the labels on the
# fly, rather than having two distincts files.

__all__ = ["ForecastingDataset"]

from dataclasses import dataclass
from enum import Enum

import pandas as pd
from torch import Tensor

from src.data.utils import get_lorenz96


@dataclass
class ForecastingDatasetConfig:
    """Configuration for a forecasting dataset.

    Attributes
    ----------
    name : str
        Name of the dataset.
    delays : list[int]
        List of valid (look-ahead) delays for the dataset.
    splits : list[int]
        List of sizes for the train, validation, and test splits.
    n_features : int
        Number of features in the dataset.
    path : str
        Template path for the dataset files, formatted with name and delay.
    """

    name: str
    delays: list[int]
    splits: list[int]  # train-val-test
    n_features: int = 1
    path: str = "../datasets/forecasting/{name}/{name}{delay}.csv"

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
        return self.splits[0]

    def end_val(self) -> int:
        """Return the end index for the validation set."""
        return self.splits[0] + self.splits[1]

    def end_test(self) -> int:
        """Return the end index for the test set."""
        return self.splits[0] + self.splits[1] + self.splits[2]


class ForecastingDataset(Enum):
    """Enum containing available forecasting datasets.

    Available forecasting datasets are 'Lorenz96' [1]_ [2]_, 'Macke-Glass' [3]_, and
    'NARMA', each with their respective delays.

    The Lorenz96 task consists in predicting
        y[t] =

    The Mackey-Glass task consists in predicting
        y[t] =

    The NARMA task consists in predicting
        y[t] =

    Attributes
    ----------
    LORENZ : ForecastingDatasetConfig
        Configuration for the Lorenz dataset.
    MG : ForecastingDatasetConfig
        Configuration for the Mackey-Glass dataset.
    NARMA : ForecastingDatasetConfig
        Configuration for the NARMA dataset.

    References
    .. [1] https://en.wikipedia.org/wiki/Lorenz_96_model
    .. [2] Lorenz, Edward N. "Predictability: A problem partly solved." Proc. Seminar
    on predictability. Vol. 1. No. 1. 1996.
    .. [3] Jaeger, Herbert, and Harald Haas. "Harnessing nonlinearity: Predicting
    chaotic systems and saving energy in wireless communication." science 304.5667
    (2004): 78-80.
    """

    LORENZ = ForecastingDatasetConfig(
        name="lorenz",
        delays=[25, 50],
        splits=[400, 400, 400],
        n_features=5,
    )
    MG = ForecastingDatasetConfig(
        name="mg",
        delays=[1, 84],
        splits=[5000, 2500, 2500],
    )
    NARMA = ForecastingDatasetConfig(
        name="narma",
        delays=[10, 30],
        splits=[5000, 2500, 2500],
    )

    def load_data(
        self, device, delay: int, washout: int = 200
    ) -> tuple[tuple[Tensor, Tensor], ...]:
        """Load data for a specific delay and return train-val-test splits.

        Parameters
        ----------
        name : str
            Name of the dataset.
        delay : int
            Look-ahead delay to use for loading the dataset (i.e., how far in the
            future to predict).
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

        if self == ForecastingDataset.LORENZ:
            # TODO: refactor
            return get_lorenz96(device=device, lag=delay, washout=washout)

        config = self.value
        path = config.get_file_path(delay)

        data = pd.read_csv(path, header=None).transpose()
        x = Tensor(data.iloc[0].values).float().reshape(-1, config.n_features)
        y = Tensor(data.iloc[1].values).float().reshape(-1, config.n_features)

        if self == ForecastingDataset.MG:  # delay is applied on the fly
            print("MG")
            x_train = x[: config.end_train() - delay]
            y_train = y[washout + delay : config.end_train()]
            x_val = x[config.end_train() : config.end_val() - delay]
            y_val = y[config.end_train() + washout + delay : config.end_val()]
            x_test = x[config.end_val() : config.end_test() - delay]
            y_test = y[config.end_val() + washout + delay : config.end_test()]
        elif self == ForecastingDataset.NARMA:  # delay is already in the data
            print("NARMA")
            x_train = x[: config.end_train()]
            y_train = y[washout : config.end_train()]
            x_val = x[config.end_train() : config.end_val()]
            y_val = y[config.end_train() + washout : config.end_val()]
            x_test = x[config.end_val() : config.end_test()]
            y_test = y[config.end_val() + washout : config.end_test()]

        x_train = x_train.to(device)
        y_train = y_train.to(device)
        x_val = x_val.to(device)
        y_val = y_val.to(device)
        x_test = x_test.to(device)
        y_test = y_test.to(device)

        return (x_train, y_train), (x_val, y_val), (x_test, y_test)
