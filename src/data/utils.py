"""Data-related utilities."""
# TODO: create lorenz method is yet to be refactored.

__all__ = ["get_lorenz96", "get_memcap"]

import numpy as np
import torch
from scipy.integrate import odeint


def create_lorenz(
    N: int = 5,
    F: int = 8,
    num_batch: int = 128,
    lag: int = 25,
    washout: int = 200,
    window_size: int = 0,
    serieslen: int = 2,
) -> torch.Tensor:
    """Create a Lorenz dataset.

    Args:
        N: number of variables
        F: forcing term
        num_batch: number of batches
        lag: lag
        washout: washout
        window_size: window size
        serieslen: series length

    Returns:
        A Lorenz time series.
    """

    def lorenz96(x, t: float) -> np.ndarray:
        """
        Lorenz 96 model with constant forcing
        # https://en.wikipedia.org/wiki/Lorenz_96_model
        """
        # Setting up vector
        d = np.zeros(N)
        # Loops over indices (with operations and Python underflow indexing handling
        # edge cases)
        for i in range(N):
            d[i] = (x[(i + 1) % N] - x[i - 2]) * x[i - 1] - x[i] + F
        return d

    def get_fixed_length_windows(
        tensor, length: int, prediction_lag: int = 1
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert len(tensor.shape) <= 2
        if len(tensor.shape) == 1:
            tensor = tensor.unsqueeze(-1)

        windows = tensor[:-prediction_lag].unfold(0, length, 1)
        windows = windows.permute(0, 2, 1)

        targets = tensor[length + prediction_lag - 1 :]
        return windows, targets  # input (B, L, I), target, (B, I)

    dt = 0.01
    t = np.arange(0.0, serieslen + (lag * dt) + (washout * dt), dt)
    dataset = []
    for _ in range(num_batch):
        x0 = np.random.rand(N) + F - 0.5  # [F-0.5, F+0.5]
        x = odeint(lorenz96, x0, t)
        dataset.append(x)
    dataset = np.stack(dataset, axis=0)
    dataset = torch.from_numpy(dataset).float()

    if window_size > 0:
        windows, targets = [], []
        for i in range(dataset.shape[0]):
            w, t = get_fixed_length_windows(dataset[i], window_size, prediction_lag=lag)
        windows.append(w)
        targets.append(t)
        return torch.utils.data.TensorDataset(
            torch.cat(windows, dim=0), torch.cat(targets, dim=0)
        )
    else:
        return dataset


def get_lorenz96(
    device,
    N: int = 5,
    F: int = 8,
    num_batch: int = 128,
    lag: int = 25,
    washout: int = 200,
    window_size: int = 0,
    serieslen: int = 2,
):
    """Get the Lorenz dataset.

    Args:
        N: number of variables
        F: forcing term
        num_batch: number of batches
        lag: lag
        washout: washout
        window_size: window size
        serieslen: series length

    Returns:
        A tuple of train, validation, and test datasets.
    """
    train_dataset = create_lorenz(
        N=N,
        F=F,
        num_batch=num_batch,
        lag=lag,
        washout=washout,
        window_size=window_size,
        serieslen=serieslen,
    )
    val_dataset = create_lorenz(
        N=N,
        F=F,
        num_batch=num_batch,
        lag=lag,
        washout=washout,
        window_size=window_size,
        serieslen=serieslen,
    )
    test_dataset = create_lorenz(
        N=N,
        F=F,
        num_batch=num_batch,
        lag=lag,
        washout=washout,
        window_size=window_size,
        serieslen=serieslen,
    )

    train_target = torch.tensor(
        train_dataset[:, (lag + washout) :].numpy().reshape(-1, N)
    )
    train_dataset = train_dataset[:, : (100 * serieslen + washout)]

    val_target = torch.tensor(val_dataset[:, (lag + washout) :].numpy().reshape(-1, N))
    val_dataset = val_dataset[:, : (100 * serieslen + washout)]

    test_target = torch.tensor(
        test_dataset[:, (lag + washout) :].numpy().reshape(-1, N)
    )
    test_dataset = test_dataset[:, : (100 * serieslen + washout)]

    train_dataset = train_dataset.to(device)
    train_target = train_target.to(device)
    val_dataset = val_dataset.to(device)
    val_target = val_target.to(device)
    test_dataset = test_dataset.to(device)
    test_target = test_target.to(device)

    return (
        (train_dataset, train_target),
        (val_dataset, val_target),
        (test_dataset, test_target),
    )


def get_memcap(
    device,
    delay: int,
    splits: list[int] | None = None,
    washout: int = 100,
    sinmem: bool = False,
    alpha: float = 0.8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Get data for the memory capacity task.

    Parameters
    ----------
    delay : int
        The delay for the memory capacity task.
    splits : list[int], optional, default=None
        A list containing the sizes of the train, validation, and test splits.
    washout : int, optional, default=100
        The washout period to be applied to the data.
    sinmem : bool, optional, default=False
        If True, generates a sine wave instead of random noise.
    alpha: float, optional, default=0.8
        The frequency of the sine wave if `sinmem` is True.

    Returns:
        A tuple containing the train, validation, and test splits.
    """
    if splits is None:
        splits = [5000, 1000, 1000]
    length = sum(splits)

    # prepare data
    data = torch.zeros(length + delay).uniform_(-0.8, 0.8)
    inputs = data[delay:]
    targets = data[:-delay]

    if sinmem:
        targets = torch.sin(torch.pi / alpha * targets)

    # train
    x_train = inputs[: splits[0]]
    y_train = targets[washout : splits[0]]
    # validation
    x_val = inputs[splits[0] : splits[0] + splits[1]]
    y_val = targets[splits[0] + washout : splits[0] + splits[1]]
    # test
    x_test = inputs[splits[0] + splits[1] :]
    y_test = targets[splits[0] + splits[1] + washout :]

    x_train = x_train.to(device)
    y_train = y_train.to(device)
    x_val = x_val.to(device)
    y_val = y_val.to(device)
    x_test = x_test.to(device)
    y_test = y_test.to(device)

    return (x_train, y_train), (x_val, y_val), (x_test, y_test)
