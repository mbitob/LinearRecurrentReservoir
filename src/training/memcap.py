"""Training logic for the MemCap task (regression)."""

#__all__ = ["SolverMemCap"]


import numpy as np
import torch
from codecarbon import EmissionsTracker
from sklearn import preprocessing
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from torch import Tensor

from src.data.utils import get_memcap


def mc_score(preds: np.ndarray, targets: np.ndarray) -> float:
    """Calculate the memory capacity score.

    This function computes the memory capacity score as the squared Pearson correlation
    coefficient between the predictions and the targets.
    """
    return np.corrcoef(preds.flatten(), targets.flatten())[0, 1] ** 2


class SolverMemCap:
    """Solver for LinearESN for MemCap task, using a sklearn readout layer.

    Parameters
    ----------
    device : torch.device
            Device on which the model should be trained.
    model : LinearESN
        An instance of the LinearESN() model to be trained.
    max_delay : int
        Maximum delay for the memory capacity task.
    washout : int, optional
        Washout period, i.e., number of initial time steps to discard. Used to
        warmup the reservoir.
    sinmem : bool, optional
        If True, generates a sine wave instead of random noise.
    alpha: float, optional
        The frequency of the sine wave if `sinmem` is True.
    reg : float, optional
        Regularization strength for the readout layer.

    Attributes
    ----------
    results : dict
        Dictionary containing the results of the training, including MC score for train,
        validation, and test sets, as well as carbon emissions data if tracking is
        enabled.
    """

    def __init__(
        self,
        device: torch.device,
        model,
        max_delay: int | None = None,
        washout: int = 100,
        sinmem: bool = False,
        alpha: float = 0.8,
        reg: float = 0,
    ) -> None:
        self.device = device
        self.model = model
        self.washout = washout
        self.sinmem = sinmem
        self.alpha = alpha

        if max_delay is None:
            max_delay = model.n_units * 2
        self.max_delay = max_delay

        self.readout = Ridge(alpha=reg, solver="svd")

        self._reset()

    def _reset(self) -> None:
        """Reset solver inner state."""
        self.results = {
            "train_mc": None,
            "val_mc": None,
            "test_mc": None,
            "carbon_data": None,
        }

    def _prepare_data(self, data: Tensor) -> Tensor:
        """Create and setup MC data.

        Parameters
        ----------
        data : Tensor
            Tensor containing a specific split of the MC dataset.

        Returns
        -------
        tuple[Tensor, Tensor]
            A tuple containing the prepared data and its corresponding target values.
        """
        x, y = data
        x = x.reshape(1, x.shape[0], 1)
        return (x, y)

    @torch.no_grad()
    def evaluate(
        self,
        split,
        target,
        scaler,
    ) -> float:
        """Evaluate model's performance on the given dataset's split.

        Parameters
        ----------
        split : Tensor
            Tensor containing the data on which the model should be evaluated.
        target : Tensor
            Tensor containing the target values for the evaluation.
        scaler : sklearn.preprocessing.StandardScaler
            Scaler used to normalize the hidden states before passing them to the
            readout.

        Returns
        -------
        float
            The MC score.
        """
        self.model.eval()

        out = self.model(split).cpu().numpy()  # use all states
        out = out[:, self.washout :]
        out = out.reshape(-1, self.model.n_units)
        out = scaler.transform(out)
        preds = self.readout.predict(out)

        return mc_score(preds, target)

    @torch.no_grad()
    def train(
        self, log_carbon: bool = False, thread_limit: int | None = 2
    ) -> dict[str, float]:
        """Train the readout layer on the outputs of the LinearESN model.

        Parameters
        ----------
        thread_limit : Optional[int], optional
            The number of threads to use for parallel processing during the forward
            pass.

        Returns
        -------
        dict[str, float]
            Dictionary containing the results of the training, including MC score for
            train, validation, and test sets, as well as carbon emissions data if
            tracking is enabled.
        """
        # start carbon.io tracking
        if log_carbon:
            carbon_tracker = EmissionsTracker(log_level="error", save_to_file=False)
            carbon_tracker.start()

        self.model.to(self.device)

        train_MC = torch.zeros(self.max_delay)
        val_MC = torch.zeros(self.max_delay)
        test_MC = torch.zeros(self.max_delay)

        with threadpool_limits(limits=thread_limit):
            for delay in range(self.max_delay):
                MC_data = get_memcap(
                    device=self.device,
                    delay=delay + 1,
                    washout=self.washout,
                    sinmem=self.sinmem,
                    alpha=self.alpha,
                )
                x_train, y_train = self._prepare_data(MC_data[0])
                x_val, y_val = self._prepare_data(MC_data[1])
                x_test, y_test = self._prepare_data(MC_data[2])

                y_train = y_train.cpu().numpy()
                y_val = y_val.cpu().numpy()
                y_test = y_test.cpu().numpy()

                # foward pass to collect hidden states
                out = self.model(x_train).cpu().numpy()
                out = out[:, self.washout :]
                out = out.reshape(-1, self.model.n_units)

                # train the readout
                scaler = preprocessing.StandardScaler().fit(out)
                out = scaler.transform(out)
                self.readout.fit(out, y_train)

                # evaluate
                train_MC[delay] = self.evaluate(x_train, y_train, scaler)
                val_MC[delay] = self.evaluate(x_val, y_val, scaler)
                test_MC[delay] = self.evaluate(x_test, y_test, scaler)

                print(
                    f"Delay {delay + 1} - "
                    f"Train MC: {train_MC[delay]:.6f}, "
                    f"Val MC: {val_MC[delay]:.6f}, "
                    f"Test MC: {test_MC[delay]:.6f}."
                )

        # end carbon.io tracking
        if log_carbon:
            carbon_data = carbon_tracker._prepare_emissions_data()
            _ = carbon_tracker.stop()

        self.results["train_mc"] = sum(train_MC)
        self.results["val_mc"] = sum(val_MC)
        self.results["test_mc"] = sum(test_MC)
        if log_carbon:
            self.results["carbon_data"] = carbon_data

        return self.results
