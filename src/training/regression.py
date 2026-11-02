"""Training logic for regression tasks."""

#__all__ = ["SolverRegression"]


import numpy as np
import torch
from codecarbon import EmissionsTracker
from sklearn import preprocessing
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from torch import Tensor


def mse(target: np.ndarray, preds: np.ndarray) -> float:
    """Calculate Normalized Root Mean Square Error (mse)."""
    return np.mean(np.square(preds - target))

def mae(target: np.ndarray, preds: np.ndarray) -> float:
    """Calculate Mean Absolute Error (mae)."""
    return np.mean(np.abs(preds - target))

def nrmse(target: np.ndarray, preds: np.ndarray) -> float:
    """Calculate Normalized Root Mean Square Error (NRMSE).

    Parameters
    ----------
    target : np.ndarray
        The ground truth values.
    preds : np.ndarray
        The predicted values.

    Returns
    -------
    float
        The NRMSE value.
    """
    mse = np.mean(np.square(preds - target))
    norm = np.sqrt(np.mean(np.square(target)))
    # rmse / norm
    return np.sqrt(mse) / (norm + 1e-9)



class SolverRegression:
    """Solver for LinearESN in regression tasks, using a sklearn readout layer.

    Parameters
    ----------
    device : torch.device
            Device on which the model should be trained.
    model : LinearESN
        An instance of the LinearESN() model to be trained.
    train_data, val_data, test_data : list[Tensor]
        List containing data (features and targets) for training, validation, and test
        sets, respectively.
    washout : int, optional
        Washout period, i.e., number of initial time steps to discard. Used to warmup
        the reservoir.
    reg : float, optional
        Regularization strength for the readout layer.

    Attributes
    ----------
    results : dict
        Dictionary containing the results of the training, including mse for train,
        validation, and test sets, as well as carbon emissions data if tracking is
        enabled.
    """

    def __init__(
        self,
        device: torch.device,
        model,
        train_data: list[Tensor],
        val_data: list[Tensor],
        test_data: list[Tensor],
        washout: int = 500,
        reg: float = 0,
    ) -> None:
        """
        Parameters
        ----------
        device : torch.device
                Device on which the model should be trained.
        model : LinearESN
            An instance of the LinearESN() model to be trained.
        train_data, val_data, test_data : list[Tensor]
            List containing data (features and targets) for training, validation, and
            test sets, respectively.
        washout : int, optional
            Washout period, i.e., number of initial time steps to discard. Used to
            warmup the reservoir.
        reg : float, optional
            Regularization strength for the readout layer.
        """
        self.device = device
        self.model = model
        self.washout = washout

        # setup data
        x_train, y_train = train_data
        x_val, y_val = val_data
        x_test, y_test = test_data

        x_train = x_train.reshape(1, x_train.shape[0], x_train.shape[1]).to(device)
        y_train = y_train.reshape(y_train.shape[0], y_train.shape[1]).cpu().numpy()
        x_val = x_val.reshape(1, x_val.shape[0], x_val.shape[1]).to(device)
        y_val = y_val.reshape(y_val.shape[0], y_val.shape[1]).cpu().numpy()
        x_test = x_test.reshape(1, x_test.shape[0], x_test.shape[1]).to(device)
        y_test = y_test.reshape(y_test.shape[0], y_test.shape[1]).cpu().numpy()


        self.x_train, self.y_train = x_train, y_train
        self.x_val, self.y_val = x_val, y_val
        self.x_test, self.y_test = x_test, y_test

        self.readout = Ridge(alpha=reg, solver="svd")

        self._reset()

    def _reset(self) -> None:
        """Reset solver inner state."""
        self.results = {
            "train_nrmse": None,
            "val_nrmse": None,
            "test_nrmse": None,
            "carbon_data": None,
        }

    @torch.no_grad()
    def evaluate(
        self,
        split,
        target,
        scaler,
        readout = None,
        use_washout: bool = False,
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
            NRMSE error.
        """
        self.model.eval()

        out = self.model(split).cpu().numpy()  # use all states
        # should not be used at inference time right? reservoir is alredy warmed up by 
        # the training data
        if use_washout:
            out = out[:, self.washout :]

        out = out.reshape(-1, self.model.n_units)
        out = scaler.transform(out)
        if readout is None:
            preds = self.readout.predict(out)
        else:
            preds = readout.predict(out)

        return nrmse(target, preds)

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
            Dictionary containing the results of the training, including mse for
            train, validation, and test sets, as well as carbon emissions data if
            tracking is enabled.
        """
        # start carbon.io tracking
        if log_carbon:
            carbon_tracker = EmissionsTracker(log_level="error", save_to_file=False)
            carbon_tracker.start()

        self.model.to(self.device)

        with threadpool_limits(limits=thread_limit):
            # foward pass to collect hidden states
            out = self.model(self.x_train).cpu().numpy()
            out = out[:, self.washout :]
            out = out.reshape(-1, self.model.n_units)

            # train the readout
            scaler = preprocessing.StandardScaler().fit(out)
            out = scaler.transform(out)
            self.readout.fit(out, self.y_train)

            # evaluate
            train_nrmse = self.evaluate(
                self.x_train, self.y_train, scaler, use_washout=True
            )
            val_nrmse = self.evaluate(
                self.x_val, self.y_val, scaler
            )
            test_nrmse = self.evaluate(
                self.x_test, self.y_test, scaler
            )

        # end carbon.io tracking
        if log_carbon:
            carbon_data = carbon_tracker._prepare_emissions_data()
            _ = carbon_tracker.stop()

        print(
            f"Train NRMSE: {train_nrmse:.4f}, "
            f"Val NRMSE: {val_nrmse:.4f}, "
            f"Test NRMSE: {test_nrmse:.4f}."
        )

        self.results["train_nrmse"] = train_nrmse
        self.results["val_nrmse"] = val_nrmse
        self.results["test_nrmse"] = test_nrmse
        if log_carbon:
            self.results["carbon_data"] = carbon_data

        return self.results

    @torch.no_grad()
    def train_reg(
        self, 
        lambdas: list[float],
        thread_limit: int | None = 2
    ) -> dict[str, float]:
        """Train the readout layer with different regularization coefficients."""
        # start carbon.io tracking
        self.model.to(self.device)

        reg_results = {
            reg: {
                "train_nrmse": 0.0, 
                "val_nrmse": 0.0,
                "test_nrmse": 0.0,
            } for reg in lambdas
        }

        with threadpool_limits(limits=thread_limit):
            # foward pass to collect hidden states
            out = self.model(self.x_train).cpu().numpy()
            out = out[:, self.washout :]
            out = out.reshape(-1, self.model.n_units)

            # train the readout
            scaler = preprocessing.StandardScaler().fit(out)
            out = scaler.transform(out)

            for reg in lambdas:
                readout = Ridge(alpha=reg, solver="svd")
                readout.fit(out, self.y_train)

                # evaluate
                train_nrmse = self.evaluate(
                    self.x_train, self.y_train, scaler, readout, use_washout=True
                )
                val_nrmse = self.evaluate(
                    self.x_val, self.y_val, scaler, readout
                )
                test_nrmse = self.evaluate(
                    self.x_test, self.y_test, scaler, readout
                )

                reg_results[reg] = {
                    "train_nrmse": train_nrmse,
                    "val_nrmse": val_nrmse,
                    "test_nrmse": test_nrmse,
                }

                print(
                    f"[Reg={reg}], Train NRMSE: {train_nrmse:.4f}, "
                    f"Val NRMSE: {val_nrmse:.4f}, "
                    f"Test NRMSE: {test_nrmse:.4f}."
                )


        self.results = reg_results

        return self.results

