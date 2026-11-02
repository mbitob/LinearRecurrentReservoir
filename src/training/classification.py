"""Training logic for classification tasks."""

#__all__ = ["SolverClassification"]

from time import time

import numpy as np
import torch
from codecarbon import EmissionsTracker
from sklearn import preprocessing
from sklearn.linear_model import RidgeClassifier
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader
from tqdm import tqdm


class SolverClassification:
    """Solver for LinearESN in classificaiton tasks, using a sklearn readout layer.

    Parameters
    ----------
    device : torch.device
        Device on which the model should be trained.
    model : LinearESN
        An instance of the LinearESN() model to be trained.
    train_dataloader, val_dataloader : DataLoader
        Dataloader for training and validation/test data, respectively.
    average_states : bool, optional
        Whether to feed the readout the mean of the states (across the time dimension)
        or not (i.e., only the last state).
    reg : float, optional
        Regularization strength for the readout layer.

    Attributes
    ----------
    train_accuracy, val_accuracy : int
        Accuracy achieved on the training and validation/test sets, respectively.
    """

    def __init__(
        self,
        device: torch.device,
        model,
        train_dataloader: DataLoader,
        val_dataloader: DataLoader,
        average_states: bool = True,
        ridge_solver: str = "svd",
        reg: float = 0,
        max_iter = None,
    ) -> None:

        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.model = model
        self.device = device
        self.ridge_solver = ridge_solver
        self.scaler = None
        self.average_states = average_states
        
        if ridge_solver == "sparse_cg":
            self.readout = RidgeClassifier(
                alpha=reg, solver=ridge_solver, max_iter=max_iter
        )
        else:
            self.readout = RidgeClassifier(alpha=reg, solver=ridge_solver)

        self._reset()

    def _reset(self) -> None:
        """Reset solver inner state."""
        self.results = {
            "train_accuracy": None,
            "val_accuracy": None,
            "carbon_data": None,
        }

    @torch.no_grad()
    def evaluate(
        self,
        dataloader: DataLoader,
        readout=None,
    ) -> float:
        """Evaluate model's performance on the given dataloader.

        Parameters
        ----------
        dataloader : DataLoader
            Dataloader containing the data on which the model should be evaluated.

        Returns
        -------
        float
            The accuracy achieved on the given dataloader.
        """
        self.model.eval()
        if readout==None:
            readout = self.readout
        # foward pass to collect hidden states
        states, targets = [], []
        for batch in tqdm(dataloader):
            x, y = batch[0].to(self.device), batch[1]
            if len(x.shape) == 2:
                x = x.view(x.shape[0], x.shape[1], 1)

            if self.average_states:
                #x = x.squeeze()
                #out = self.model(x)
                #out = out.reshape(out.shape[0], -1)
                out = torch.mean(self.model(x), dim=1)  # mean of all states
            else:
                out = self.model(x)[:, -1, :]  # get only last state
            states.append(out.cpu())
            targets.append(y)
        states = torch.cat(states, dim=0).numpy()
        targets = torch.cat(targets, dim=0).numpy()

        if self.scaler:
            states = self.scaler.transform(states)

        return readout.score(states, targets)

    @torch.no_grad()
    def train(
        self, scaler=True, log_carbon: bool = False, thread_limit: int | None = 10,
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
            Dictionary containing the results of the training, including NRMSE for
            train, validation, and test sets, as well as carbon emissions data if
            tracking is enabled.
        """
        # start carbon.io tracking
        if log_carbon:
            carbon_tracker = EmissionsTracker(log_level="error", save_to_file=False)
            carbon_tracker.start()

        self.model.to(self.device)

        #with threadpool_limits(limits=thread_limit):
        # foward pass to collect hidden states
        states, targets = [], []
        for batch in tqdm(self.train_dataloader):
            x, y = batch[0].to(self.device), batch[1]
            if len(x.shape) == 2:
                x = x.view(x.shape[0], x.shape[1], 1)

            if self.average_states:
                #x = x.squeeze()
                #out = self.model(x)
                #out = out.reshape(out.shape[0], -1)
                out = torch.mean(self.model(x), dim=1)  # mean of all states
            else:
                out = self.model(x)[:, -1, :]  # get only last state
            states.append(out.cpu())
            targets.append(y)
        states = torch.cat(states, dim=0).numpy()
        targets = torch.cat(targets, dim=0).numpy()

        # train the readout
        if scaler:
            start = time()
            scaler = preprocessing.StandardScaler().fit(states)
            self.scaler = scaler
            end = time()
            print(f"Fitting scaler took {end - start:.4f} seconds.")
            start = time()
            states = scaler.transform(states)
            end = time()
            print(f"Transforming states took {end - start:.4f} seconds.")

        start = time()
        self.readout.fit(states, targets)
        end = time()
        print(f"Fitting readout took {end - start:.4f} seconds.")

        train_accuracy = self.readout.score(states, targets)
        val_accuracy = self.evaluate(self.val_dataloader)
        # end carbon.io tracking
        if log_carbon:
            carbon_data = carbon_tracker._prepare_emissions_data()
            _ = carbon_tracker.stop()

        print(
            f"Train Accuracy: {train_accuracy:.4f} - "
            f"Val Accuracy: {val_accuracy:.4f}."
        )

        self.results["train_accuracy"] = train_accuracy
        self.results["val_accuracy"] = val_accuracy
        if log_carbon:
            self.results["carbon_data"] = carbon_data

        return self.results

    def train_reg(
        self,
        lambdas: list[float],
        scaler=True,
        thread_limit: int | None = 10,
        last_state_only: bool = False,
    ) -> dict[float, dict[str, float]]:
        """Train the readout for different regularization coefficients.

        We take the output of our randomized model and then test different readout
        instances. Useful to efficiently identify the best regularization strength
        without repeating the randomized model forward pass.

        Parameters
        ----------
        lambdas : list[float]
            List of regularization coefficients to test.
        thread_limit : Optional[int], optional
            The number of threads to use for parallel processing during the forward
            pass.

        Returns
        -------
        dict[float, dict[str, float]]
            A dictionary where keys are regularization coefficients and values are
            dictionaries containing training and validation accuracies for each
            regularization coefficient.
        """
        self.model.to(self.device)

        reg_results = {
            reg: {"train_accuracy": 0.0, "val_accuracy": 0.0} for reg in lambdas
        }

        #with threadpool_limits(limits=thread_limit):
        # foward pass to collect hidden states
        states, targets = [], []
        for batch in tqdm(self.train_dataloader):
            x, y = batch[0].to(self.device), batch[1]
            if len(x.shape) == 2:
                x = x.view(x.shape[0], x.shape[1], 1)

            if self.average_states:
                out = torch.mean(self.model(x), dim=1)  # mean of all states
            else:
                out = self.model(x)[:, -1, :]  # get only last state
            states.append(out.detach().cpu())
            targets.append(y)

        states = torch.cat(states, dim=0).detach().cpu().numpy()
        targets = torch.cat(targets, dim=0).detach().cpu().numpy()
        # train and evaluate for each regularization coefficient

        best_accuracy = 0.0
        for reg in lambdas:
            readout = RidgeClassifier(alpha=reg, solver=self.ridge_solver)
            readout.fit(states, targets)

            train_acc = readout.score(states, targets)
            val_acc = self.evaluate(
                self.val_dataloader,
                readout=readout
            )

            reg_results[reg] = {
                "train_accuracy": train_acc,
                "val_accuracy": val_acc,
            }

            print(
                f"[Reg={reg}], Train Accuracy: {train_acc:.4f}, "
                f"Val Accuracy: {val_acc:.4f}."
            )

            if val_acc > best_accuracy:
                best_accuracy = val_acc
                self.readout = readout
                reg_results = {
                "train_accuracy": train_acc,
                "val_accuracy": val_acc,
                "carbon_data": None
                }   

                
        self.results = reg_results
        return reg_results
