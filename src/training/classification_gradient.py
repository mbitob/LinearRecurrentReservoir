"""
Train a sequence model using gradient descent on a classification task.
"""

from typing import Optional
from codecarbon import EmissionsTracker
import torch
from torch import nn
from torch.optim import AdamW
from tqdm import tqdm  

class SolverClassificationGradient:
    """Solver for training a sequence model using gradient descent on a classification task.

    Parameters
    ----------
    device : torch.device
        Device on which the model should be trained.
    model : nn.Module
        An instance of the model to be trained.
    train_dataloader, val_dataloader : DataLoader
        Dataloader for training and validation/test data, respectively.
    optimizer : torch.optim.Optimizer, optional
        Optimizer to use for training the model. If None, AdamW with default parameters is used.
    criterion : torch.nn.Module, optional
        Loss function to use for training the model. If None, CrossEntropyLoss is used.
    """

    def __init__(
        self,
        device: torch.device,
        model: nn.Module,
        train_dataloader: torch.utils.data.DataLoader,
        val_dataloader: torch.utils.data.DataLoader,
        optimizer: Optional[torch.optim.Optimizer] = None,
        criterion: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.model = model.to(device)
        self.device = device

        if optimizer is None:
            self.optimizer = AdamW(self.model.parameters())
        else:
            self.optimizer = optimizer

        if criterion is None:
            self.criterion = nn.CrossEntropyLoss()
        else:
            self.criterion = criterion
        self.results = {}

    def train_epoch(self) -> None:
        """Train the model for one epoch."""
        self.model.train()
        correct = 0
        total = 0
        inner_loop = tqdm(self.train_dataloader, desc="Training Epoch", leave=False)
        for inputs, labels in inner_loop:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            #print(f"Outputs shape: {outputs.shape}, Labels shape: {labels.shape}")
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()

            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        self.results["train_accuracy"] = correct / total

    @torch.no_grad()
    def evaluate(self, dataloader=None) -> float:
        """Evaluate model's performance on the validation/test set.

        Returns
        -------
        float
            The accuracy achieved on the validation/test set.
        """
        self.model.eval()
        correct = 0
        total = 0
        if dataloader is None:
            dataloader = self.val_dataloader
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            outputs = self.model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        self.results["val_accuracy"] = correct / total
        return self.results["val_accuracy"]
    

    def train(self, num_epochs: int, log_carbon=True, checkpoint_path=None, patience=None) -> dict:
        """Train the model for a given number of epochs.

        Parameters
        ----------
        num_epochs : int
            The number of epochs for which the model should be trained.
        """
        if log_carbon:
            tracker = EmissionsTracker(project_name="classification_gradient", log_level="error")
            tracker.start()

        patience_counter = 0
        best_val_accuracy = 0.0
        outer_loop = tqdm(range(num_epochs), desc="Training Progress")
        for epoch in outer_loop:
            # also show self.results["val_accuracy"] and update it after each epoch and self.results["train_accuracy"] 

            self.train_epoch()
            self.evaluate()
            
            outer_loop.set_postfix({"val_accuracy": self.results.get("val_accuracy", 0.0)})
            outer_loop.set_postfix({"train_accuracy": self.results.get("train_accuracy", 0.0)})
            outer_loop.refresh()  # Force update of the tqdm display
            if patience is not None:
                if self.results["val_accuracy"] > best_val_accuracy:
                    best_val_accuracy = self.results["val_accuracy"]
                    patience_counter = 0
                    if checkpoint_path is not None:
                        torch.save(self.model.state_dict(), checkpoint_path)
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        print(f"Early stopping at epoch {epoch+1}")
                        break
        if log_carbon:
            carbon_data = tracker._prepare_emissions_data()
            tracker.stop()
            self.results["carbon_data"] = carbon_data
        return self.results