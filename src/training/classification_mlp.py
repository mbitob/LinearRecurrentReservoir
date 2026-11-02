from tqdm import tqdm
from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.ops import MLP
from codecarbon import EmissionsTracker
from threadpoolctl import threadpool_limits
from sklearn import preprocessing

import gc


class MyMLP(nn.Module):
    def __init__(
        self, n_layers, d_input, d_output):

        super().__init__()

        # Construct mlp model, that is a multi layer perceptron made by mlp_layers of conv1d layers
        layers = []
        for i in range(n_layers - 1):
            layers.append(
                nn.Conv1d(
                    in_channels=d_input, 
                    out_channels=d_input, 
                    kernel_size=1, 
                    bias=False
                )
            )
            layers.append(nn.BatchNorm1d(d_input))
            layers.append(nn.GLU(dim=-2))
            d_input = d_input // 2

        if n_layers == 1:
            layers.append(nn.BatchNorm1d(d_input))
            layers.append(nn.GLU(dim=-2))
            layers.append(
                nn.Conv1d(
                    in_channels=d_input // 2, 
                    out_channels=d_output, 
                    kernel_size=1
                )
            )
        else:
            layers.append(
                nn.Conv1d(
                    in_channels=d_input, 
                    out_channels=d_output, 
                    kernel_size=1
                )
            )

        self.mlp_layers = nn.ModuleList(layers)

    def forward(self, x):
        """
        args:
            x: torch tensor of shape (B, d_input, 1)
        return:
            x: torch tensor of shape (B, d_output)
        """
        # (B, d_input) -> (B, d_input, 1)
        if len(x.shape) == 2:
            x = x.unsqueeze(-1)

        for layer in self.mlp_layers:  # (B, d_input, L-w) - > (B, d_output, L-w)
            x = layer(x)

        x = x.mean(dim=-1, keepdim=False)  # (B, d_output, L-w) -> (B, d_output)

        return x

def get_mlp(
    in_channels: int,
    hidden_channels: list[int],
    bias: bool = True,
    dropout: float = 0.0,
):
    return MLP(
        in_channels=in_channels,
        hidden_channels=hidden_channels,
        norm_layer=nn.BatchNorm1d,
        bias=bias,
        dropout=dropout,
    )


class SolverClassificationMLP:
    """A solver for classification tasks using MLP on extracted hidden states from a model."""
    
    def __init__(self, device: torch.device) -> None:
        """Initialize the solver.

        Parameters
        ----------
        device : torch.device
            The device to run the model on.
        """
        self.device = device
        
        # state collection attributes
        self.train_dataloader: Optional[DataLoader] = None
        self.val_dataloader: Optional[DataLoader] = None
        self.scaler: Optional[preprocessing.StandardScaler] = None
        
        # training attributes
        self.mlp: Optional[nn.Module] = None
        self.optimizer: Optional[torch.optim.Optimizer] = None
        self.scheduler: Optional[torch.optim.lr_scheduler.ReduceLROnPlateau] = None
        self.show_progress: bool = False
        
        self._reset_training_state()
    
    def _reset_training_state(self) -> None:
        """Reset training tracking data."""
        self.criterion = nn.CrossEntropyLoss()

        self.best_epoch = 0
        self.best_params: Optional[dict] = None
        self.best_val_accuracy = float('-inf')
        self.patience_count = 0

        self.history = {
            'train_accuracy': [],
            'val_accuracy': [],
        }
        
        self.results = {
            'train_accuracy': None,
            'val_accuracy': None,
            'carbon_data': None,
        }

    def collect_states(
        self,
        model: nn.Module,
        train_dataloader: DataLoader,
        val_dataloader: DataLoader,
        batch_size: int,
        batch_size_mlp: int,
        average_states: bool = False,
        last_state_only: bool = True,
        thread_limit: int = None,
        scale: bool = True,
    ) -> None:
        """Collect hidden states from a model and prepare data loaders for MLP training.

        Parameters
        ----------
        model : nn.Module
            The model to extract hidden states from.
        train_dataloader : DataLoader
            Training data dataloader.
        val_dataloader : DataLoader
            Validation data dataloader.
        batch_size : int
            Batch size for the state dataloaders.
        average_states : bool, optional
            If True, average all hidden states; if False, use only the last state, by default True.
        thread_limit : int, optional
            Thread limit for processing, by default 10.
        """
        model.to(self.device)
        model.eval()

        # collect training states
        train_states, train_targets = self._extract_states(
            model, train_dataloader, average_states, last_state_only, thread_limit
        )
        
        # fit scaler on training data
        if scale:
            self.scaler = preprocessing.StandardScaler().fit(train_states)
            train_states = torch.tensor(
                self.scaler.transform(train_states), dtype=torch.float32
            )

        # collect validation states
        val_states, val_targets = self._extract_states(
            model, val_dataloader, average_states, last_state_only, thread_limit
        )
        if scale:
            val_states = torch.tensor(
                self.scaler.transform(val_states), dtype=torch.float32
            )

        # create new dataloaders with states
        train_dataset = TensorDataset(train_states, train_targets)
        val_dataset = TensorDataset(val_states, val_targets)

        self.train_dataloader = DataLoader(
            train_dataset, batch_size=batch_size_mlp, shuffle=False, num_workers=4
        )
        self.val_dataloader = DataLoader(
            val_dataset, batch_size=batch_size_mlp, shuffle=False, num_workers=4
        )

        # cleanup
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _extract_states(
        self, 
        model: nn.Module, 
        dataloader: DataLoader, 
        average_states: bool, 
        last_state_only: bool,
        thread_limit: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract hidden states from a model using the given dataloader.

        Parameters
        ----------
        model : nn.Module
            The model to extract states from.
        dataloader : DataLoader
            The dataloader to process.
        average_states : bool
            Whether to average states or use the last one.
        thread_limit : int
            Thread limit for processing.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            States and targets tensors.
        """
        states, targets = [], []
        
        with threadpool_limits(limits=thread_limit):
            with torch.no_grad():
                for batch in tqdm(dataloader, desc="Extracting states"):
                    x, y = batch[0].to(self.device), batch[1]
                    
                    # reshape if needed
                    if len(x.shape) == 2:
                        x = x.view(x.shape[0], x.shape[1], 1)
                    
                    # aggregate states
                    if average_states:
                        out = torch.mean(model(x), dim=1)
                    else:
                        out = model(x, last_state_only=last_state_only)[:, -1, :]  # get only last state
                    
                    states.append(out.cpu())
                    targets.append(y)
            
        states = torch.cat(states, dim=0)
        targets = torch.cat(targets, dim=0)
        
        return states, targets

    def _setup_optimizer(
        self, 
        optimizer: str, 
        lr: float, 
        momentum: float, 
        betas: tuple[float, float],
        weight_decay: float,
        scheduler_factor: float,
    ) -> None:
        """Setup the optimizer and scheduler for training.

        Parameters
        ----------
        optimizer : str
            Optimizer type ('sgd' or 'adam').
        lr : float
            Learning rate.
        momentum : float
            Momentum for SGD.
        weight_decay : float
            Weight decay.
        scheduler_factor : float
            Factor by which the learning rate will be reduced.

        Raises
        ------
        ValueError
            If an invalid optimizer is provided.
        """
        if optimizer == 'sgd':
            self.optimizer = torch.optim.SGD(
                self.mlp.parameters(),
                lr=lr,
                momentum=momentum,
                weight_decay=weight_decay,
            )
        elif optimizer == 'adam':
            self.optimizer = torch.optim.Adam(
                self.mlp.parameters(),
                lr=lr,
                betas=betas,
                weight_decay=weight_decay,
            )
        else:
            raise ValueError(f"Invalid optimizer: {optimizer}. Options are 'sgd' and 'adam'!")
        
        # setup lr scheduler
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='max',  # maximize validation accuracy
            factor=scheduler_factor,
            verbose=self.show_progress
        )

    def _run_epoch(self, dataloader: DataLoader, training: bool = False) -> float:
        """Run a single epoch of training or validation.
        
        Parameters
        ----------
        dataloader : DataLoader
            Dataloader to run the epoch on.
        training : bool, optional
            If True put the model in training mode, otherwise in evaluation mode, by default False.

        Returns
        -------
        float
            Accuracy of model predictions.
        """
        if self.mlp is None:
            raise RuntimeError("MLP model not set. Call train() first.")
        
        if training:
            self.mlp.train()
        else:
            self.mlp.eval()

        correct = total = 0
        with torch.set_grad_enabled(training):
            for inputs, targets in tqdm(dataloader, disable=not self.show_progress):
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                
                if training and self.optimizer is not None:
                    self.optimizer.zero_grad()
                
                outputs = self.mlp(inputs)
                loss = self.criterion(outputs, targets)

                if training and self.optimizer is not None:
                    loss.backward()
                    self.optimizer.step()

                _, preds = torch.max(outputs, 1)
                correct += torch.sum(preds == targets.data)
                total += targets.size(0)

        accuracy = correct / total
        return float(accuracy)
        
    def train_mlp(
        self, 
        mlp: nn.Module,
        optimizer: str = 'adam',
        lr: float = 5e-3,
        momentum: float = 0.9,
        betas=(0.9, 0.999),
        weight_decay: float = 1e-5,
        epochs: int = 200, 
        patience: int = 20,
        scheduler_factor: float = 0.1,
        show_progress: bool = False
    ) -> dict[str, Optional[float]]:
        """Train the MLP on the collected states.

        Parameters
        ----------
        mlp : nn.Module
            The MLP model to train.
        optimizer : str, optional
            Optimizer to use ('sgd' or 'adam'), by default 'sgd'.
        lr : float, optional
            Learning rate, by default 1e-1.
        momentum : float, optional
            Momentum for SGD, by default 0.9.
        weight_decay : float, optional
            Weight decay, by default 1e-4.
        epochs : int, optional
            Maximum number of epochs to train, by default 50.
        patience : int, optional
            Patience value for early stopping, by default 10.
        scheduler_factor : float, optional
            Factor by which the learning rate will be reduced, by default 0.1.
        show_progress : bool, optional
            Whether to show tqdm progress bar, by default False.

        Returns
        -------
        dict[str, Optional[float]]
            Dictionary containing training and validation accuracies.

        Raises
        ------
        RuntimeError
            If states have not been collected yet.
        """
        if self.train_dataloader is None or self.val_dataloader is None:
            raise RuntimeError("States not collected yet. Call collect_states() first.")
        
        # reset training state
        self._reset_training_state()
        
        # setup model and optimizer
        self.mlp = mlp
        self.mlp.to(self.device)
        self._setup_optimizer(
            optimizer, lr, momentum, betas, weight_decay, scheduler_factor
        )
        self.show_progress = show_progress
        
        # training loop
        epoch = 0
        while epoch < epochs and self.patience_count <= patience:
            train_accuracy = self._run_epoch(self.train_dataloader, training=True)
            val_accuracy = self._run_epoch(self.val_dataloader, training=False)
            
            self.history['train_accuracy'].append(train_accuracy)
            self.history['val_accuracy'].append(val_accuracy)
            
            print(
                f"Epoch {epoch + 1}/{epochs} - "
                f"Train Accuracy: {train_accuracy:.4f}, Val Accuracy: {val_accuracy:.4f}"
            )

            # check for improvement
            if val_accuracy > self.best_val_accuracy:
                self.patience_count = 0
                self.best_epoch = epoch + 1
                self.best_val_accuracy = val_accuracy
                self.best_params = {k: v.cpu().clone() for k, v in self.mlp.state_dict().items()}
            else:
                self.patience_count += 1
                if self.patience_count > patience:
                    if show_progress:
                        print(f"Early stopping at epoch {epoch + 1}.")
                    break

            epoch += 1     

        # restore best model weights
        if self.best_params is not None:
            if show_progress:
                print(f"Restoring best weights from epoch {self.best_epoch}.")
            self.mlp.load_state_dict(self.best_params)
        
        # final evaluation
        train_accuracy = self._run_epoch(self.train_dataloader, training=False)
        val_accuracy = self._run_epoch(self.val_dataloader, training=False)
        
        print(
            f"Final - Train Accuracy: {train_accuracy:.4f}, "
            f"Val Accuracy: {val_accuracy:.4f}"
        )
        
        self.results['train_accuracy'] = train_accuracy
        self.results['val_accuracy'] = val_accuracy
        
        return self.results
    
    def run_complete_pipeline(
        self, 
        model: nn.Module,
        mlp: nn.Module,
        train_dataloader: DataLoader,
        val_dataloader: DataLoader,
        batch_size: int,
        batch_size_mlp: int,
        epochs: int = 100,
        patience: int = 20,
        optimizer: str = 'adam',
        lr: float = 5e-4,
        weight_decay: float = 0,
        average_states: bool = False, 
        log_carbon: bool = True,
        thread_limit: int = None,
        show_progress: bool = False,
    ):
        """Run the complete pipeline: collect states and train MLP.

        Parameters
        ----------
        model : nn.Module
            The model to extract hidden states from.
        mlp : nn.Module
            The MLP model to train.
        train_dataloader : DataLoader
            Training data dataloader.
        val_dataloader : DataLoader
            Validation data dataloader.
        batch_size : int
            Batch size for state dataloaders.
        epochs : int, optional
            Maximum number of epochs to train, by default 50.
        patience : int, optional
            Patience value for early stopping, by default 10.
        optimizer : str, optional
            Optimizer to use, by default 'sgd'.
        lr : float, optional
            Learning rate, by default 1e-1.
        momentum : float, optional
            Momentum for SGD, by default 0.9.
        weight_decay : float, optional
            Weight decay, by default 1e-4.
        average_states : bool, optional
            Whether to average states or use last state, by default True.
        log_carbon : bool, optional
            Whether to track carbon emissions, by default True.
        thread_limit : int, optional
            Thread limit for processing, by default 10.
        show_progress : bool, optional
            Whether to show progress bars, by default True.

        Returns
        -------
        dict[str, Any]
            Dictionary containing training results and carbon data if logged.
        """
        # start carbon tracking
        carbon_tracker = None
        if log_carbon:
            carbon_tracker = EmissionsTracker(log_level='error', save_to_file=False, allow_multiple_runs=True)
            carbon_tracker.start()

        # collect states
        self.collect_states(
            model=model,
            train_dataloader=train_dataloader,
            val_dataloader=val_dataloader,
            batch_size=batch_size,
            batch_size_mlp=batch_size_mlp,
            last_state_only=True,
        )

        # train mlp
        results = self.train_mlp(
            mlp=mlp,
            optimizer=optimizer,
            lr=lr,
            weight_decay=weight_decay,
            epochs=epochs,
            patience=patience,
        )

        # end carbon tracking
        if log_carbon and carbon_tracker is not None:
            carbon_data = carbon_tracker._prepare_emissions_data()
            _ = carbon_tracker.stop()
            if show_progress:
                print(
                    f"Training time: {carbon_data.duration:.4f}s - "
                    f"Emissions: {carbon_data.emissions:.6f}kg - "
                    f"Energy: {carbon_data.energy_consumed:.6f}kWh"
                )
            results['carbon_data'] = carbon_data

        return self.results