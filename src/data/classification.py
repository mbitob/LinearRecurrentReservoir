"""Utilities for data loading of classification tasks."""

__all__ = ["get_classification_dataset"]

import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset, TensorDataset
import numpy as np
import json
from sklearn.model_selection import train_test_split
from aeon.datasets import load_classification
from sklearn.preprocessing import LabelEncoder


def get_ucr_classification_dataset(
    dataset_name: str,
    data_dir: str = "../datasets/classification/",
    batch_size: int = 128,
    val_split: float = 0.3,
    random_state: int = 42,
    normalize: bool = False
) -> tuple[DataLoader, DataLoader, DataLoader, DataLoader, int]:
    """Load a time series classification dataset from www.timeseriesclassification.com.

    Args:
        data_dir: Directory where files should be downloaded/extracted
        dataset_name: Name of the dataset
        val_split: Percentage of training data to use for validation
        random_state: Random state for train-val splits reproducibility

    Returns:
        A tuple of dataloaders for (entire) training, train-val splits, test data,
        and the number of classes.

    Raises:
        ValueError: If train or test data is not found in the specified directory.
    """
    train_dataset, train_target = load_classification(
        dataset_name, split="train", extract_path=data_dir
    )
    train_dataset = np.asarray(train_dataset)
    train_target = np.asarray(train_target)


    test_dataset, test_target = load_classification(
        dataset_name, split="test", extract_path=data_dir
    )
    test_dataset = np.asarray(test_dataset)
    test_target = np.asarray(test_target)

    # (N, X, T) -> (N, T, X)
    train_dataset = np.transpose(train_dataset, (0, 2, 1))
    test_dataset = np.transpose(test_dataset, (0, 2, 1))

    if normalize:
        # Normalize each sample independently to zero mean and unit variance
        std_train = train_dataset.std() + 1e-8  # avoid division by zero
        mean_train = train_dataset.mean()
        train_dataset = (train_dataset - mean_train) / std_train
        
        test_dataset = (test_dataset - mean_train) / std_train  # use train stats for normalization
        

    print(f"[{dataset_name}] Training data shape (N, T, X): {train_dataset.shape}")
    print(f"[{dataset_name}] Test data shape (N, T, X): {test_dataset.shape}")

    # Train-Val stratified split
    full_train_dataset = train_dataset
    full_train_target = train_target
    train_dataset, val_dataset, train_target, val_target = train_test_split(
        full_train_dataset,
        full_train_target,
        test_size=val_split,
        stratify=full_train_target,
        random_state=random_state,
    )

    # Convert string labels to numerical indexes
    label_encoder = LabelEncoder()
    full_train_target = label_encoder.fit_transform(full_train_target)
    train_target = label_encoder.transform(train_target)
    val_target = label_encoder.transform(val_target)
    test_target = label_encoder.transform(test_target)
    n_classes = len(label_encoder.classes_)

    # Convert to tensors
    full_train_dataset = torch.FloatTensor(full_train_dataset)
    full_train_target = torch.LongTensor(full_train_target)
    train_dataset = torch.FloatTensor(train_dataset)
    train_target = torch.LongTensor(train_target)

    if not isinstance(val_dataset, torch.Tensor):
        val_dataset = torch.FloatTensor(val_dataset)
        test_dataset = torch.FloatTensor(test_dataset)
    if not isinstance(val_target, torch.Tensor):
        val_target = torch.LongTensor(val_target)
        test_target = torch.LongTensor(test_target)

    # Dataloaders
    full_train_dataset = TensorDataset(full_train_dataset, full_train_target)
    train_dataset = TensorDataset(train_dataset, train_target)
    val_dataset = TensorDataset(val_dataset, val_target)
    test_dataset = TensorDataset(test_dataset, test_target)
    full_train_dataloader = DataLoader(
        full_train_dataset,
        batch_size=batch_size,
        shuffle=True,
    )
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
    )
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
    )
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
    )

    return (full_train_dataloader, train_dataloader, val_dataloader, test_dataloader, n_classes)


def get_classification_dataset(
    name: str,
    val_split: float = 0.1,
    batch_size: int = 128,
    random_state: int = 42,
    permutation = None,
) -> tuple[DataLoader, DataLoader, DataLoader, DataLoader]:
    """Load a torchvision classification dataset in sequential format using lambda transforms.
    
    For 'psmnist', loads permutation from ../datasets/classification/mnist/permutation.json
    """
    
    torch.manual_seed(random_state)
    
    if name in ["smnist", "psmnist"]:
        print("Loading MNIST in sequential format")
        path = "../datasets/classification/mnist"
        
        if name == "psmnist":
            if permutation is not None:
                print("Permuting sMNIST pixels for psMNIST...")
                # Load predefined permutation
                perm_indices = torch.tensor(permutation, dtype=torch.long)
                sequential_transform = lambda x: x.view(1, 784).transpose(0, 1)[perm_indices]
            else:
                raise ValueError("Permutation must be provided for psMNIST.")
        else:
            # Regular sequential: (1, 28, 28) -> (784, 1)
            sequential_transform = lambda x: x.view(1, 784).transpose(0, 1)
        
        transform = transforms.Compose([
            transforms.ToTensor(),
            # doesn't need normalization? Not used in S4 repo... and seems to slighlty
            # degrade performance on MNIST
            #transforms.Normalize(mean=(0.1307,), std=(0.3081,)),
            sequential_transform
        ])
        
        full_train_x = torchvision.datasets.MNIST(
            path, train=True, transform=transform, download=True
        )
        test_x = torchvision.datasets.MNIST(
            path, train=False, transform=transform, download=True
        )
        
    elif name in ["scifar10"]:
        print("Loading CIFAR10 in sequential format")
        path = "../datasets/classification/cifar10"
        
        # CIFAR10: (3, 32, 32) -> (1024, 3)
        sequential_transform = lambda x: x.view(3, 1024).transpose(0, 1)
        
        transform = transforms.Compose([
            transforms.ToTensor(),
            # need normalization? Used in S4 code, keeping it
            transforms.Normalize(
                mean=(0.4914, 0.4822, 0.4465), 
                std=(0.2470, 0.2435, 0.2616)
            ),
            sequential_transform
        ])
        
        full_train_x = torchvision.datasets.CIFAR10(
            path, train=True, transform=transform, download=True
        )
        test_x = torchvision.datasets.CIFAR10(
            path, train=False, transform=transform, download=True
        )
        
    else:
        raise ValueError(f"Invalid dataset {name}. Options are 'smnist', 'psmnist', 'scifar10'.")

    # Get targets for stratified split
    if hasattr(full_train_x, "targets"):
        targets = full_train_x.targets
    elif hasattr(full_train_x, "labels"):
        targets = full_train_x.labels
    else:
        raise ValueError("Dataset does not have 'targets' or 'labels' attribute.")

    # Stratified train-val split
    indices = np.arange(len(full_train_x))
    train_indices, val_indices = train_test_split(
        indices,
        test_size=val_split,
        stratify=targets,
        random_state=random_state,
    )
    train_x = Subset(full_train_x, train_indices)
    val_x = Subset(full_train_x, val_indices)

    # Create dataloaders
    full_train_dataloader = DataLoader(full_train_x, batch_size=batch_size, shuffle=True)
    train_dataloader = DataLoader(train_x, batch_size=batch_size, shuffle=True)
    val_dataloader = DataLoader(val_x, batch_size=batch_size, shuffle=False)
    test_dataloader = DataLoader(test_x, batch_size=batch_size, shuffle=False)

    return (full_train_dataloader, train_dataloader, val_dataloader, test_dataloader)
