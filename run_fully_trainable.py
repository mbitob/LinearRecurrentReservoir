import torch
import random
import numpy as np
import pandas as pd
import copy
import json
import os
import yaml

# Training
from src.data.classification import get_classification_dataset
from src.data.classification import get_ucr_classification_dataset
from src.training.classification_gradient import SolverClassificationGradient

# Pruning 
from pruning_utils import balance_s_edge_discrete_gpu, diagonalize_s_edge_torch, truncate_s_edge
from pruning_utils import get_layer_params

# Reservoir
from src.model.fully_trainable import FullyTrainable


# Set all Seeds
seed = 1234
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
# Ensure deterministic behavior
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

############## Set some hyperparameters ############
number_of_runs = 2
Mean_time_pooling = True
BATCH_SIZE = 64 # for training the model
NUM_EPOCHS = 2 # change as needed
device = torch.device('cuda:0')
state_size_list = [64]
#out_size = 512
init = 'S5' # 'S5', 'LRU', 'SEdge'
activation = 'LeakyReLU'
reg= 0# 0.01
####################################################
dataset_list = ["smnist"]#,  "smnist", "FaultDetectionA", "FordA", "FordB", "StarLightCurves"] 

out_classes = {
    "smnist": 10,
    "psmnist": 10,
    "scifar10": 10,
}


for DATASET in dataset_list:
    # LOAD DATASET
    if DATASET in ["smnist", "psmnist", "scifar10"]:
        permutation = None
        if DATASET == "psmnist":
            with open(f"datasets/classification/mnist/permutation.json") as inf:
                permutation = json.load(inf)
        full_train_dataloader, train_dataloader, val_dataloader, test_dataloader = get_classification_dataset(
                name=DATASET,
                batch_size=BATCH_SIZE,
                permutation=permutation,
            )
        in_size = next(iter(train_dataloader))[0].shape[-1]

    else:
        normalize = False
        full_train_dataloader, train_dataloader, val_dataloader, test_dataloader, n_classes = get_ucr_classification_dataset(
            data_dir="./datasets",
            dataset_name = DATASET,
            batch_size=BATCH_SIZE,
            normalize=normalize
        )
        in_size = next(iter(train_dataloader))[0].shape[-1]
        out_classes[DATASET] = n_classes

    for idx , state_size in enumerate(state_size_list):
        for out_size in state_size_list[idx::]:
            results_folder = f'./results/results_fullytrained_init{init}_H{state_size}_O{out_size}_init{init}_{"mean_pooling" if Mean_time_pooling else "last_state"}_activation{activation}'
            # create results folder if it does not exist
            if not os.path.exists(results_folder):
                os.makedirs(results_folder)

            for run_id in range(number_of_runs):

                single_layer = FullyTrainable(in_channels = in_size, 
                                              state_channels = state_size,
                                              out_channels=out_size,
                                              initialization_method=init,
                                              act=activation,
                                              out_classes=out_classes[DATASET],
                                             )
                optimizer = torch.optim.Adam(single_layer.parameters(), lr=1e-3, weight_decay=reg)
                # single_layer ready for pruning and fitting
                solver = SolverClassificationGradient(device, single_layer, train_dataloader, val_dataloader, optimizer)
                train_results = solver.train(num_epochs=NUM_EPOCHS)
                test_acc = solver.evaluate(test_dataloader)
                num_params = single_layer.sequence_layer.get_number_of_parameters()
                num_MACs= single_layer.sequence_layer.get_number_of_MACs()

                # store the results for all runs in a pandas dataframe and save it to csv
                if run_id == 0:
                    df_dataset_results = pd.DataFrame({'dataset': DATASET, 'run_id': run_id, 'test_acc': test_acc, 'train_acc': train_results['train_accuracy'], 'val_acc': train_results['val_accuracy'], 'carbon_data': train_results['carbon_data'], 'num_params': num_params, 'num_MACs': num_MACs}, index=[0])
                else:
                    df_run_results = pd.DataFrame({'dataset': DATASET, 'run_id': run_id, 'test_acc': test_acc, 'train_acc': train_results['train_accuracy'], 'val_acc': train_results['val_accuracy'], 'carbon_data': train_results['carbon_data'], 'num_params': num_params, 'num_MACs': num_MACs}, index=[0])
                    df_dataset_results = pd.concat([df_dataset_results, df_run_results], ignore_index=True)
                
                df_dataset_results.to_csv(os.path.join(results_folder, f'{DATASET}_results.csv'), index=False)

               


