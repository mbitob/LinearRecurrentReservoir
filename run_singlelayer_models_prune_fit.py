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
from src.training.classification import SolverClassification
#from src.training.classification import SolverClassification

# Pruning 
from pruning_utils import balance_s_edge_discrete_gpu, diagonalize_s_edge_torch, truncate_s_edge
from pruning_utils import get_layer_params

# Reservoir
from src.model.sequence_layer import ReservoirLayer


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
number_of_runs = 2 #100 in paper
Mean_time_pooling = True
BATCH_SIZE = 64*4 # for running the inference with associatve scan
device = torch.device('cuda:0')
state_size_list = [512]#, 256, 128, 64, 32, 16]
out_size_list = [512] # set in dataset loop
init = 'SEdge' # 'S5', 'LRU', 'SEdge'
activation = 'LeakyReLU'
reg= 0# 0.01
truncation_mode = 'default_truncation' # 'default_truncation'
#reg_list = [0]
####################################################

#dataset_list = ["smnist", "FordA", "FordB", "StarLightCurves"]  
dataset_list = ["smnist", "FordA"]  


for DATASET in dataset_list:
    if DATASET == "StarLightCurves":
        out_size_list = [128]
        BATCH_SIZE = 64
    else:
        out_size_list = [512]
        BATCH_SIZE = 64
    # LOAD DATASET
    if DATASET in ["smnist", "psmnist", "scifar10"]:
        permutation = None
        if DATASET == "psmnist":
            with open(f"../datasets/classification/mnist/permutation.json") as inf:
                permutation = json.load(inf)
        full_train_dataloader, train_dataloader, val_dataloader, test_dataloader = get_classification_dataset(
                name=DATASET,
                batch_size=BATCH_SIZE,
                permutation=permutation,
            )
        in_size = next(iter(train_dataloader))[0].shape[-1]

    else:
        normalize = False
        full_train_dataloader, train_dataloader, val_dataloader, test_dataloader, _ = get_ucr_classification_dataset(
            dataset_name = DATASET,
            batch_size=BATCH_SIZE,
            normalize=normalize
        )
        in_size = next(iter(train_dataloader))[0].shape[-1]

    for idx , state_size in enumerate(state_size_list):
        for out_size in out_size_list:
            results_folder = f'./results/results_prune_fit_{number_of_runs}_runs_{init}/results_pruning_init{init}_H{state_size}_O{out_size}_init{init}_{"mean_pooling" if Mean_time_pooling else "last_state"}_activation{activation}'
            # create results folder if it does not exist
            if not os.path.exists(results_folder):
                os.makedirs(results_folder)

            for run_id in range(number_of_runs):
                single_layer = ReservoirLayer(in_channels = in_size, 
                                              state_channels = state_size,
                                              out_channels=out_size,
                                              initialization_method=init,
                                              act=activation
                                             )
                single_layer.to(device)
                # single_layer ready for pruning and fitting
                solver = SolverClassification(device, single_layer, train_dataloader, val_dataloader, average_states=Mean_time_pooling, reg=reg)
                train_results = solver.train()
                test_acc = solver.evaluate(test_dataloader)

                # store the results for all runs in a pandas dataframe and save it to csv
                if run_id == 0:
                    df_dataset_results = pd.DataFrame({'dataset': DATASET, 'run_id': run_id, 'test_acc': test_acc, 'train_acc': train_results['train_accuracy'], 'val_acc': train_results['val_accuracy'], 'carbon_data': train_results['carbon_data']}, index=[0])
                else:
                    df_run_results = pd.DataFrame({'dataset': DATASET, 'run_id': run_id, 'test_acc': test_acc, 'train_acc': train_results['train_accuracy'], 'val_acc': train_results['val_accuracy'], 'carbon_data': train_results['carbon_data']}, index=[0])
                    df_dataset_results = pd.concat([df_dataset_results, df_run_results], ignore_index=True)

                df_dataset_results.to_csv(os.path.join(results_folder, f'{DATASET}_results.csv'), index=False)

                ##############################
                # Now we evaluate pruning 
                # This needs to use the Reservoir Layer implemented with SSM_discrete class
                Lambda = single_layer.ssm.Lambda.data
                B = single_layer.ssm.B.data
                C = single_layer.ssm.C.data
                B_bias = single_layer.ssm.B_bias.data
                C_bias = single_layer.ssm.C_bias.data
                #B_bias = torch.zeros(n_states, device=device) # We might need to adapt this when using bias units! For now bias scaling is set to zero
                #C_bias = torch.zeros(n_states, device=device) # We might need to adapt this when using bias units!
                single_layer_pruned = copy.deepcopy(single_layer)
                single_layer_pruned.to(device)
                #1. Balance
                with torch.no_grad():
                    A_bal , B_bal, C_bal, D_bal, B_bias_bal, C_bias_bal, hsv = balance_s_edge_discrete_gpu(Lambda=Lambda, B=B, C=C, D=None, B_bias=B_bias, C_bias=C_bias)
                #Specify 
                
                remaining_state_ratios = [16/16, 8/16, 4/16, 2/16, 1/16, 1/32]
                
                num_params_orig = single_layer_pruned.get_number_of_parameters()
                num_MACs_orig = single_layer_pruned.get_number_of_MACs()

                #num_params_orig = get_layer_params(in_size, state_size, out_size, skip=False, in_out_bias=False)

                for prune_idx, remaining_state_ratio in enumerate(remaining_state_ratios):
                    reduced_order = int(state_size*remaining_state_ratio) 
                    if reduced_order >= 2:
                        with torch.no_grad():
                            #2. Truncate
                            A_r, B_r, C_r, D_r, B_bias_r, C_bias_r = truncate_s_edge(A_bal, B_bal, C_bal, D_bal, B_bias_bal, C_bias_bal, r=reduced_order, mode=truncation_mode)
                            #3. Rediagonalize
                            Lambda_new, B_new, C_new, _, B_bias_new, C_bias_new = diagonalize_s_edge_torch(A_r, B_r, C_r, D_r, B_bias_r, C_bias_r)
                        # overwrite with ned params
                        single_layer_pruned.ssm.Lambda.data = Lambda_new
                        single_layer_pruned.ssm.B.data = B_new
                        single_layer_pruned.ssm.C.data = C_new
                        single_layer_pruned.ssm.B_bias.data = B_bias_new
                        single_layer_pruned.ssm.C_bias.data = C_bias_new
                        # overwrite new state dimension
                        single_layer_pruned.ssm.state_channels = reduced_order
                        single_layer_pruned.state_channels = reduced_order

                        # get parms and MACs
                        num_params = single_layer_pruned.get_number_of_parameters()
                        num_MACs= single_layer_pruned.get_number_of_MACs()
                        #Replace model in solver with pruned version and then fit it
                        solver = SolverClassification(device, single_layer_pruned, train_dataloader, val_dataloader, average_states=Mean_time_pooling, reg=reg)
                        # and evaluate with new system.
                        #solver.model = single_layer_pruned.to(device)
                        #train_results =  solver.train_reg(lambdas=reg_list)
                        train_results =  solver.train()
                        test_acc_pruned = solver.evaluate(test_dataloader)

                        # Store results in dataframe
                        df_pruning_results = pd.DataFrame({'dataset': DATASET, 'run_id': run_id, 'remaining_state_ratio': remaining_state_ratio, 'reduced_order': reduced_order, 'test_acc_pruned': test_acc_pruned, 'params': num_params, 'params_orig': num_params_orig, 'params_red':1-num_params/num_params_orig, 'MACs': num_MACs, 'MACs_orig': num_MACs_orig, 'param_red':1-num_MACs/num_MACs_orig}, index=[0])
                        if prune_idx == 0 and run_id == 0:
                            df_dataset_pruning_results = df_pruning_results
                        else:
                            df_dataset_pruning_results = pd.concat([df_dataset_pruning_results, df_pruning_results], ignore_index=True)

                        df_dataset_pruning_results.to_csv(os.path.join(results_folder, f'{DATASET}_pruning_results.csv'), index=False)




