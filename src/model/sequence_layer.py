from typing import Literal, Optional, Union

import torch
import torch.nn.functional as F

import numpy as np

from .ssm import SSM, SSM_discrete, SSM_structured_reservoir, SSM_v2
from .batch_norm_transposed import ComplexBatchNorm1dT, BatchNorm1dT

class SequenceLayer(torch.nn.Module):
    def __init__(self, *args,
                 in_channels: int,
                 state_channels: int,
                 out_channels: int,
                 initialization_method = 'SEdge', # SEdge, S5
                 D_matrix=False,
                 symmetric: bool = False,
                 input_bias=False,
                 output_bias=False,
                 complex_input=False,
                 complex_output=False,
                 dt_min: float = 0.001,
                 dt_max: float = 0.1,
                 step_scale: float = 1.0,
                 stability='abs',
                 normalization: Optional[Literal['bn']] = None,
                 #trainable_SkipLayer:Optional[Union['Linear', 'Identity', 'Elementwise', 'Scalar']]='Linear',
                 #dropout=0.0,
                 act:Literal['ReLU', 'LeakyReLU', 'Identity', 'Tanh']='ReLU',

                 ):
        super().__init__()
        self.in_channels = in_channels
        self.state_channels = state_channels
        self.out_channels = out_channels
        self.initialization_method = initialization_method
        self.D_matrix = D_matrix
        self.step_scale = step_scale
        self.previous_step_scale = step_scale
        self.next_step_scale = step_scale
        self.input_bias = input_bias
        self.output_bias = output_bias
        self.norm = normalization
        self.complex_input = complex_input
        self.complex_output = complex_output
        self.stability = stability
        self.act = act
        self.symmetric = symmetric

        if len(args) > 0:
            print(args)
            raise ValueError("SequenceLayer does not support positional arguments, use keyword arguments instead.")

        self.ssm = SSM_v2( # Changed to realvalued B,C version..
            in_channels=in_channels,
            state_channels=state_channels,
            out_channels=out_channels,
            initialization_method=initialization_method,
            D_matrix=D_matrix,
            input_bias=input_bias,
            output_bias=output_bias,
            complex_output=complex_output,
            dt_min=dt_min,
            dt_max=dt_max,
            step_scale=step_scale,
            stability=stability,
            symmetry=symmetric
        )

        if normalization == 'bn':
            # batch norm 1d needs NxCxL input shape
            if complex_input:
                self.attn_norm = ComplexBatchNorm1dT(out_channels)
            else:
                self.attn_norm = BatchNorm1dT(out_channels)
                # self.attn_norm_2 = BatchNorm1dT(out_channels)
        else:
            print(f"Using no normalization, normalization={normalization}")
            self.attn_norm = torch.nn.Identity()

        if act == 'ReLU':
            self.act_layer = torch.nn.ReLU()
        elif act == 'LeakyReLU' or act == 'LeakyRELu':
            self.act_layer = torch.nn.LeakyReLU()
        elif act == 'Identity':
            self.act_layer = torch.nn.Identity()
        elif act == 'Tanh':
            self.act_layer = torch.nn.Tanh()
        else:
            print(f'act: {act}')
            raise NotImplementedError('Activation function not implemented')

    def forward(self, x):

        if self.step_scale != self.previous_step_scale:
            x = x[:, ::int(self.step_scale/self.previous_step_scale), :]
        
        out_ssm = self.ssm(x)
        out_act = self.act_layer(out_ssm)
        out = self.attn_norm(out_act)

        return out

    def set_step_scale(self, step_scale, previous_step_scale=None, next_step_scale=None):
        self.step_scale = step_scale
        self.previous_step_scale = previous_step_scale
        self.next_step_scale = next_step_scale if next_step_scale is not None else step_scale

        if previous_step_scale is None:
            self.ssm.set_step_scale(step_scale)
        else:
            self.ssm.set_step_scale(step_scale)

    def get_number_of_parameters(self):
        # analytical calculation of the number of parameters
        
        if self.input_bias:
            B_bias = self.state_channels*2
        else:
            B_bias = 0

        if self.output_bias:
            C_bias = self.out_channels*2
        else:
            C_bias = 0

        # B/ in Bias Matrix element C
        B = self.in_channels*self.state_channels*2
        # A matrix element C
        A = self.state_channels*2
        # C/ out Bias matrix element C
        C = self.state_channels*self.out_channels*2
        if self.D_matrix:
            # D matrix element C
            D = self.in_channels*self.out_channels*2
        else:
            D = 0

        return A + B + B_bias + C + C_bias  + D 

    # function the get the number of MUltipliy-Add operations of the model

    def get_number_of_MACs(self, subgraph_exec=False):
        # analytical calculation of the number of parameters
        # B Matrix element C @ u element R , bias can be ignored
        B = self.in_channels*self.state_channels*2
        # A matrix element C @ x element C
        A = self.state_channels*4
        if self.complex_output:
            # C Matrix element C @ x element C, bias can be ignored, but output is elemet C
            C = self.state_channels*self.out_channels*4
        else:
            # C Matrix element C @ x element C, bias can be ignored, but output is elemet R
            C = self.state_channels*self.out_channels*2

        if self.D_matrix:
            # D Matrix element C @ u element R, bias can be ignored
            D = self.in_channels*self.out_channels*2
        else:
            D = 0

        # now combine based on step scale
        update_macs = (A+B)/self.step_scale
        if subgraph_exec:
            # if subgraph execution is used, we need to scale the output MACs as the next step scale is used
            output_macs = (C+D)/self.next_step_scale
        else:
            # if no subgraph execution is used, we use the current step scale
            output_macs = (C+D)/self.step_scale

        return update_macs+output_macs
    

class ReservoirLayer(torch.nn.Module):
    def __init__(self, *args,
                 in_channels: int,
                 state_channels: int,
                 out_channels: int,
                 initialization_method = 'SEdge', # SEdge, S5, LRU
                 D_matrix=False,
                 symmetric: bool = False,
                 input_bias=False,
                 output_bias=False,
                 complex_input=False,
                 complex_output=False,
                 dt_min: float = 0.001,
                 dt_max: float = 0.1,
                 stability='abs',
                 normalization: Optional[Union['bn']] = None,
                 act:Union['ReLU', 'LeakyReLU', 'Identity', 'Tanh', 'Norm']='ReLU',

                 ):
        super().__init__()
        self.in_channels = in_channels
        self.state_channels = state_channels
        self.out_channels = out_channels
        self.initialization_method = initialization_method
        self.D_matrix = D_matrix
        self.input_bias = input_bias
        self.output_bias = output_bias
        self.norm = normalization
        self.complex_input = complex_input
        self.complex_output = complex_output
        self.stability = stability
        self.act = act
        self.symmetric = symmetric

        if len(args) > 0:
            print(args)
            raise ValueError("SequenceLayer does not support positional arguments, use keyword arguments instead.")

        self.ssm = SSM_discrete(
            in_channels=in_channels,
            state_channels=state_channels,
            out_channels=out_channels,
            initialization_method=initialization_method,
            D_matrix=D_matrix,
            symmetric=symmetric,
            input_bias=input_bias,
            output_bias=output_bias,
            complex_output=complex_output,
            dt_min=dt_min,
            dt_max=dt_max,
            stability=stability,
        )

        if normalization == 'bn':
            # batch norm 1d needs NxCxL input shape
            if complex_input:
                self.attn_norm = ComplexBatchNorm1dT(out_channels)
            else:
                self.attn_norm = BatchNorm1dT(out_channels)
                # self.attn_norm_2 = BatchNorm1dT(out_channels)
        else:
            print(f"Using no normalization, normalization={normalization}")
            self.attn_norm = torch.nn.Identity()

        if act == 'ReLU':
            self.act_layer = torch.nn.ReLU()
        elif act == 'LeakyReLU' or act == 'LeakyRELu':
            self.act_layer = torch.nn.LeakyReLU()
        elif act == 'Identity':
            self.act_layer = torch.nn.Identity()
        elif act == 'Tanh':
            self.act_layer = torch.nn.Tanh()
        elif act == 'Norm':
            self.act_layer = torch.abs
        else:
            print(f'act: {act}')
            raise NotImplementedError('Activation function not implemented')

    def forward(self, x):
        out_ssm = self.ssm(x)
        out_act = self.act_layer(out_ssm)
        out = self.attn_norm(out_act)
        return out

    def get_number_of_parameters(self):
        # analytical calculation of the number of parameters

        if self.input_bias:
            B_bias = self.state_channels*2
        else:
            B_bias = 0

        if self.output_bias:
            C_bias = self.out_channels*2
        else:
            C_bias = 0
                
        # B/ in Bias Matrix element C
        B = self.in_channels*self.state_channels*2

        # A matrix element C
        A = self.state_channels*2

        # C/ out Bias matrix element C
        C = self.state_channels*self.out_channels*2

        if self.D_matrix:
            # D matrix element C
            D = self.in_channels*self.out_channels*2
        else:
            D = 0

        return A + B + B_bias + C + C_bias  + D 

    # function the get the number of MUltipliy-Add operations of the model

    def get_number_of_MACs(self, naive = False):
        # analytical calculation of the number of parameters
        # B Matrix element C @ u element R , bias can be ignored
        if naive == False:
            B = self.in_channels*self.state_channels*2
            # A matrix element C @ x element C
            A = self.state_channels*4
            if self.complex_output:
                # C Matrix element C @ x element C, bias can be ignored, but output is elemet C
                C = self.state_channels*self.out_channels*4
            else:
                # C Matrix element C @ x element C, bias can be ignored, but output is elemet R
                C = self.state_channels*self.out_channels*2

            if self.D_matrix:
                # D Matrix element C @ u element R, bias can be ignored
                D = self.in_channels*self.out_channels*2
            else:
                D = 0
        else:
            B = self.in_channels*self.state_channels*4
            # A matrix element C @ x element C
            A = self.state_channels*4
            if self.complex_output:
                # C Matrix element C @ x element C, bias can be ignored, but output is elemet C
                C = self.state_channels*self.out_channels*4
            else:
                # C Matrix element C @ x element C, bias can be ignored, but output is elemet R
                C = self.state_channels*self.out_channels*4

            if self.D_matrix:
                # D Matrix element C @ u element R, bias can be ignored
                D = self.in_channels*self.out_channels*2
            else:
                D = 0

        update_macs = (A+B)
        output_macs = (C+D)
        return update_macs+output_macs





    
class StructuredReservoirLayer(torch.nn.Module):
    def __init__(self, *args,
                 in_channels: int,
                 state_channels: int,
                 #out_channels: int,
                 damping = 0.005,
                 frequency_spacing = 'linear',
                 omega_min = 0.001,
                 omega_max = 0.99*np.pi,
                 #initialization_method = 'SEdge', # SEdge, S5, LRU
                 #D_matrix=False,
                 #symmetric: bool = False,
                 #input_bias=False,
                 #output_bias=False,
                 #complex_input=False,
                 complex_output=False,
                 #dt_min: float = 0.001,
                 #dt_max: float = 0.1,
                 #stability='abs',
                 #normalization: Optional[Union['bn']] = None,
                 act:Union['ReLU', 'LeakyReLU', 'Identity', 'Tanh', 'Norm']='ReLU',
                 mean_reduction = False

                 ):
        super().__init__()
        self.in_channels = in_channels
        self.state_channels = state_channels
        #self.out_channels = out_channels
        self.frequency_spacing = frequency_spacing
        self.damping = damping
        #self.initialization_method = initialization_method
        #self.D_matrix = D_matrix
        #self.input_bias = input_bias
        #self.output_bias = output_bias
        #self.norm = normalization
        #self.complex_input = complex_input
        self.complex_output = complex_output
        #self.stability = stability
        self.act = act
        #self.symmetric = symmetric
        self.mean_reduction = mean_reduction

        if len(args) > 0:
            print(args)
            raise ValueError("SequenceLayer does not support positional arguments, use keyword arguments instead.")

        self.ssm = SSM_structured_reservoir(
            in_channels=in_channels,
            state_channels=state_channels,
            #out_channels=out_channels,
            complex_output=complex_output,
            frequency_spacing=frequency_spacing,
            damping=damping,
            omega_min=omega_min,
            omega_max=omega_max
        )

        if act == 'ReLU':
            self.act_layer = torch.nn.ReLU()
        elif act == 'LeakyReLU' or act == 'LeakyRELu':
            self.act_layer = torch.nn.LeakyReLU()
        elif act == 'Identity':
            self.act_layer = torch.nn.Identity()
        elif act == 'Tanh':
            self.act_layer = torch.nn.Tanh()
        elif act == 'Norm':
            self.act_layer = torch.abs
        elif act == 'Square':
            self.act_layer = torch.square
        else:
            print(f'act: {act}')
            raise NotImplementedError('Activation function not implemented')

    def forward(self, x):
        out_ssm = self.ssm(x)
        out = self.act_layer(out_ssm)
        #out = self.attn_norm(out_act)
        if self.mean_reduction:
            out = torch.mean(out, dim = 1)
            # subsample the output to reduce the sequence length by a factor of 2
            #out = out[:, ::1000, :]
            # flatten the output to be of shape (batch_size, state_channels)
            #out = out.reshape(out.shape[0], -1)
        return out
    
    def get_number_of_parameters(self):
        # analytical calculation of the number of parameters
        # B/ in Bias Matrix element C
        B = self.in_channels*self.state_channels# real valued

        # A matrix element C
        A = self.state_channels*2

        # C/ out Bias matrix element C
        C = 0 # no C matrix

        return A + B # + C  #+ D 

    # function the get the number of MUltipliy-Add operations of the model

    def get_number_of_MACs(self):
        # analytical calculation of the number of parameters
        # B Matrix element C @ u element R , bias can be ignored
        B = self.in_channels*self.state_channels # real valued B real valued input
        # A matrix element C @ x element C
        A = self.state_channels*4
    
        update_macs = (A+B)
        output_macs = 0 # no output layer
        return update_macs+output_macs





