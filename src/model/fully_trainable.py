from typing import Optional, Union, Literal

import torch
from torch import nn
from src.model.sequence_layer import SequenceLayer

class FullyTrainable(nn.Module):
    """FullyTrainable is a sequence layer that can be trained end-to-end with the rest of the model.

    """

    def __init__(self,
        in_channels: int,
        state_channels: int,
        out_channels: int,
        out_classes: int,
        initialization_method = 'SEdge', # SEdge, S5, LRU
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
        average_states: bool = True,
    ) -> None:

        super().__init__()

        self.sequence_layer = SequenceLayer(
            in_channels=in_channels,
            state_channels=state_channels,
            out_channels=out_channels,
            initialization_method=initialization_method,
            D_matrix=D_matrix,
            symmetric=symmetric,
            input_bias=input_bias,
            output_bias=output_bias,
            complex_input=complex_input,
            complex_output=complex_output,
            dt_min=dt_min,
            dt_max=dt_max,
            step_scale=step_scale,
            stability=stability,
            normalization=normalization,
            act=act,
        )
        self.readout_layer = nn.Linear(out_channels, out_classes) # output projection
        self.average_states = average_states

    def forward(self, x):
        states = self.sequence_layer(x)
        # Average states across time steps if average_states is True
        if self.average_states:
            states = states.mean(dim=1)  # (batch_size, out_channels)
        else:
            states = states[:, -1, :]  # (batch_size, out_channels)
        output = self.readout_layer(states)  # (batch_size, out_classes)
        return output

        
