from typing import Union, Optional, List

import torch
import numpy as np

from .sequence_layer import SequenceLayer
from .random_zero_order_hold import RandomZeroOrderHold


class SC_Model_classifier(torch.nn.Module):
    def __init__(self, *,
                 input_size=1, classes=35, hidden_sizes=[], output_sizes=[], ZeroOrderHoldRegularization=[],
                 D_matrix: Union[bool, List[bool]] = False,
                 symmetric: Union[bool, List[bool]] = False,
                 input_bias: Union[bool, List[bool]] = False,
                 bias_init_dist: Union[str, List[str]] = 'zero',
                 output_bias: Union[bool, List[bool]] = False,
                 complex_output: Union[bool, List[bool]] = False,
                 BC_init_dist: Union[str, List[str]] = 'orthogonal',
                 stability: Union[str, List[str]] = 'abs',
                 normalization: Union[Optional[Union['ln', 'bn']], List[str]] = None,
                 trainable_SkipLayer: Optional[Union['Linear', 'Identity']] = 'Linear',
                 act: Union[Union['ReLU', 'LeakyReLU', 'Identity', 'Norm'], List[str]] = 'ReLU',
                 dropout: Union[float, List[float]] = 0.0,
                 **kwargs,
                 ):

        super(SC_Model_classifier, self).__init__()

        if 'n_layer' in kwargs:
            raise ValueError(
                'n_layer is deprecated in SC_Model_classifier, use lists of hidden_sizes and output_sizes instead')

        if len(kwargs) > 0:
            raise ValueError('Unknown keyword arguments: ' + str(kwargs))

        if not isinstance(hidden_sizes, list):
            raise ValueError('hidden_sizes must be a list')

        if not isinstance(output_sizes, list):
            raise ValueError('output_sizes must be a list')

        if not isinstance(ZeroOrderHoldRegularization, list):
            if isinstance(ZeroOrderHoldRegularization, float):
                ZeroOrderHoldRegularization = [ZeroOrderHoldRegularization]*len(hidden_sizes)
            elif ZeroOrderHoldRegularization is None:
                ZeroOrderHoldRegularization = []
            else:
                raise ValueError(
                    'ZeroOrderHoldRegularization must be a list of floats, or a float or None or empty list')

        if len(hidden_sizes) != len(output_sizes):
            raise ValueError(
                'hidden_sizes and output_sizes must have the same length')

        if len(ZeroOrderHoldRegularization) != 0 and len(ZeroOrderHoldRegularization) != len(hidden_sizes):
            print(ZeroOrderHoldRegularization)
            print(hidden_sizes)
            raise ValueError('ZeroOrderHoldRegularization must have the same length as hidden_sizes')

        length = len(hidden_sizes)

        if not isinstance(D_matrix, list):
            D_matrix = [D_matrix]*length
        if not isinstance(symmetric, list):
            symmetric = [symmetric]*length
        if not isinstance(input_bias, list):
            input_bias = [input_bias]*length
        if not isinstance(bias_init_dist, list):
            bias_init_dist = [bias_init_dist]*length
        if not isinstance(output_bias, list):
            output_bias = [output_bias]*length
        if not isinstance(complex_output, list):
            complex_output = [complex_output]*length
        if not isinstance(BC_init_dist, list):
            BC_init_dist = [BC_init_dist]*length
        if not isinstance(stability, list):
            stability = [stability]*length
        if not isinstance(normalization, list):
            normalization = [normalization]*length
        if not isinstance(trainable_SkipLayer, list):
            trainable_SkipLayer = [trainable_SkipLayer]*length
        if not isinstance(act, list):
            act = [act]*length
        if not isinstance(dropout, list):
            dropout = [dropout]*length

        self.input_size = input_size
        self.classes = classes
        self.hidden_sizes = hidden_sizes
        self.output_sizes = output_sizes
        self.D_matrix = D_matrix
        self.symmetric = symmetric
        self.input_bias = input_bias
        self.bias_init_dist = bias_init_dist
        self.output_bias = output_bias
        self.complex_output = complex_output
        self.BC_init_dist = BC_init_dist
        self.stability = stability
        self.normalization = normalization
        self.trainable_SkipLayer = trainable_SkipLayer
        self.act = act
        self.dropout = dropout

        in_channels = [input_size, *output_sizes[:-1]]
        print(f'Input channels:  {in_channels}')
        print(f'Output channels: {output_sizes}')
        


        sequence_layers = []
        for i in range(len(hidden_sizes)):
            sequence_layers.append(SequenceLayer(
                in_channels=in_channels[i],
                state_channels=self.hidden_sizes[i],
                out_channels=self.output_sizes[i],
                D_matrix=self.D_matrix[i],
                symmetric=self.symmetric[i],
                input_bias=self.input_bias[i],
                output_bias=self.output_bias[i],
                complex_input=False,
                complex_output=self.complex_output[i],
                #bias_init_dist=self.bias_init_dist[i],
                #BC_init_dist=self.BC_init_dist[i],
                stability=self.stability[i],
                normalization=self.normalization[i],
                #trainable_SkipLayer=self.trainable_SkipLayer[i],
                #dropout=self.dropout[i],
                act=self.act[i],
            ))

        Reg_layers = []
        for i, _ in enumerate(ZeroOrderHoldRegularization):
            Reg_layers.append(RandomZeroOrderHold(
                ZeroOrderHoldRegularization[i]))
        
        # sequence_layers = [torch.nn.Sequential(torch.nn.Conv1d(in_channels[i], self.output_sizes[i], kernel_size=17, padding='same'),torch.nn.LeakyReLU()) for i in range(len(hidden_sizes))] 


        self.seq = torch.nn.Sequential(*sequence_layers)

        if len(ZeroOrderHoldRegularization) > 0:
            self.reg = torch.nn.Sequential(*Reg_layers)
        else:
            self.reg = torch.nn.Sequential(*([torch.nn.Identity()]*len(self.seq)))
        print(output_sizes[-1], self.classes)

        self.decoder = torch.nn.Linear(output_sizes[-1], self.classes)
        # print('decoder norm', torch.norm(self.decoder.weight.data, dim=1, keepdim=True))
        # print(np.sqrt(4/12))
        self.decoder.weight.data = np.sqrt(
            4/12)*self.decoder.weight.data/torch.norm(self.decoder.weight.data, dim=1, keepdim=True)

        self.input_norm = torch.nn.BatchNorm1d(input_size, affine=True, momentum=1e-2)  # works

        # self.scale=torch.nn.Parameter(torch.ones(classes), requires_grad=True)
        # self.bias=torch.nn.Parameter(-torch.ones(classes), requires_grad=True)

        # self.hidden_decoder = torch.nn.Sequential(torch.nn.Linear(output_sizes[-1], output_sizes[-1]), torch.nn.ReLU())


    def forward(self, inputs, reduce=True):
        for i, _ in enumerate(self.seq):
            inputs = self.seq[i](inputs)
            inputs = self.reg[i](inputs)

        if reduce:
            inputs = torch.mean(inputs, dim=1)

        inputs = self.decoder(inputs)
        return inputs

    def set_step_scale(self, step_scales, previous_step_scales=None):
        # self.step_scales = step_scales
        if type(previous_step_scales) is list or type(previous_step_scales) is tuple:
            previous_step_scales = previous_step_scales[0]
            raise ValueError(
                'previous_step_scales must be a single value or None, not a list or tuple. If you want to use a list, use the set_step_scales method instead.')

        previous_step_scales = [previous_step_scales, *step_scales[:-1]]
        next_step_scales = step_scales[1:] + [step_scales[-1]]

        # print(f'Setting step scales: {step_scales}, previous_step_scales: {previous_step_scales}, next_step_scales: {next_step_scales}')
        assert len(previous_step_scales) == len(step_scales) == len(next_step_scales) == len(self.seq), f'Length mismatch: previous_step_scales: {len(previous_step_scales)}, step_scales: {len(step_scales)}, next_step_scales: {len(next_step_scales)}, seq: {len(self.seq)} '

        for previous_step_scale, step_scale, next_step_scale, layer in zip(
                previous_step_scales, step_scales, next_step_scales, self.seq):
            layer.set_step_scale(step_scale, previous_step_scale, next_step_scale)

    def get_number_of_parameters(self):
        params = 0
        for layer in self.seq:
            params += layer.get_number_of_parameters()

        params += sum(p.numel() for p in self.decoder.parameters() if p.requires_grad)

        # params += 2 # Input BN

        return params

    def get_number_of_MACs(self, subgraph_exec=False):
        n_MACs = 0
        for i, layer in enumerate(self.seq):
            # print(i, " : ", layer.get_number_of_MACs())
            n_MACs += layer.get_number_of_MACs(subgraph_exec)

        n_MACs += self.decoder.in_features/self.seq[-1].ssm.step_scale  # reduction layer, only additions
        n_MACs += 2*self.decoder.in_features * self.decoder.out_features/16000  # decoder layer (16000 samples)

        # n_MACs += 1 # Input BN

        return n_MACs
