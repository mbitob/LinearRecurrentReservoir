from typing import Optional

import torch
from torch.nn import functional as F
import numpy as np

from .associative_scan import associative_scan, binary_operator, apply_ewma
from .init import make_linear_eigenvalues, init_log_steps, S5_init, BC_init, bias_init, init_lru_parameters


def as_complex(t: torch.Tensor, dtype=torch.complex64):
    assert t.shape[-1] == 2, "as_complex can only be done on tensors with shape=(...,2)"
    nt = torch.complex(t[..., 0], t[..., 1])
    if nt.dtype != dtype:
        nt = nt.type(dtype)
    return nt

def discretize_zoh(Lambda, B, B_bias, Delta):
    """Discretize a diagonalized, continuous-time linear SSM
    using zero-order hold method.
    Args:
        Lambda (complex64): diagonal state matrix              (P,)
        B      (complex64): input matrix + bias                (P, H + 1)
        Delta (float32): discretization step sizes             (P,)
    Returns:
        discretized Lambda_bar (complex64), B_bar (complex64)  (P,), (P,H + 1)
    """
    Lambda_bar = torch.exp(Lambda * Delta)
    Lambda_tmp = ((Lambda_bar - 1)/Lambda)
    B_bar = Lambda_tmp[..., None] * B
    B_bias_bar = Lambda_tmp * B_bias
    return Lambda_bar, B_bar, B_bias_bar


class SSM(torch.nn.Module):
    def __init__(self, *args,
                 in_channels: int,
                 state_channels: int,
                 out_channels: int,
                 D_matrix=False,
                 input_bias=False,
                 output_bias=False,
                 complex_output=False,
                 bias_init_dist='zero',
                 initialization_method = 'SEdge', # 'SEdge', 'S5', 
                 stability='abs',
                 dt_min: float = 0.001,# only affecting SEdge and S5
                 dt_max: float = 0.1,# only affecting SEdge and S5
                 step_scale: float = 1.0,
                 symmetry = True
                 ):

        super().__init__()
        self.in_channels = in_channels
        self.state_channels = state_channels
        self.out_channels = out_channels
        self.D_matrix = D_matrix
        self.input_bias = input_bias
        self.output_bias = output_bias
        self.complex_output = complex_output
        self.dt_min = dt_min
        self.dt_max = dt_max
        self.step_scale = step_scale
        self.bias_init_dist = bias_init_dist

        #self.BC_init_dist = BC_init_dist
        self.stability = stability
        self.symmetric = symmetry

        if len(args) > 0:
            print(args)
            raise ValueError("SSM does not support positional arguments, use keyword arguments instead.")

        if initialization_method == 'SEdge':
            self.log_step = torch.nn.Parameter(init_log_steps(state_channels, dt_min, dt_max))
            self.Lambda = torch.nn.Parameter(as_complex(make_linear_eigenvalues(state_channels)))
            B = BC_init(in_channels=in_channels, out_channels=state_channels, dist='orthogonal')
            self.B = torch.nn.Parameter(as_complex(B), requires_grad=True)
            C = BC_init(in_channels=state_channels, out_channels=out_channels, dist='orthogonal')
            self.C = torch.nn.Parameter(as_complex(C), requires_grad=True)

        elif initialization_method == 'S5':
            lamb, B, C = S5_init(in_dim=in_channels, out_dim=out_channels, hidden_dim=state_channels)
            self.Lambda = torch.nn.Parameter(as_complex(lamb))
            self.B = torch.nn.Parameter(as_complex(B), requires_grad=True)
            self.C = torch.nn.Parameter(as_complex(2*C), requires_grad=True)
            self.log_step = torch.nn.Parameter(init_log_steps(self.Lambda.shape[0], dt_min, dt_max))

        elif initialization_method == 'LRU':
            raise NotImplementedError("LRU not supported for continious-time SSM use discret version")
        
        else:
            raise NotImplementedError(f"init method {initialization_method} not implemented")
        
        if self.D_matrix == False:
            self.D = torch.nn.Parameter(as_complex(torch.zeros((out_channels,in_channels,2))), requires_grad=False)
        else:
            D = BC_init(in_channels=in_channels, out_channels=out_channels, dist='orthogonal')
            self.D = torch.nn.Parameter(as_complex(D), requires_grad=self.D_matrix)
        
        self.B_bias = torch.nn.Parameter(as_complex(bias_init(state_channels, bias_init_dist)),requires_grad=self.input_bias)  # Disable by deactivating requires_grad
        self.C_bias = torch.nn.Parameter(as_complex(bias_init(out_channels, bias_init_dist)),requires_grad=self.output_bias)

        self.discretize = discretize_zoh

        if self.stability == 'abs':
            self.ensure_stability = lambda x: -torch.abs(x)
        elif self.stability == 'relu':
            self.ensure_stability = lambda x: -F.relu(-x)
        else:
            raise ValueError(f"Unknown stability type: {self.stability}")

        if not self.symmetric:
            self.ensure_symmetry = torch.abs
        else:
            self.ensure_symmetry = lambda x: x
        
    def set_step_scale(self, step_scale):
        self.step_scale = step_scale

    def forward(self, signal):
        with torch.no_grad():
            # ensure stabilityy and symmetry
            self.Lambda.data.real = self.ensure_stability(self.Lambda.data.real)
            self.Lambda.data.imag = self.ensure_symmetry(self.Lambda.data.imag)

        step = self.step_scale * torch.exp(self.log_step)
        Lambda_bars, B_bar, B_bias_bar = self.discretize(self.Lambda, self.B, self.B_bias, step)
        # forward = apply_ssm
        cinput_sequence = signal.type(Lambda_bars.dtype)  # Cast to correct complex type
        # Static timesteps
        Bu_elements = cinput_sequence@B_bar.T + B_bias_bar.view(1,1,-1)
        if Lambda_bars.ndim == 1:  # Repeat for associative_scan
            Lambda_bars = Lambda_bars.tile(signal.shape[1], 1)

        _, xs = torch.vmap(lambda Bu : associative_scan(binary_operator, (Lambda_bars, Bu)))(Bu_elements)
        if self.D_matrix:
            y = xs@self.C.T + self.C_bias.view(1,1,-1) + cinput_sequence@self.D.T
        else:
            y = xs@self.C.T + self.C_bias.view(1,1,-1)

        if self.complex_output:
            return y
        else:
            return y.real
        

class SSM_v2(torch.nn.Module):
    def __init__(self, *args,
                 in_channels: int,
                 state_channels: int,
                 out_channels: int,
                 D_matrix=False,
                 input_bias=False,
                 output_bias=False,
                 complex_output=False,
                 bias_init_dist='zero',
                 initialization_method = 'SEdge', # 'SEdge', 'S5', 
                 stability='abs',
                 dt_min: float = 0.001,# only affecting SEdge and S5
                 dt_max: float = 0.1,# only affecting SEdge and S5
                 step_scale: float = 1.0,
                 symmetry = True
                 ):

        super().__init__()
        self.in_channels = in_channels
        self.state_channels = state_channels
        self.out_channels = out_channels
        self.D_matrix = D_matrix
        self.input_bias = input_bias
        self.output_bias = output_bias
        self.complex_output = complex_output
        self.dt_min = dt_min
        self.dt_max = dt_max
        self.step_scale = step_scale
        self.bias_init_dist = bias_init_dist

        #self.BC_init_dist = BC_init_dist
        self.stability = stability
        self.symmetric = symmetry

        if len(args) > 0:
            print(args)
            raise ValueError("SSM does not support positional arguments, use keyword arguments instead.")

        if initialization_method == 'SEdge':
            self.log_step = torch.nn.Parameter(init_log_steps(state_channels, dt_min, dt_max))
            self.Lambda = torch.nn.Parameter(as_complex(make_linear_eigenvalues(state_channels)))
            B = BC_init(in_channels=in_channels, out_channels=state_channels, dist='orthogonal')
            self.B = torch.nn.Parameter(as_complex(B), requires_grad=True)
            C = BC_init(in_channels=state_channels, out_channels=out_channels, dist='orthogonal')
            self.C = torch.nn.Parameter(as_complex(C), requires_grad=True)


        elif initialization_method == 'S5':
            lamb, B, C = S5_init(in_dim=in_channels, out_dim=out_channels, hidden_dim=state_channels)
            self.Lambda = torch.nn.Parameter(as_complex(lamb))
            self.B = torch.nn.Parameter(as_complex(B), requires_grad=True)
            self.C = torch.nn.Parameter(as_complex(2*C), requires_grad=True)
            self.log_step = torch.nn.Parameter(init_log_steps(self.Lambda.shape[0], dt_min, dt_max))



        elif initialization_method == 'LRU':
            raise NotImplementedError("LRU not supported for continious-time SSM use discret version")
        
        else:
            raise NotImplementedError(f"init method {initialization_method} not implemented")
        
        if self.D_matrix == False:
            self.D = torch.nn.Parameter(as_complex(torch.zeros((out_channels,in_channels,2))), requires_grad=False)
        else:
            D = BC_init(in_channels=in_channels, out_channels=out_channels, dist='orthogonal')
            self.D = torch.nn.Parameter(as_complex(D), requires_grad=self.D_matrix)
        
        self.B_bias = torch.nn.Parameter(as_complex(bias_init(state_channels, bias_init_dist)),requires_grad=self.input_bias)  # Disable by deactivating requires_grad
        self.C_bias = torch.nn.Parameter(as_complex(bias_init(out_channels, bias_init_dist)),requires_grad=self.output_bias)

        self.discretize = discretize_zoh

        if self.stability == 'abs':
            self.ensure_stability = lambda x: -torch.abs(x)
        elif self.stability == 'relu':
            self.ensure_stability = lambda x: -F.relu(-x)
        else:
            raise ValueError(f"Unknown stability type: {self.stability}")

        if not self.symmetric:
            self.ensure_symmetry = torch.abs
        else:
            self.ensure_symmetry = lambda x: x

        # overwrite B and C to have zero imaginary part, since we want to have real input and output
        self.B.data.imag  = torch.zeros_like(self.B.data.imag)
        self.C.data.imag  = torch.zeros_like(self.C.data.imag)
        
    def set_step_scale(self, step_scale):
        self.step_scale = step_scale

    def forward(self, signal):
        with torch.no_grad():
            # ensure stabilityy and symmetry
            self.Lambda.data.real = self.ensure_stability(self.Lambda.data.real)
            self.Lambda.data.imag = self.ensure_symmetry(self.Lambda.data.imag)
            # overwrite B and C to have zero imaginary part, since we want to have real input and output
            self.B.data.imag  = torch.zeros_like(self.B.data.imag)
            self.C.data.imag  = torch.zeros_like(self.C.data.imag)

        step = self.step_scale * torch.exp(self.log_step)
        Lambda_bars, B_bar, B_bias_bar = self.discretize(self.Lambda, self.B, self.B_bias, step)
        # forward = apply_ssm
        cinput_sequence = signal.type(Lambda_bars.dtype)  # Cast to correct complex type
        # Static timesteps
        Bu_elements = cinput_sequence@B_bar.T + B_bias_bar.view(1,1,-1)
        if Lambda_bars.ndim == 1:  # Repeat for associative_scan
            Lambda_bars = Lambda_bars.tile(signal.shape[1], 1)

        _, xs = torch.vmap(lambda Bu : associative_scan(binary_operator, (Lambda_bars, Bu)))(Bu_elements)
        if self.D_matrix:
            y = xs@self.C.T + self.C_bias.view(1,1,-1) + cinput_sequence@self.D.T
        else:
            y = xs@self.C.T + self.C_bias.view(1,1,-1)

        if self.complex_output:
            return y
        else:
            return y.imag
        

class SSM_discrete(torch.nn.Module):
    # This class is going to be used as our Linear Reservoir
    def __init__(self, *args,
                 in_channels: int,
                 state_channels: int,
                 out_channels: int,
                 D_matrix=False,
                 input_bias=False,
                 output_bias=False,
                 complex_output=False,
                 bias_init_dist='zero',
                 initialization_method = 'SEdge', # 'SEdge', 'S5', 'LRU
                 stability='abs',
                 dt_min: float = 0.001,# only affecting SEdge and S5
                 dt_max: float = 0.1,# only affecting SEdge and S5
                 symmetric = True
                 ):

        super().__init__()
        self.in_channels = in_channels
        self.state_channels = state_channels
        self.out_channels = out_channels
        self.D_matrix = D_matrix
        self.input_bias = input_bias
        self.output_bias = output_bias
        self.complex_output = complex_output
        self.dt_min = dt_min
        self.dt_max = dt_max
        self.bias_init_dist = bias_init_dist
        self.symmetric = symmetric
        self.discretize = discretize_zoh
        self.stability = stability

        if len(args) > 0:
            print(args)
            raise ValueError("SSM does not support positional arguments, use keyword arguments instead.")
        
        self.B_bias = torch.nn.Parameter(as_complex(bias_init(state_channels, bias_init_dist)),requires_grad=self.input_bias)  # Disable by deactivating requires_grad
        self.C_bias = torch.nn.Parameter(as_complex(bias_init(out_channels, bias_init_dist)),requires_grad=self.output_bias) # Disable by deactivating requires_grad


        if initialization_method == 'SEdge':
            self.log_step = torch.nn.Parameter(init_log_steps(state_channels, dt_min, dt_max))
            self.Lambda = torch.nn.Parameter(as_complex(make_linear_eigenvalues(state_channels)))
            B = BC_init(in_channels=in_channels, out_channels=state_channels, dist='orthogonal')
            self.B = torch.nn.Parameter(as_complex(B), requires_grad=True)
            C = BC_init(in_channels=state_channels, out_channels=out_channels, dist='orthogonal')
            self.C = torch.nn.Parameter(as_complex(C), requires_grad=True)
            # convert once to discrete-time
            step =  torch.exp(self.log_step)
            Lambda_bars, B_bar, B_bias_bar = self.discretize(self.Lambda, self.B, self.B_bias, step)
            self.Lambda =  torch.nn.Parameter(Lambda_bars)
            self.B = torch.nn.Parameter(B_bar)
            self.B_bias = torch.nn.Parameter(B_bias_bar)

        elif initialization_method == 'S5':
            lamb, B, C = S5_init(in_dim=in_channels, out_dim=out_channels, hidden_dim=state_channels)
            self.Lambda = torch.nn.Parameter(as_complex(lamb))
            self.B = torch.nn.Parameter(as_complex(B), requires_grad=True)
            self.C = torch.nn.Parameter(as_complex(2*C), requires_grad=True)
            #self.B_bias = torch.nn.Parameter(self.B_bias.data[:self.Lambda.shape[0], ...], requires_grad=True)
            self.log_step = torch.nn.Parameter(init_log_steps(self.Lambda.shape[0], dt_min, dt_max))
            # convert once to discrete-time
            step =  torch.exp(self.log_step)
            Lambda_bars, B_bar, B_bias_bar = self.discretize(self.Lambda, self.B, self.B_bias, step)
            self.Lambda =  torch.nn.Parameter(Lambda_bars)
            self.B = torch.nn.Parameter(B_bar)
            self.B_bias = torch.nn.Parameter(B_bias_bar)


        elif initialization_method == 'LRU':
            nu_log, theta_log, B_re, B_im, C_re, C_im, D, gamma_log = init_lru_parameters(self.state_channels, self.in_channels, self.out_channels)
            Lambda = torch.exp(-torch.exp(nu_log) + 1j*torch.exp(theta_log))
            B_norm = (B_re + 1j*B_im) * torch.exp(gamma_log).unsqueeze(-1)
            C = C_re + 1j*C_im
            self.Lambda =  torch.nn.Parameter(Lambda)
            self.B = torch.nn.Parameter(B_norm)
            self.C = torch.nn.Parameter(C)
        
        else:
            raise NotImplementedError(f"init method {initialization_method} not implemented")
        
        if self.D_matrix == False:
            self.D = torch.nn.Parameter(as_complex(torch.zeros((out_channels,in_channels,2))), requires_grad=False)
        else:
            D = BC_init(in_channels=in_channels, out_channels=out_channels, dist='orthogonal')
            self.D = torch.nn.Parameter(as_complex(D), requires_grad=self.D_matrix)
        

        self.discretize = discretize_zoh

        if self.stability == 'abs':
            self.ensure_stability = lambda x: -torch.abs(x)
        elif self.stability == 'relu':
            self.ensure_stability = lambda x: -F.relu(-x)
        else:
            raise ValueError(f"Unknown stability type: {self.stability}")

        if not self.symmetric:
            self.ensure_symetry = torch.abs
        else:
            self.ensure_symetry = lambda x: x
        
    def forward(self, signal):
        # Since we operate in discrete time as a reservoir here we do not restrict the eigenvalue
        #with torch.no_grad():
            # ensure stabilityy and symmetry
        #    self.Lambda.data.real = self.ensure_stability(self.Lambda.data.real)
        #    self.Lambda.data.imag = self.ensure_symetry(self.Lambda.data.imag)

        #step = self.step_scale * torch.exp(self.log_step)
        #Lambda_bars, B_bar, B_bias_bar = self.discretize(self.Lambda, self.B, self.B_bias, step)
        Lambda_bars = self.Lambda
        B_bar = self.B
        B_bias_bar = self.B_bias
        # forward = apply_ssm
        cinput_sequence = signal.type(Lambda_bars.dtype)  # Cast to correct complex type
        # Static timesteps
        Bu_elements = cinput_sequence@B_bar.T + B_bias_bar.view(1,1,-1)
        if Lambda_bars.ndim == 1:  # Repeat for associative_scan
            Lambda_bars = Lambda_bars.tile(signal.shape[1], 1)

        _, xs = torch.vmap(lambda Bu : associative_scan(binary_operator, (Lambda_bars, Bu)))(Bu_elements)
        if self.D_matrix:
            y = xs@self.C.T + self.C_bias.view(1,1,-1) + cinput_sequence@self.D.T
        else:
            y = xs@self.C.T + self.C_bias.view(1,1,-1)

        if self.complex_output:
            return y
        else:
            return y.real
        

class SSM_structured_reservoir(torch.nn.Module):
    def __init__(self, *args,
                 in_channels=1,
                 state_channels: int,
                 complex_output=False,
                 frequency_spacing = 'linear', #
                 damping = 0.005,
                 omega_min = 0.01,
                 omega_max = 0.99*np.pi
                 ):

        super().__init__()
        self.in_channels = in_channels
        self.state_channels = state_channels
        self.complex_output = complex_output

        #B_r = torch.empty(state_channels, in_channels)
        if in_channels == 1:
            B_r = torch.ones(state_channels, in_channels)
        
        else: 
            raise NotImplementedError("Structured reservoir only implemented for single input channel")

        self.B = torch.nn.Parameter(B_r)
        print(self.B.shape)
        
        if frequency_spacing == 'linear':
            freqs = torch.linspace(omega_min, omega_max, state_channels)
        elif frequency_spacing == 'log':
            freqs = torch.logspace(np.log10(omega_min), np.log10(omega_max), steps=state_channels)
        else:
            #frequency_spacing == 'mel':
            raise NotImplementedError("Other Freq. spacing need to be implemented")
        
        self.Lambda_imag = torch.nn.Parameter(freqs)
        self.Lambda_real = torch.nn.Parameter(-damping*torch.ones_like(self.Lambda_imag))

        # rescaling B to match closely to magnitude response of one

        #self.B.data = -2*self.Lambda_real.data.unsqueeze(1) * self.B.data
        self.B.data = -2*self.Lambda_real.data.unsqueeze(1) * self.B.data
        #self.B.data = -2*self.Lambda_real.data.unsqueeze(1) * self.B.data*2000

        
        

        
    def forward(self, signal):
        Lambda_bars = torch.exp((self.Lambda_real + 1j*self.Lambda_imag))
        # Static timesteps
        Bu_elements = signal@self.B.T 
        if Lambda_bars.ndim == 1:  # Repeat for associative_scan
            Lambda_bars = Lambda_bars.tile(signal.shape[1], 1)
        _, xs = torch.vmap(lambda Bu : associative_scan(binary_operator, (Lambda_bars, Bu)))(Bu_elements.type(Lambda_bars.dtype))

        if self.complex_output:
            out = xs
        else:
            out = xs.imag

        return out
    
class EWMA(torch.nn.Module):
    def __init__(self, d_in:int, time_constant_steps=16000/5): 
        """The Trainable EWMA Class
        Args:
            d_in        (int32):     Number of features of input
        """
        super().__init__()
        self.d_in = d_in
        print('EWMA lambdas', d_in)
        time_constant_steps = torch.ones(d_in, dtype=torch.float) * time_constant_steps
        self.lambdas = torch.nn.Parameter(-1/time_constant_steps, requires_grad=False)
        #print(self.time_constants)

    def forward(self, signal):
        with torch.no_grad():
            self.lambdas.data = -torch.abs(self.lambdas.data)

        alphas = 1 - torch.exp(self.lambdas)
        #alphas = alphas.to()
        #print('ALPHA--------------------',alphas)
        
        return apply_ewma(alphas, signal)