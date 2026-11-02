import torch

## UTILS FOR PRUNING DISCRETE LINEAR RECURRENT MODELS (E.G. LINEAR ESNS, S-EDGE, LRU, etc)

def solve_discrete_lyapunov_diagonal_complex(A_diag, Q):
    """
    Solves the discrete-time Lyapunov equation
        A X A^H - X + Q = 0
    when A is diagonal and complex.

    Args:
        A_diag (torch.Tensor): 1D complex tensor of diagonal elements of A (shape [n]).
        Q (torch.Tensor): Complex matrix Q (shape [n, n]).

    Returns:
        X (torch.Tensor): Solution matrix X (shape [n, n]).
    """
    n = A_diag.shape[0]

    # Broadcastable diagonal entries
    A_i = A_diag.view(n, 1)          # column
    A_j = A_diag.view(1, n).conj()   # row (conjugated)

    # Element-wise solution
    X = Q / (1.0 - A_i * A_j)

    return X

def balance_s_edge_discrete_gpu(Lambda, B, C, D, B_bias, C_bias, eps = 1e-9):
    """
    Performs balanced truncation model order reduction on GPU for speedup
    only valid for complex values systems so far

    Parameters:
    - A, B, C, D, B_bias, C_bias: State-space matrices of the original system + bias terms.
    - epsilon: Small value for numerical stability.

    Returns:
    - A_bal, B_bal, C_bal, D_bal, B_bias_bal, C_bias_bal: Balanced state-space matrices + bias terms.
    """

    Lambda = Lambda.to(torch.complex128)
    B = B.to(torch.complex128)
    C = C.to(torch.complex128)
    B_bias = B_bias.to(torch.complex128)
    C_bias = C_bias.to(torch.complex128)
    if D is not None:
        D = D.to(torch.complex128)
        # ... S-Edge don't has D matrix

    # Step 1: Compute controllability and observability Gramians
    Wc = solve_discrete_lyapunov_diagonal_complex(Lambda, (B @ B.conj().T))
    Wo = solve_discrete_lyapunov_diagonal_complex(Lambda.conj(), (C.conj().T @ C))

    eigvals = torch.linalg.eigvals(Wc @ Wo)
    eigvals = eigvals.real.clamp(min=0.0)
    hsv = torch.sqrt(eigvals)
    hsv, _ = torch.sort(hsv, descending=True)
    hsv = hsv.detach().cpu().numpy()
    #hsv_norm = hsv#/max(hsv)
    #hsv = torch.sqrt(torch.linalg.eigvals(Wc @ Wo))
    #hsv = hsv.detach().cpu().numpy().real

    P = Wc
    Q = Wo

    #print(P.dtype, Q.dtype)

    if not torch.is_complex(P):
        P = P.to(torch.complex128)
    if not torch.is_complex(Q):
        Q = Q.to(torch.complex128)

    # Hermitian sqrtm(P + eps*I)
    eigvals, eigvecs = torch.linalg.eigh(P + eps * torch.eye(P.shape[0], dtype=P.dtype, device=P.device))
    eigvals_clamped = torch.clamp(eigvals.real, min=0)
    eigvals_sqrt = torch.sqrt(eigvals_clamped).to(P.dtype)
    P_sqrt = eigvecs @ torch.diag(eigvals_sqrt) @ eigvecs.conj().T
    # SVD of P_sqrt @ Q @ P_sqrt
    U, Sd, Vh = torch.linalg.svd(P_sqrt @ Q @ P_sqrt)
    # T
    T = P_sqrt @ U @ torch.diag(1.0 / torch.sqrt(torch.sqrt(Sd))).to(P.dtype)
    # T_inv (solve is safer for autograd)
    T_inv = torch.linalg.solve(T, torch.eye(T.shape[0], dtype=P.dtype, device=P.device))

    # Step 4: Transform system matrices
    A_bal = T_inv @ torch.diag(Lambda) @ T
    B_bal = T_inv @ B
    C_bal = C @ T
    D_bal = D
    B_bias_bal = T_inv @ B_bias
    C_bias_bal = C_bias

    return A_bal, B_bal, C_bal, D_bal, B_bias_bal, C_bias_bal, hsv

def truncate_s_edge(A_bal, B_bal, C_bal, D_bal, B_bias_bal, C_bias_bal, r, mode = 'default_truncation', real_valued=False):
    """
    Truncate the system matrices to the reduced order r.
    Parameters:
    - A, B, C, D: Balanced State-space matrices of the original system. 
    - r: Desired reduced order.
    - mode: Method for computing balancing transformation. Options are 'singular_perturbation' or 'default_truncation'.

    Returns:
    - Ar, Br, Cr, Dr, B_bias_r, Cbias_r: Reduced state-space matrices.
    """
    n = A_bal.shape[0]

    if r  > n:
        raise ValueError("Reduced order r must be less than or equal to the system order.")
    
    if mode == 'default_truncation':
        Ar = A_bal[:r, :r]
        Br = B_bal[:r, :]
        Cr = C_bal[:, :r]
        Dr = D_bal
        B_bias_r = B_bias_bal[:r]
        C_bias_r = C_bias_bal
    elif mode == 'singular_perturbation':
        A11 = A_bal[:r, :r]
        A12 = A_bal[:r:, r:]
        A21 = A_bal[r:, :r]
        A22 = A_bal[r:, r:]

        B1 = B_bal[:r, :]
        B2 = B_bal[r:, :]

        C1 = C_bal[:, :r]
        C2 = C_bal[:, r:]

        B_bias1 = B_bias_bal[:r]
        B_bias2 = B_bias_bal[r:]

        A22_inv = torch.linalg.inv(A22)
        Ar = A11 - A12 @ A22_inv @ A21
        Br = B1 - A12 @ A22_inv @ B2
        Cr = C1 - C2 @ A22_inv @ A21
        if D_bal is not None:
            Dr = D_bal - C2 @ A22_inv @ B2
        else:
            Dr =  - C2 @ A22_inv @ B2

        B_bias_r = B_bias1 - A12 @ A22_inv @ B_bias2
        C_bias_r = C_bias_bal - C2 @ A22_inv @ B_bias2
    else:
        raise ValueError("Invalid mode. Choose either 'singular_perturbation' or 'default_truncation'.")
    
    if real_valued:
        # SSM Framework is complex-valued therefore set the imaginary part to zero if real-valued
        Ar = Ar + 1j * 0 *Ar
        Br = Br + 1j * 0 *Br
        Cr = Cr + 1j * 0 *Cr
        B_bias_r = B_bias_r + 1j * 0 *B_bias_r
        C_bias_r = C_bias_r + 1j * 0 *C_bias_r

    return Ar, Br, Cr, Dr, B_bias_r, C_bias_r

def diagonalize_s_edge_torch(A, B, C, D, B_bias, C_bias):
    """
    Diagonalize the state-space system using PyTorch (CUDA-compatible).

    Parameters:
    - A, B, C, D, B_bias, C_bias: torch.Tensors
      (A must be square; complex dtype supported)

    Returns:
    - Ad_diag, Bd, Cd, Dd, B_bias_d, C_bias_d
    """

    # Ensure tensors are on the same device and dtype
    #device = A.device
    #dtype = A.dtype

    # Eigenvalue decomposition of A
    eigvals, eigvecs = torch.linalg.eig(A)  # eigvecs columns are eigenvectors

    # Transformation matrices
    T = eigvecs
    T_inv = torch.linalg.inv(T)

    # Transform system matrices
    Ad = T_inv @ A @ T          # will be (numerically) diagonal
    Bd = T_inv @ B
    B_bias_d = T_inv @ B_bias
    Cd = C @ T
    C_bias_d = C_bias
    Dd = D

    # Return only diagonal of A (as in the original framework)
    Ad_diag = torch.diagonal(Ad)
    #convert all to complex flaot64
    Ad_diag = Ad_diag.to(torch.complex64)
    Bd = Bd.to(torch.complex64)
    Cd = Cd.to(torch.complex64)
    D = D.to(torch.complex64) if D is not None else None
    B_bias_d = B_bias_d.to(torch.complex64)
    C_bias_d = C_bias_d.to(torch.complex64)

    return Ad_diag, Bd, Cd, D, B_bias_d, C_bias_d 


def get_layer_params(Y, H, O, skip = True, in_out_bias = False):
    if in_out_bias:
        if skip:
            params = 2*Y*H + 2*O*H + Y*O + 4*H + O
        else:
            params = 2*Y*H + 2*O*H + 4*H + O
    else:
        if skip:
            params = 2*Y*H + 2*O*H + Y*O + 2*H #+ O
        else:
            params = 2*Y*H + 2*O*H + 2*H #+ O

    return params



def get_number_of_MACs(in_channels, state_channels, out_channels, complex_output=False, D_matrix=False, trainable_SkipLayer=False):
    # analytical calculation of the number of parameters
    # B Matrix element C @ u element R , bias can be ignored
    B = in_channels*state_channels*2 
    # A matrix element C @ x element C
    A = state_channels*4
    if complex_output:
        # C Matrix element C @ x element C, bias can be ignored, but output is elemet C
        C = state_channels*out_channels*4
    else:
        # C Matrix element C @ x element C, bias can be ignored, but output is elemet R
        C = state_channels*out_channels*2
    if D_matrix:
        # D Matrix element C @ u element R, bias can be ignored
        D = in_channels*out_channels*2
    else:
        D = 0
    # Skip Layer element R
    skip = out_channels
    if trainable_SkipLayer== 'Linear':
        skip = in_channels*out_channels
    elif trainable_SkipLayer == 'Identity':
        skip = out_channels/2  # Idebntity has only add operations, no multiplications so we divide by 2
    else:
        skip = 0
    # now combine based on step scale
    update_macs = (A+B)#/self.step_scale
    #if subgraph_exec:
    #    # if subgraph execution is used, we need to scale the output MACs as the next step scale is used
    #    output_macs = (C+D+skip)/self.next_step_scale
    #else:
        # if no subgraph execution is used, we use the current step scale
    output_macs = (C+D+skip)
    #/self.step_scale
    return update_macs+output_macs


