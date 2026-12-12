"""
Asymptotic-preserving PINN (AP-PINN) for the barotropic Euler equations in the
low Mach number regime, on a 2D periodic domain.

Expansion: (rho, u) = (rho0, u0) + eps^2 (rho2, u2) + O(eps^3).

  (x, y, t) -> network N_theta -> Leray projection          -> u0 (divergence-free)
            -> Poisson solve                                -> p2
            -> equation of state rho2 = p2 / c0^2           -> rho2
            -> Poisson solve for the curl-free part         -> u2_cf
            -> network N_phi -> Leray projection            -> u2_sol

Only N_theta and N_phi are trained. eps does not enter the training; it only
appears when the physical fields are reconstructed, so one trained model can be
evaluated at any eps. Quadratic products are dealiased with the 2/3 rule.
"""

import torch  
import gc
import math
import os
import numpy as np
import h5py
import torch.nn as nn


# =====================================================================
# Parameters and initial conditions
# =====================================================================

class Config:
    """Settings; the defaults are those of the paper (Table 2)."""

    # Domain and grid
    Lx, Ly = 1.0, 1.0       # periodic domain [0, Lx] x [0, Ly]
    N = 32                  # grid points per direction
    T = 10.0                # final time

    # Reference state (constant under periodic boundary conditions)
    rho0 = 1.0
    gamma = 1.4
    kappa = 1.0

    @property
    def p0(self):
        return self.kappa * self.rho0 ** self.gamma

    # Networks
    hidden_dim = 64
    n_layers = 4
    n_fourier_modes = 4     # periodic input features
    hidden_dim_sol = 24     # N_phi is smaller: its vorticity equation is linear
    n_layers_sol = 2

    # Optimiser and loss weights
    lr = 1e-3
    epochs = 8000
    batch_t = 8             # collocation times per epoch
    ic_weight = 10.0        # initial weight; adapted during training
    balance_every = 250     # epochs between weight updates
    balance_alpha = 0.9     # moving-average factor of the weight update
    max_weight = 2000.0     # upper bound of every adaptive weight
    grad_clip_norm = 5.0    # gradient-norm clipping
    converged_loss_threshold = 1e-4  # weights of terms below this value are frozen

    # Time curriculum: the sampled window grows from [0, curriculum_T_start] to
    # [0, T] over the first curriculum_fraction of the epochs (0 disables it).
    curriculum_fraction = 0.5
    curriculum_T_start = None  # None: T/10

    # Causal weighting (Wang, Sankaran, Perdikaris): later times are down-weighted
    # until earlier residuals are small. The parameter grows from 0 to
    # causal_eps_final together with the curriculum.
    causal_eps_final = 1.0

    # Kelvin-Helmholtz double shear layer (shared by the initial condition and
    # the hard-constrained base flow)
    kh_delta = 0.05      # interface thickness
    kh_U_shear = 0.5     # shear velocity
    kh_A_pert = 0.01     # amplitude of the perturbation of v0

    # Reference data: a file path, or a list of (path, times) pairs; None disables
    # the data term.
    imex_data_path = None
    imex_data_times = "all"    # "all" or a tuple of times (single-file case only)
    imex_data_weight = 10.0    # initial weight; adapted during training

    u0_hard_constraint = None  # "kh_base_only": u0 = U(y) e_x + Pi[N_theta]
    problem = None             # "taylor_green" or "kelvin_helmholtz"
    optimise_ic_rho = False    # rho2(0) follows from u0(0), so this term is only logged
    use_mean_u2_residual = True   # mean equation d<u2>/dt = <u0 div u2>, eq. (18)
    hierarchical_training = True  # closure terms train N_phi only, not N_theta
    seed = 0

    device = "cuda" if torch.cuda.is_available() else "cpu"


def initial_condition_taylor_green(x, y, cfg: Config):
    """Taylor-Green vortex, eqs. (33)-(34): u0 = (cos(k0 x) sin(k0 y), -sin(k0 x) cos(k0 y)),
    k0 = 2 pi / Lx, with p2 = -(rho0/4)(cos(2 k0 x) + cos(2 k0 y)) and
    rho2 = p2 / c0^2. Requires a square domain."""
    assert cfg.Lx == cfg.Ly, "This IC assumes a square domain (Lx == Ly)."
    k0 = 2 * math.pi / cfg.Lx
    u = torch.cos(k0 * x) * torch.sin(k0 * y)
    v = -torch.sin(k0 * x) * torch.cos(k0 * y)
    p2_analytic = -(cfg.rho0 / 4.0) * (torch.cos(2 * k0 * x) + torch.cos(2 * k0 * y))
    rho2 = p2_analytic / sound_speed_squared(cfg)
    return u, v, rho2


def initial_condition_kelvin_helmholtz(x, y, cfg: Config):
    """Double shear layer, eq. (36) of the paper: u0 = (U(y), A sin(2 pi x)),
    uniform density (rho2 = 0). Divergence-free, since u depends on y only and
    v on x only."""
    delta = cfg.kh_delta
    U = cfg.kh_U_shear
    A = cfg.kh_A_pert

    u = U * torch.tanh((y - 0.25) / delta) - U * torch.tanh((y - 0.75) / delta) - U
    v = A * torch.sin(2 * math.pi * x)
    rho2 = torch.zeros_like(x)
    return u, v, rho2


def get_initial_condition(cfg):
    """Initial condition selected by cfg.problem (default: Kelvin-Helmholtz)."""
    if cfg.problem == "taylor_green":
        return initial_condition_taylor_green
    if cfg.problem in ("kelvin_helmholtz", None):
        return initial_condition_kelvin_helmholtz
    raise ValueError(f"unknown cfg.problem={cfg.problem!r}")


# =====================================================================
# Networks and spectral operators
# =====================================================================

def sound_speed_squared(cfg: Config) -> float:
    """c0^2 = gamma * p0 / rho0."""
    return cfg.gamma * cfg.p0 / cfg.rho0


class PeriodicFeatures(nn.Module):
    """sin/cos harmonics of x and y, so that the network output is periodic."""

    def __init__(self, Lx, Ly, n_modes):
        super().__init__()
        self.n_modes = n_modes
        kx = 2 * math.pi / Lx
        ky = 2 * math.pi / Ly
        self.register_buffer("kx", torch.tensor(kx))
        self.register_buffer("ky", torch.tensor(ky))

    def forward(self, x, y):
        feats = []
        for m in range(1, self.n_modes + 1):
            feats += [torch.sin(m * self.kx * x), torch.cos(m * self.kx * x),
                      torch.sin(m * self.ky * y), torch.cos(m * self.ky * y)]
        return torch.stack(feats, dim=-1)


class VelocityNet(nn.Module):
    """MLP (x, y, t) -> two raw velocity components; used for N_theta and N_phi."""

    def __init__(self, cfg: Config, hidden_dim=None, n_layers=None):
        super().__init__()
        hidden_dim = cfg.hidden_dim if hidden_dim is None else hidden_dim
        n_layers = cfg.n_layers if n_layers is None else n_layers
        self.periodic = PeriodicFeatures(cfg.Lx, cfg.Ly, cfg.n_fourier_modes)
        self.register_buffer("t_scale", torch.tensor(float(cfg.T)))  # t is scaled to [0, 1]
        in_dim = 4 * cfg.n_fourier_modes + 1  # periodic features + t
        layers = []
        d = in_dim
        for _ in range(n_layers):
            layers += [nn.Linear(d, hidden_dim), nn.Tanh()]
            d = hidden_dim
        layers += [nn.Linear(d, 2)]  # (u_raw, v_raw)
        self.mlp = nn.Sequential(*layers)

    def forward(self, x, y, t):
        feats = self.periodic(x, y)
        t_norm = t / self.t_scale
        t_col = t_norm.expand_as(x).unsqueeze(-1)
        inp = torch.cat([feats, t_col], dim=-1)
        out = self.mlp(inp)
        return out[..., 0], out[..., 1]


class KHBaseFlowOnly(nn.Module):
    """Kelvin-Helmholtz u0 network with the base flow hard-constrained, eq. (37):
    (u, v) = (U(y), 0) + N_theta(x, y, t)."""

    def __init__(self, cfg: Config, hidden_dim=None, n_layers=None):
        super().__init__()
        self.delta = cfg.kh_delta
        self.U_shear = cfg.kh_U_shear
        self.correction = VelocityNet(cfg, hidden_dim=hidden_dim, n_layers=n_layers)

    def forward(self, x, y, t):
        U_base = (self.U_shear * torch.tanh((y - 0.25) / self.delta)
                  - self.U_shear * torch.tanh((y - 0.75) / self.delta) - self.U_shear)
        u_corr, v_corr = self.correction(x, y, t)
        return U_base + u_corr, v_corr


class SpectralGrid:
    """Periodic grid with FFT-based derivatives, Leray projection, Poisson
    solver and 2/3-rule dealiasing."""

    def __init__(self, cfg: Config):
        self.N = cfg.N
        self.device = cfg.device
        x = torch.arange(cfg.N, device=cfg.device, dtype=torch.get_default_dtype()) * (cfg.Lx / cfg.N)
        y = torch.arange(cfg.N, device=cfg.device, dtype=torch.get_default_dtype()) * (cfg.Ly / cfg.N)
        self.x, self.y = torch.meshgrid(x, y, indexing="ij")

        kx = 2 * math.pi * torch.fft.fftfreq(cfg.N, d=cfg.Lx / cfg.N, device=cfg.device)
        ky = 2 * math.pi * torch.fft.fftfreq(cfg.N, d=cfg.Ly / cfg.N, device=cfg.device)

        # First derivatives use wavenumbers with the Nyquist mode set to zero
        # (KX_d, KY_d), so that derivatives of real fields stay real.
        kx_d = kx.clone()
        ky_d = ky.clone()
        if cfg.N % 2 == 0:
            kx_d[cfg.N // 2] = 0.0
            ky_d[cfg.N // 2] = 0.0

        self.KX, self.KY = torch.meshgrid(kx, ky, indexing="ij")
        self.KX_d, self.KY_d = torch.meshgrid(kx_d, ky_d, indexing="ij")
        self.K2 = self.KX ** 2 + self.KY ** 2
        self.K2_safe = self.K2.clone()
        self.K2_safe[0, 0] = 1.0  # avoid division by zero at the mean mode

        # |k|^2 from the Nyquist-zeroed wavenumbers, used by the projection
        self.K2_d = self.KX_d ** 2 + self.KY_d ** 2
        self.K2_d_safe = torch.where(self.K2_d == 0, torch.ones_like(self.K2_d), self.K2_d)

        kx_cut = (2.0 / 3.0) * kx.abs().max()
        ky_cut = (2.0 / 3.0) * ky.abs().max()
        self.dealias_mask = ((self.KX.abs() <= kx_cut) & (self.KY.abs() <= ky_cut)).to(
            dtype=torch.complex64 if self.KX.dtype == torch.float32 else torch.complex128
        )

    def grad(self, f):
        """Spectral gradient (df/dx, df/dy)."""
        f_hat = torch.fft.fft2(f)
        fx = torch.fft.ifft2(1j * self.KX_d * f_hat).real
        fy = torch.fft.ifft2(1j * self.KY_d * f_hat).real
        return fx, fy

    def divergence(self, u, v):
        ux, _ = self.grad(u)
        _, vy = self.grad(v)
        return ux + vy

    def curl(self, u, v):
        """Scalar curl in 2D: dv/dx - du/dy."""
        _, uy = self.grad(u)
        vx, _ = self.grad(v)
        return vx - uy

    def project_divergence_free(self, u, v):
        """Leray projection u_hat - (k . u_hat / |k|^2) k; keeps the mean."""
        u_hat = torch.fft.fft2(u)
        v_hat = torch.fft.fft2(v)
        q = self.KX_d * u_hat + self.KY_d * v_hat
        coeff = q / self.K2_d_safe
        u_hat_proj = u_hat - self.KX_d * coeff
        v_hat_proj = v_hat - self.KY_d * coeff
        u_hat_proj[..., 0, 0] = u_hat[..., 0, 0]
        v_hat_proj[..., 0, 0] = v_hat[..., 0, 0]
        return torch.fft.ifft2(u_hat_proj).real, torch.fft.ifft2(v_hat_proj).real

    def solve_poisson(self, rhs):
        """Solve grad^2 phi = rhs - mean(rhs), with mean(phi) = 0."""
        rhs = rhs - rhs.mean(dim=(-2, -1), keepdim=True)
        rhs_hat = torch.fft.fft2(rhs)
        phi_hat = -rhs_hat / self.K2_safe
        phi_hat[..., 0, 0] = 0.0
        return torch.fft.ifft2(phi_hat).real

    def dealias_product(self, a, b):
        """2/3-rule product: truncate both factors, multiply, truncate again."""
        return self.dealias(self.dealias(a) * self.dealias(b))

    def dealias(self, f):
        """Truncate f to the wavenumbers |k_x|, |k_y| <= (2/3) k_max."""
        f_hat = torch.fft.fft2(f)
        return torch.fft.ifft2(f_hat * self.dealias_mask).real


def time_derivative(f, t):
    """Pointwise df/dt, same shape as f, for one time per batch slice.

    torch.autograd.grad(f.sum(), t) would return the sum over the grid; the
    double vector-Jacobian product below returns the pointwise field and stays
    differentiable with respect to the network parameters.
    """
    w = torch.ones_like(f, requires_grad=True)
    g = torch.autograd.grad(f, t, grad_outputs=w, create_graph=True)[0]
    return torch.autograd.grad(g, w, grad_outputs=torch.ones_like(g), create_graph=True)[0]


# =====================================================================
# Fields of the expansion
# =====================================================================

def compute_p2(grid: SpectralGrid, u, v, cfg: Config):
    """p2 from grad^2 p2 = -rho0 div((u0 . grad) u0), eq. (7)."""
    adv_u, adv_v = advection(grid, u, v)
    rhs = -cfg.rho0 * grid.divergence(adv_u, adv_v)
    return grid.solve_poisson(rhs)


def advection(grid: SpectralGrid, u, v):
    """Dealiased (u . grad) u, shared by the Poisson problem and the momentum residual."""
    ux, uy = grid.grad(u)
    vx, vy = grid.grad(v)
    adv_u = grid.dealias_product(u, ux) + grid.dealias_product(v, uy)
    adv_v = grid.dealias_product(u, vx) + grid.dealias_product(v, vy)
    return adv_u, adv_v


def leading_order_fields(net, grid: SpectralGrid, x, y, t, cfg: Config):
    """u0 = Pi[N_theta] and p2."""
    u_raw, v_raw = net(x, y, t)
    u0, v0 = grid.project_divergence_free(u_raw, v_raw)
    p2 = compute_p2(grid, u0, v0, cfg)
    return u0, v0, p2


def compute_correction_field(grid: SpectralGrid, u0, v0, p2, t, cfg: Config):
    """rho2 = p2 / c0^2 and the curl-free part u2_cf = grad chi of u2, from
    rho0 div u2 = -d(rho2)/dt - div(rho2 u0), eqs. (9)-(11).
    t must require gradients (for d(rho2)/dt)."""
    c0_sq = sound_speed_squared(cfg)
    rho2 = p2 / c0_sq

    drho2_dt = time_derivative(rho2, t)
    flux_div = grid.divergence(grid.dealias_product(rho2, u0), grid.dealias_product(rho2, v0))
    div_u2_target = (-drho2_dt - flux_div) / cfg.rho0

    phi2 = grid.solve_poisson(div_u2_target)
    u2, v2 = grid.grad(phi2)
    return u2, v2, rho2, div_u2_target


def compute_solenoidal_correction(net_sol, grid: SpectralGrid, x, y, t, u0, v0, u2_cf, v2_cf, div_u2_target):
    """u2_sol = Pi[N_phi] and the residual of the vorticity closure, eq. (14):

        d(omega2)/dt + u0 . grad(omega2) + u2 . grad(omega0) + omega0 div(u2) = 0

    Returns (u2_sol, v2_sol, u2, v2, residual), with u2 = u2_cf + u2_sol.
    """
    u2_sol_raw, v2_sol_raw = net_sol(x, y, t)
    u2_sol, v2_sol = grid.project_divergence_free(u2_sol_raw, v2_sol_raw)

    u2 = u2_cf + u2_sol
    v2 = v2_cf + v2_sol

    omega0 = grid.curl(u0, v0)
    omega2 = grid.curl(u2, v2)

    omega2_t = time_derivative(omega2, t)

    omega2_x, omega2_y = grid.grad(omega2)
    omega0_x, omega0_y = grid.grad(omega0)
    dp = grid.dealias_product
    advect_omega2 = dp(u0, omega2_x) + dp(v0, omega2_y)
    advect_omega0_by_u2 = dp(u2, omega0_x) + dp(v2, omega0_y)
    residual = omega2_t + advect_omega2 + advect_omega0_by_u2 + dp(omega0, div_u2_target)
    return u2_sol, v2_sol, u2, v2, residual


def check_density_ic_consistency(grid: SpectralGrid, cfg: Config):
    """Print the difference between rho2(0) = p2(0) / c0^2 implied by u0(0) and
    the rho2 of the initial condition (relative, or absolute if that is zero)."""
    u_ic, v_ic, rho2_ic_analytic = get_initial_condition(cfg)(grid.x, grid.y, cfg)
    u_ic, v_ic = grid.project_divergence_free(u_ic, v_ic)
    p2_implied = compute_p2(grid, u_ic, v_ic, cfg)
    rho2_implied = p2_implied / sound_speed_squared(cfg)

    diff = (rho2_implied - rho2_ic_analytic)
    abs_err = diff.abs().max().item()
    ref_norm = rho2_ic_analytic.norm().item()

    if ref_norm < 1e-8:
        print(f"Initial rho2: max|rho2(u0) - rho2_ic| = {abs_err:.3e} (rho2_ic = 0)")
        return abs_err
    rel_err = diff.norm().item() / ref_norm
    print(f"Initial rho2: relative difference between rho2(u0) and rho2_ic = {rel_err:.3e}")
    return rel_err


def reconstruct_physical_fields(u0, v0, p2, u2, v2, rho2, cfg: Config, eps):
    """u = u0 + eps^2 u2, rho = rho0 + eps^2 rho2, p = p0 + eps^2 p2 (eq. (28)), at any eps.
    u2, v2 is the full correction (curl-free + solenoidal)."""
    u = u0 + eps ** 2 * u2
    v = v0 + eps ** 2 * v2
    rho = cfg.rho0 + eps ** 2 * rho2
    p = cfg.p0 + eps ** 2 * p2
    return u, v, rho, p


# =====================================================================
# Checkpoints
# =====================================================================

def save_checkpoint(net, net_sol, cfg: Config, path: str, history: dict = None, weights: dict = None):
    """Save both networks, the configuration and the loss history (also as
    <path>_loss_history.csv and <path>_lbfgs_history.csv). The final loss
    weights are stored as history["final_weights"]."""
    history_to_save = history
    if weights is not None:
        history_to_save = dict(history) if history is not None else {}
        history_to_save["final_weights"] = weights

    torch.save({
        "net_state_dict": net.state_dict(),
        "net_sol_state_dict": net_sol.state_dict(),
        "cfg": {
            "Lx": cfg.Lx, "Ly": cfg.Ly, "N": cfg.N, "T": cfg.T,
            "rho0": cfg.rho0, "gamma": cfg.gamma, "kappa": cfg.kappa,
            "hidden_dim": cfg.hidden_dim, "n_layers": cfg.n_layers,
            "n_fourier_modes": cfg.n_fourier_modes,
            "hidden_dim_sol": cfg.hidden_dim_sol, "n_layers_sol": cfg.n_layers_sol,
            "u0_hard_constraint": cfg.u0_hard_constraint,
            "problem": cfg.problem,
            "optimise_ic_rho": cfg.optimise_ic_rho,
            "use_mean_u2_residual": cfg.use_mean_u2_residual,
            "hierarchical_training": cfg.hierarchical_training,
            "seed": cfg.seed,
            "epochs": cfg.epochs, "batch_t": cfg.batch_t,
            "kh_delta": cfg.kh_delta, "kh_U_shear": cfg.kh_U_shear, "kh_A_pert": cfg.kh_A_pert,
            "imex_data_path": cfg.imex_data_path,
            "imex_data_times": cfg.imex_data_times,
        },
        "history": history_to_save,
    }, path)
    print(f"Saved checkpoint to {path}")

    if history_to_save is not None:
        csv_path = os.path.splitext(path)[0] + "_loss_history.csv"
        # per-epoch columns only (the L-BFGS log and the weights have other lengths)
        keys = [k for k in history_to_save.keys() if k not in ("lbfgs_log", "final_weights")]
        with open(csv_path, "w") as f:
            f.write(",".join(keys) + "\n")
            for row in zip(*[history_to_save[k] for k in keys]):
                f.write(",".join(str(v) for v in row) + "\n")
        print(f"Saved loss history to {csv_path}")

        if history_to_save.get("lbfgs_log"):
            lbfgs_csv_path = os.path.splitext(path)[0] + "_lbfgs_history.csv"
            lbfgs_keys = list(history_to_save["lbfgs_log"][0].keys())
            with open(lbfgs_csv_path, "w") as f:
                f.write("function_evaluation," + ",".join(lbfgs_keys) + "\n")
                for i, entry in enumerate(history_to_save["lbfgs_log"]):
                    f.write(f"{i}," + ",".join(str(entry[k]) for k in lbfgs_keys) + "\n")
            print(f"Saved L-BFGS loss history to {lbfgs_csv_path}")


def load_checkpoint(path: str, device: str = None):
    """Returns (net, net_sol, grid, cfg, history) from a checkpoint of save_checkpoint."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    saved = ckpt["cfg"]

    cfg = Config()
    for key, val in saved.items():
        setattr(cfg, key, val)
    if device is not None:
        cfg.device = device

    grid = SpectralGrid(cfg)
    net = build_u0_net(cfg).to(cfg.device)
    net_sol = VelocityNet(cfg, hidden_dim=cfg.hidden_dim_sol, n_layers=cfg.n_layers_sol).to(cfg.device)
    net.load_state_dict(ckpt["net_state_dict"])
    net_sol.load_state_dict(ckpt["net_sol_state_dict"])
    net.eval()
    net_sol.eval()
    history = ckpt.get("history", None)
    return net, net_sol, grid, cfg, history


# =====================================================================
# Reference data
# =====================================================================

def _grad_norm(loss, params):
    """L2 norm of d(loss)/d(params), keeping the graph."""
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    sq = sum(g.pow(2).sum() for g in grads if g is not None)
    return torch.sqrt(sq + 1e-12)


def _spectral_downsample(field_np, N_target):
    """Periodic field (N_src, N_src) -> (N_target, N_target) by truncating the
    Fourier transform and then subsampling (free of aliasing)."""
    N_src = field_np.shape[-1]
    assert N_src % N_target == 0, f"N_src={N_src} must be a multiple of N_target={N_target}"
    stride = N_src // N_target
    fhat = np.fft.fft2(field_np)
    kx = np.fft.fftfreq(N_src) * N_src
    KX, KY = np.meshgrid(kx, kx, indexing="ij")
    cutoff = N_target // 2
    mask = (np.abs(KX) <= cutoff) & (np.abs(KY) <= cutoff)
    field_filtered = np.fft.ifft2(fhat * mask).real
    return field_filtered[::stride, ::stride]


def load_imex_reference(path: str, times, N_target: int, device: str):
    """Velocity snapshots of an IMEX reference file (HDF5: fields/{rho, ux, uy, times}).

    times: "all", or a list of times (the nearest stored snapshot is used).
    Returns (actual_times, u_ref, v_ref) on the N_target grid.
    """
    with h5py.File(path, "r") as f:
        src_times = f["fields/times"][:]
        ux_all = f["fields/ux"]
        uy_all = f["fields/uy"]

        if times == "all":
            indices = list(range(len(src_times)))
        else:
            indices = [int(np.argmin(np.abs(src_times - t_req))) for t_req in times]

        actual_times = [float(src_times[i]) for i in indices]
        # .T: the files are written in column-major (Julia) order
        u0_list = [_spectral_downsample(ux_all[i].T, N_target) for i in indices]
        v0_list = [_spectral_downsample(uy_all[i].T, N_target) for i in indices]

    to_t = lambda arr: torch.tensor(np.stack(arr), dtype=torch.get_default_dtype(), device=device)
    if times == "all":
        print(f"Loaded IMEX reference from {path}: using all {len(actual_times)} saved snapshots "
              f"(t={actual_times[0]:.3f} to {actual_times[-1]:.3f})")
    else:
        print(f"Loaded IMEX reference from {path}: requested times {list(times)}, "
              f"actual (nearest) times {[round(t, 3) for t in actual_times]}")
    return actual_times, to_t(u0_list), to_t(v0_list)


def load_imex_reference_multi(sources, N_target: int, device: str):
    """Snapshots from several reference files, sources = [(path, times), ...].
    Returns the data batch (t, x, y, u_ref, v_ref) used by compute_losses.
    The reference at eps differs from u0 by O(eps^2)."""
    all_times, all_u0, all_v0 = [], [], []
    for path, times in sources:
        actual_times, u0_ref, v0_ref = load_imex_reference(path, times, N_target, device)
        all_times.extend(actual_times)
        all_u0.append(u0_ref)
        all_v0.append(v0_ref)

    u0_ref = torch.cat(all_u0, dim=0)
    v0_ref = torch.cat(all_v0, dim=0)
    n_total = len(all_times)

    grid_cfg = Config()
    grid_cfg.N, grid_cfg.device = N_target, device
    grid = SpectralGrid(grid_cfg)
    t_data = torch.tensor(all_times, device=device, dtype=torch.get_default_dtype())
    t_data = t_data.view(n_total, 1, 1).requires_grad_(True)
    x_data = grid.x.unsqueeze(0).expand(n_total, -1, -1)
    y_data = grid.y.unsqueeze(0).expand(n_total, -1, -1)
    return t_data, x_data, y_data, u0_ref, v0_ref


def _build_data_batch(imex_data_path, imex_data_times, N_target, device):
    """Data batch from one file (a path) or several ((path, times) pairs);
    None if imex_data_path is None."""
    if imex_data_path is None:
        return None
    if isinstance(imex_data_path, str):
        imex_data_path = [(imex_data_path, imex_data_times)]
    return load_imex_reference_multi(imex_data_path, N_target, device)


# =====================================================================
# Losses and training
# =====================================================================

def build_u0_net(cfg: Config):
    """N_theta: KHBaseFlowOnly if cfg.u0_hard_constraint == "kh_base_only",
    otherwise VelocityNet."""
    if cfg.u0_hard_constraint == "kh_base_only":
        return KHBaseFlowOnly(cfg)
    return VelocityNet(cfg)


def _frozen(net):
    """Same forward map as `net`, with its parameters detached (no gradient
    to them); inputs such as t keep their graph."""
    params = {k: v.detach() for k, v in net.named_parameters()}
    params.update(dict(net.named_buffers()))
    return lambda x, y, t: torch.func.functional_call(net, params, (x, y, t))


def _physics_terms(cfg):
    """Auxiliary physics terms in the optimised objective (besides 'pde')."""
    names = ["ic", "vort", "ic2"]
    if cfg.use_mean_u2_residual:
        names.append("mean2")
    if cfg.optimise_ic_rho:
        names.append("ic_rho")
    return names


def compute_losses(net, net_sol, grid, cfg, t, x, y, u_ic, v_ic, rho2_ic, c0_sq,
                   causal_eps=0.0, data_batch=None):
    """All loss terms {name: scalar} for one batch of collocation times.

    pde: momentum residual of u0; vort: vorticity closure; mean2: mean equation;
    ic, ic2, ic_rho: initial conditions of u0, u2_sol, rho2; data: reference data
    (if data_batch = (t, x, y, u_ref, v_ref) is given).
    """
    u0, v0, p2 = leading_order_fields(net, grid, x, y, t, cfg)
    # Hierarchical training: the closure terms see u0 with the parameters of
    # N_theta detached, so they train N_phi only (Section 3.3).
    if cfg.hierarchical_training:
        u0c, v0c, p2c = leading_order_fields(_frozen(net), grid, x, y, t, cfg)
    else:
        u0c, v0c, p2c = u0, v0, p2
    u2_cf, v2_cf, rho2, div_u2_target = compute_correction_field(grid, u0c, v0c, p2c, t, cfg)
    u2_sol, v2_sol, u2, v2, vort_residual = compute_solenoidal_correction(
        net_sol, grid, x, y, t, u0c, v0c, u2_cf, v2_cf, div_u2_target
    )

    u0_t = time_derivative(u0, t)
    v0_t = time_derivative(v0, t)

    adv_u, adv_v = advection(grid, u0, v0)
    px, py = grid.grad(p2)
    res_u = u0_t + adv_u + px / cfg.rho0
    res_v = v0_t + adv_v + py / cfg.rho0

    # residuals per collocation time, for the causal weights
    res_pde_per_t = (res_u ** 2 + res_v ** 2).mean(dim=(-2, -1))
    res_vort_per_t = (vort_residual ** 2).mean(dim=(-2, -1))

    with torch.no_grad():
        cum_res = torch.cumsum(res_pde_per_t, dim=0) - res_pde_per_t
        causal_w = torch.exp(-causal_eps * cum_res)

    losses = {
        "pde": (causal_w * res_pde_per_t).sum() / (causal_w.sum() + 1e-12),
        "vort": (causal_w * res_vort_per_t).sum() / (causal_w.sum() + 1e-12),
    }
    # Mean equation (18): d<u2>/dt = <u0 div u2>. Only u2_sol has a mean
    # (u2_cf = grad chi has none), and the vorticity residual cannot see it.
    mu = u2_sol.mean(dim=(-2, -1), keepdim=True)
    mv = v2_sol.mean(dim=(-2, -1), keepdim=True)
    r_mu = time_derivative(mu, t) - (u0c * div_u2_target).mean(dim=(-2, -1), keepdim=True)
    r_mv = time_derivative(mv, t) - (v0c * div_u2_target).mean(dim=(-2, -1), keepdim=True)
    res_mean_per_t = (r_mu ** 2 + r_mv ** 2).reshape(-1)
    losses["mean2"] = (causal_w * res_mean_per_t).sum() / (causal_w.sum() + 1e-12)

    u0_ic_pred, v0_ic_pred = net(grid.x, grid.y, torch.zeros((), device=cfg.device))
    u0_ic_pred, v0_ic_pred = grid.project_divergence_free(u0_ic_pred, v0_ic_pred)
    losses["ic"] = ((u0_ic_pred - u_ic) ** 2 + (v0_ic_pred - v_ic) ** 2).mean()

    p2_ic_pred = compute_p2(grid, u0_ic_pred, v0_ic_pred, cfg)
    rho2_ic_pred = p2_ic_pred / c0_sq
    losses["ic_rho"] = ((rho2_ic_pred - rho2_ic) ** 2).mean()

    # u2_sol(x, 0) = 0
    u2_sol_ic_raw, v2_sol_ic_raw = net_sol(grid.x, grid.y, torch.zeros((), device=cfg.device))
    u2_sol_ic, v2_sol_ic = grid.project_divergence_free(u2_sol_ic_raw, v2_sol_ic_raw)
    losses["ic2"] = (u2_sol_ic ** 2 + v2_sol_ic ** 2).mean()

    if data_batch is not None:
        t_data, x_data, y_data, u0_ref, v0_ref = data_batch
        u0_data, v0_data, _ = leading_order_fields(net, grid, x_data, y_data, t_data, cfg)
        losses["data"] = ((u0_data - u0_ref) ** 2 + (v0_data - v0_ref) ** 2).mean()

    return losses


def _sample_stratified_times(cfg, current_T):
    """One random time in each of batch_t equal bins of [0, current_T], in order."""
    bin_width = current_T / cfg.batch_t
    bin_starts = torch.arange(cfg.batch_t, device=cfg.device, dtype=torch.get_default_dtype()) * bin_width
    t_flat = bin_starts + torch.rand(cfg.batch_t, device=cfg.device) * bin_width
    return t_flat.view(cfg.batch_t, 1, 1).requires_grad_(True)


def train(cfg: Config, net=None, net_sol=None, start_epoch=0, history=None, use_pde_losses=True):
    """Adam training with time curriculum, causal weighting and adaptive loss weights.

    net, net_sol, start_epoch, history: resume a previous run (cfg.epochs is then
    the number of additional epochs).
    use_pde_losses=False: train on the data term alone (the residuals are still
    logged); requires cfg.imex_data_path.

    Returns (net, net_sol, grid, history, weights). See finetune_lbfgs for the
    second phase.
    """
    torch.manual_seed(cfg.seed)
    grid = SpectralGrid(cfg)
    check_density_ic_consistency(grid, cfg)

    if net is None:
        net = build_u0_net(cfg).to(cfg.device)
    if net_sol is None:
        net_sol = VelocityNet(cfg, hidden_dim=cfg.hidden_dim_sol, n_layers=cfg.n_layers_sol).to(cfg.device)
    all_params = list(net.parameters())
    if use_pde_losses:
        all_params += list(net_sol.parameters())
    opt = torch.optim.Adam(all_params, lr=cfg.lr)

    u_ic, v_ic, rho2_ic = get_initial_condition(cfg)(grid.x, grid.y, cfg)
    u_ic, v_ic = grid.project_divergence_free(u_ic, v_ic)
    c0_sq = sound_speed_squared(cfg)

    use_data_loss = cfg.imex_data_path is not None
    if not use_pde_losses and not use_data_loss:
        raise ValueError("use_pde_losses=False requires cfg.imex_data_path")
    data_batch = _build_data_batch(cfg.imex_data_path, cfg.imex_data_times, cfg.N, cfg.device)
    print(f"Data term: {'on' if use_data_loss else 'off'}; "
          f"physics terms: {'on' if use_pde_losses else 'off (logged only)'}")

    # log_names: terms recorded in the history; optim_names: terms in the objective
    log_names = ["ic", "vort", "mean2", "ic2", "ic_rho"] + (["data"] if use_data_loss else [])
    optim_names = (_physics_terms(cfg) + (["data"] if use_data_loss else [])) if use_pde_losses \
        else (["data"] if use_data_loss else [])
    weights = {name: (cfg.imex_data_weight if name == "data" else cfg.ic_weight) for name in log_names}

    if history is None:
        history = {"epoch": [], "pde": [], "current_T": [], "causal_eps": []}
        for name in log_names:
            history[name] = []
            history["w_" + name] = []

    T_start = cfg.T / 10.0 if cfg.curriculum_T_start is None else cfg.curriculum_T_start
    ramp_epochs = int(cfg.curriculum_fraction * cfg.epochs)

    for epoch in range(cfg.epochs):
        eff_epoch = epoch + start_epoch
        opt.zero_grad()

        # time curriculum and causal parameter
        if ramp_epochs > 0 and eff_epoch < ramp_epochs:
            frac = eff_epoch / ramp_epochs
            current_T = T_start + (cfg.T - T_start) * frac
            causal_eps = cfg.causal_eps_final * frac
        else:
            current_T = cfg.T
            causal_eps = cfg.causal_eps_final

        t = _sample_stratified_times(cfg, current_T)
        x = grid.x.unsqueeze(0).expand(cfg.batch_t, -1, -1)
        y = grid.y.unsqueeze(0).expand(cfg.batch_t, -1, -1)

        losses = compute_losses(net, net_sol, grid, cfg, t, x, y, u_ic, v_ic, rho2_ic, c0_sq,
                                causal_eps=causal_eps, data_batch=data_batch)

        # adaptive weights: ratio of gradient norms, relative to the momentum residual
        if use_pde_losses and eff_epoch % cfg.balance_every == 0:
            norm_pde = _grad_norm(losses["pde"], all_params)
            for name in optim_names:
                if losses[name].item() < cfg.converged_loss_threshold:
                    continue  # converged terms keep their weight
                norm_term = _grad_norm(losses[name], all_params)
                lambda_hat = (norm_pde / (norm_term + 1e-8)).item()
                new_w = cfg.balance_alpha * weights[name] + (1 - cfg.balance_alpha) * lambda_hat
                weights[name] = min(new_w, cfg.max_weight)

        if use_pde_losses:
            loss = losses["pde"] + sum(weights[name] * losses[name] for name in optim_names)
        else:
            loss = sum(weights[name] * losses[name] for name in optim_names)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(all_params, cfg.grad_clip_norm)
        opt.step()

        history["epoch"].append(eff_epoch)
        history["pde"].append(losses["pde"].item())
        history["current_T"].append(current_T)
        history["causal_eps"].append(causal_eps)
        for name in log_names:
            history[name].append(losses[name].item())
            history["w_" + name].append(weights[name])

        if eff_epoch % 100 == 0:
            parts = [f"epoch {eff_epoch:5d}", f"T={current_T:6.3f}", f"eps_causal={causal_eps:5.3f}",
                    f"pde {losses['pde'].item():.3e}"]
            parts += [f"{name} {losses[name].item():.3e}" for name in log_names]
            parts.append("|")
            parts += [f"w_{name} {weights[name]:.1e}" for name in optim_names]
            print("  ".join(parts))

        # free the reference cycles of the create_graph=True graphs
        if epoch % 50 == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return net, net_sol, grid, history, weights


def finetune_lbfgs(net, net_sol, grid, cfg, weights=None, n_collocation=16,
                   max_iter=500, history_size=20, history=None,
                   imex_data_path=None, imex_data_times="all", use_pde_losses=True):
    """L-BFGS phase after train(), on one fixed batch of n_collocation random
    times in [0, T], with fixed loss weights (default: cfg values) and no
    curriculum or causal weighting. The data term is included if
    imex_data_path is given. use_pde_losses as in train().
    """
    all_params = list(net.parameters())
    if use_pde_losses:
        all_params += list(net_sol.parameters())
    opt = torch.optim.LBFGS(all_params, lr=1.0, max_iter=max_iter,
                            history_size=history_size, line_search_fn="strong_wolfe")

    u_ic, v_ic, rho2_ic = get_initial_condition(cfg)(grid.x, grid.y, cfg)
    u_ic, v_ic = grid.project_divergence_free(u_ic, v_ic)
    c0_sq = sound_speed_squared(cfg)

    t_fixed = (torch.rand(n_collocation, 1, 1, device=cfg.device) * cfg.T).requires_grad_(True)
    x_fixed = grid.x.unsqueeze(0).expand(n_collocation, -1, -1)
    y_fixed = grid.y.unsqueeze(0).expand(n_collocation, -1, -1)

    data_batch = None
    log_names = ["ic", "vort", "mean2", "ic2", "ic_rho"]
    if imex_data_path is not None:
        data_batch = _build_data_batch(imex_data_path, imex_data_times, cfg.N, cfg.device)
        log_names = log_names + ["data"]

    if not use_pde_losses and data_batch is None:
        raise ValueError("use_pde_losses=False requires imex_data_path")
    optim_names = (_physics_terms(cfg) + (["data"] if data_batch is not None else [])) \
        if use_pde_losses else ["data"]

    # missing weights (or all, if none are given) take the cfg defaults
    weights = {} if weights is None else weights
    for name in log_names:
        weights.setdefault(name, cfg.imex_data_weight if name == "data" else cfg.ic_weight)
    print(f"L-BFGS loss weights: {weights}")

    iteration_log = []

    def closure():
        opt.zero_grad()
        losses = compute_losses(net, net_sol, grid, cfg, t_fixed, x_fixed, y_fixed,
                                u_ic, v_ic, rho2_ic, c0_sq, causal_eps=0.0, data_batch=data_batch)
        if use_pde_losses:
            loss = losses["pde"] + sum(weights[name] * losses[name] for name in optim_names)
        else:
            loss = sum(weights[name] * losses[name] for name in optim_names)
        loss.backward()
        iteration_log.append({name: losses[name].item() for name in ["pde"] + log_names})
        return loss

    print(f"L-BFGS: {n_collocation} fixed collocation times, at most {max_iter} iterations")
    opt.step(closure)
    print(f"L-BFGS finished: {len(iteration_log)} function evaluations. "
          f"Final: {', '.join(f'{k}={v:.3e}' for k, v in iteration_log[-1].items())}")

    if history is not None:
        history.setdefault("lbfgs_log", [])
        history["lbfgs_log"].extend(iteration_log)

    return net, net_sol, history

