"""
Vanilla PINNs V1-V3 (training) and the float64 evaluation of all methods.

The vanilla PINNs use the same network, grid, dealiasing, time derivative and
training schedule (Adam + L-BFGS) as the AP-PINN of low_mach_ap_pinn.py.

Formulations (--formulation):
  compressible         V1: outputs (rho, u, v); compressible Euler equations at eps
  compressible_scaled  V3: outputs (r, u, v) with rho = rho0 + eps^2 r
  incompressible_soft  V2: outputs (u, v, p2); incompressible Euler equations,
                       divergence imposed by a penalty; rho = rho0 + eps^2 p2 / c0^2
V1 and V3 are trained once per eps; V2 and the AP-PINN once for all eps.

Usage:
  python vanilla_pinn_baseline.py train --case tg --formulation compressible --eps 0.01 --out results_tg
  python vanilla_pinn_baseline.py eval --checkpoint results_tg/tg_compressible_eps0p01_s0.pt --csv tg.csv
  python vanilla_pinn_baseline.py eval --ap --case kh --checkpoint results_kh/kh_physics_data_s0.pt \
      --eps 0.001 --reference data/IMEXdata_0p001.h5 --csv kh.csv

CSV columns: relative L2 / Linf errors of u and rho2 (against the exact
Taylor-Green solution, or the reference given by --reference), max|div u|/eps^2,
and the RMS residuals of the compressible equations (Proposition 2).
"""

import torch  
import argparse
import csv
import gc
import os
import time

import h5py
import numpy as np
import torch.nn as nn

import low_mach_ap_pinn as m


# ---------------------------------------------------------------------
# Network: identical feature map / MLP to m.VelocityNet, with n_out outputs
# ---------------------------------------------------------------------

class FieldNet(nn.Module):
    def __init__(self, cfg, n_out, hidden_dim=None, n_layers=None):
        super().__init__()
        hidden_dim = cfg.hidden_dim if hidden_dim is None else hidden_dim
        n_layers = cfg.n_layers if n_layers is None else n_layers
        self.periodic = m.PeriodicFeatures(cfg.Lx, cfg.Ly, cfg.n_fourier_modes)
        self.register_buffer("t_scale", torch.tensor(float(cfg.T)))
        layers, d = [], 4 * cfg.n_fourier_modes + 1
        for _ in range(n_layers):
            layers += [nn.Linear(d, hidden_dim), nn.Tanh()]
            d = hidden_dim
        layers += [nn.Linear(d, n_out)]
        self.mlp = nn.Sequential(*layers)
        self.n_out = n_out

    def forward(self, x, y, t):
        feats = self.periodic(x, y)
        t_col = (t / self.t_scale).expand_as(x).unsqueeze(-1)
        out = self.mlp(torch.cat([feats, t_col], dim=-1))
        return tuple(out[..., i] for i in range(self.n_out))


def n_params(*nets):
    return sum(p.numel() for net in nets for p in net.parameters())


# ---------------------------------------------------------------------
# Initial data
# ---------------------------------------------------------------------

def prepared_initial_data(grid, cfg, case):
    """Initial data (u0, v0, rho2, u2cf, v2cf) on the grid.

    tg: prepared data, (C1)-(C3) of the paper (d_t rho2 = 0, the flow is steady).
    kh: uniform initial density, as in the reference solutions (u2cf = 0).
    """
    if case == "tg":
        u, v, rho2 = m.initial_condition_taylor_green(grid.x, grid.y, cfg)
        u, v = grid.project_divergence_free(u, v)
        rhs = -(grid.divergence(rho2 * u, rho2 * v)) / cfg.rho0      # (C3) with d_t rho2 = 0
        chi = grid.solve_poisson(rhs)
        u2cf, v2cf = grid.grad(chi)
        return u, v, rho2, u2cf, v2cf
    if case == "kh":
        u, v, rho2 = m.initial_condition_kelvin_helmholtz(grid.x, grid.y, cfg)
        u, v = grid.project_divergence_free(u, v)
        z = torch.zeros_like(u)
        return u, v, rho2, z, z
    raise ValueError(case)


# ---------------------------------------------------------------------
# Residuals
# ---------------------------------------------------------------------

def pressure(rho, cfg):
    return cfg.kappa * torch.clamp(rho, min=1e-6) ** cfg.gamma


def compressible_residuals(grid, cfg, rho, u, v, t, eps):
    """Residuals of the compressible barotropic Euler equations:
         R_m = d_t rho + div(rho u)
         R_q = d_t(rho u) + div(rho u (x) u) + grad p(rho) / eps^2
    Products with rho' = rho - rho0 are dealiased (2/3 rule), as in Proposition 2."""
    dp = grid.dealias_product
    rp = rho - cfg.rho0
    mx = cfg.rho0 * u + dp(rp, u)
    my = cfg.rho0 * v + dp(rp, v)
    R_m = m.time_derivative(rho, t) + grid.divergence(mx, my)
    px, py = grid.grad(pressure(rho, cfg))
    Rqx = m.time_derivative(mx, t) + grid.divergence(dp(mx, u), dp(mx, v)) + px / eps ** 2
    Rqy = m.time_derivative(my, t) + grid.divergence(dp(my, u), dp(my, v)) + py / eps ** 2
    return R_m, Rqx, Rqy


def incompressible_residuals(grid, cfg, u, v, p2, t):
    adv_u, adv_v = m.advection(grid, u, v)      # same dealiased advection as the AP-PINN
    px, py = grid.grad(p2)
    Ru = m.time_derivative(u, t) + adv_u + px / cfg.rho0
    Rv = m.time_derivative(v, t) + adv_v + py / cfg.rho0
    Rdiv = grid.divergence(u, v)
    return Ru, Rv, Rdiv


def fields(net, formulation, grid, cfg, x, y, t, eps):
    """Network outputs -> (rho, u, v, extra) in physical variables."""
    a, u, v = net(x, y, t)
    if formulation == "compressible":
        rho = cfg.rho0 + a
    elif formulation == "compressible_scaled":
        rho = cfg.rho0 + eps ** 2 * a
    elif formulation == "incompressible_soft":
        rho = cfg.rho0 + eps ** 2 * a / m.sound_speed_squared(cfg)   # a = p2
    else:
        raise ValueError(formulation)
    return rho, u, v, a


def compute_losses(net, formulation, grid, cfg, t, eps, ic, causal_eps=0.0, data=None):
    B = t.shape[0]
    x = grid.x.unsqueeze(0).expand(B, -1, -1)
    y = grid.y.unsqueeze(0).expand(B, -1, -1)
    rho, u, v, a = fields(net, formulation, grid, cfg, x, y, t, eps)

    if formulation == "incompressible_soft":
        Ru, Rv, Rdiv = incompressible_residuals(grid, cfg, u, v, a, t)
        main_per_t = (Ru ** 2 + Rv ** 2).mean(dim=(-2, -1))
        aux_per_t = {"div": (Rdiv ** 2).mean(dim=(-2, -1))}
    else:
        R_m, Rqx, Rqy = compressible_residuals(grid, cfg, rho, u, v, t, eps)
        main_per_t = (Rqx ** 2 + Rqy ** 2).mean(dim=(-2, -1))
        aux_per_t = {"mass": (R_m ** 2).mean(dim=(-2, -1))}

    with torch.no_grad():
        cum = torch.cumsum(main_per_t, dim=0) - main_per_t
        cw = torch.exp(-causal_eps * cum)
    norm = cw.sum() + 1e-12
    losses = {"pde": (cw * main_per_t).sum() / norm}
    for k, val in aux_per_t.items():
        losses[k] = (cw * val).sum() / norm

    # initial condition at t = 0, prepared data (u0 + eps^2 u2cf, rho0 + eps^2 rho2)
    u_ic, v_ic, rho2_ic, u2cf_ic, v2cf_ic = ic
    t0 = torch.zeros((), device=cfg.device)
    rho0_p, u0_p, v0_p, a0_p = fields(net, formulation, grid, cfg, grid.x, grid.y, t0, eps)
    if formulation == "incompressible_soft":
        # p2 is determined by u, so it has no initial condition of its own
        losses["ic"] = ((u0_p - u_ic) ** 2 + (v0_p - v_ic) ** 2).mean()
    else:
        losses["ic"] = ((u0_p - (u_ic + eps ** 2 * u2cf_ic)) ** 2
                        + (v0_p - (v_ic + eps ** 2 * v2cf_ic)) ** 2).mean()
        if formulation == "compressible":       # naive: compare densities directly
            losses["ic_rho"] = ((rho0_p - (cfg.rho0 + eps ** 2 * rho2_ic)) ** 2).mean()
        else:                                   # scaled: compare r = (rho - rho0)/eps^2
            losses["ic_rho"] = ((a0_p - rho2_ic) ** 2).mean()
    if data is not None:
        t_d, x_d, y_d, u_ref, v_ref = data
        _, u_d, v_d, _ = fields(net, formulation, grid, cfg, x_d, y_d, t_d, eps)
        losses["data"] = ((u_d - u_ref) ** 2 + (v_d - v_ref) ** 2).mean()
    return losses


def parse_data_sources(specs, data_dir="."):
    """['IMEXdata_0p1.h5@0,2,4,6', ...] -> [(path, [0.,2.,4.,6.]), ...]"""
    out = []
    for sp in specs or []:
        path, times = sp.split("@")
        out.append((os.path.join(data_dir, path), [float(x) for x in times.split(",")]))
    return out


# ---------------------------------------------------------------------
# Training (mirrors m.train / m.finetune_lbfgs)
# ---------------------------------------------------------------------

def make_cfg(args):
    cfg = m.Config()
    cfg.N, cfg.T = args.N, args.T
    cfg.hidden_dim, cfg.n_layers, cfg.n_fourier_modes = args.hidden_dim, args.n_layers, args.n_fourier_modes
    cfg.epochs, cfg.batch_t, cfg.lr = args.epochs, args.batch_t, args.lr
    cfg.balance_every = args.balance_every
    cfg.curriculum_fraction = args.curriculum_fraction
    cfg.causal_eps_final = args.causal_eps_final
    if args.device:
        cfg.device = args.device
    return cfg


def train(args):
    if args.double:
        torch.set_default_dtype(torch.float64)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cfg = make_cfg(args)
    grid = m.SpectralGrid(cfg)
    eps = args.eps if args.formulation != "incompressible_soft" else 0.0
    ic = prepared_initial_data(grid, cfg, args.case)
    sources = parse_data_sources(args.data, args.data_dir)
    data = m.load_imex_reference_multi(sources, cfg.N, cfg.device) if sources else None
    net = FieldNet(cfg, n_out=3).to(cfg.device)
    params = list(net.parameters())
    opt = torch.optim.Adam(params, lr=cfg.lr)

    if args.formulation == "incompressible_soft":
        names = ["div", "ic"]
    else:
        names = ["mass", "ic", "ic_rho"]
    if data is not None:
        names.append("data")
    weights = {k: (cfg.imex_data_weight if k == "data" else cfg.ic_weight) for k in names}
    hist = {"epoch": [], "pde": [], **{k: [] for k in names}, **{"w_" + k: [] for k in names}}

    T_start = cfg.T / 10.0 if cfg.curriculum_T_start is None else cfg.curriculum_T_start
    ramp = int(cfg.curriculum_fraction * cfg.epochs)
    t_wall = time.time()
    for epoch in range(cfg.epochs):
        opt.zero_grad()
        if ramp > 0 and epoch < ramp:
            frac = epoch / ramp
            cur_T, ceps = T_start + (cfg.T - T_start) * frac, cfg.causal_eps_final * frac
        else:
            cur_T, ceps = cfg.T, cfg.causal_eps_final
        t = m._sample_stratified_times(cfg, cur_T)
        L = compute_losses(net, args.formulation, grid, cfg, t, eps if eps > 0 else 1.0, ic, ceps, data)

        if epoch % cfg.balance_every == 0:
            g_pde = m._grad_norm(L["pde"], params)
            for k in names:
                if L[k].item() < cfg.converged_loss_threshold:
                    continue
                lam = (g_pde / (m._grad_norm(L[k], params) + 1e-8)).item()
                weights[k] = min(cfg.balance_alpha * weights[k] + (1 - cfg.balance_alpha) * lam,
                                 cfg.max_weight)
        loss = L["pde"] + sum(weights[k] * L[k] for k in names)
        if not torch.isfinite(loss):
            print(f"epoch {epoch}: non-finite loss, Adam phase stopped")
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip_norm)
        opt.step()

        hist["epoch"].append(epoch)
        hist["pde"].append(L["pde"].item())
        for k in names:
            hist[k].append(L[k].item())
            hist["w_" + k].append(weights[k])
        if epoch % 100 == 0:
            print(f"epoch {epoch:5d} T={cur_T:6.3f} " + " ".join(f"{k} {L[k].item():.3e}" for k in ["pde"] + names))
        if epoch % 50 == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    t_adam = time.time() - t_wall

    # L-BFGS on one fixed collocation batch, frozen weights, no causal weighting
    lbfgs_log = []
    if args.lbfgs_iters > 0:
        t_fix = (torch.rand(args.lbfgs_collocation, 1, 1, device=cfg.device) * cfg.T).sort(dim=0)[0].requires_grad_(True)
        lopt = torch.optim.LBFGS(params, lr=1.0, max_iter=args.lbfgs_iters, history_size=20,
                                 line_search_fn="strong_wolfe")

        def closure():
            lopt.zero_grad()
            Lc = compute_losses(net, args.formulation, grid, cfg, t_fix, eps if eps > 0 else 1.0, ic, 0.0, data)
            tot = Lc["pde"] + sum(weights[k] * Lc[k] for k in names)
            tot.backward()
            lbfgs_log.append({k: Lc[k].item() for k in ["pde"] + names})
            return tot
        try:
            lopt.step(closure)
        except RuntimeError as e:
            print(f"L-BFGS stopped: {e}")
    t_total = time.time() - t_wall

    os.makedirs(args.out, exist_ok=True)
    tag = (f"{args.case}_{args.formulation}" + (f"_eps{eps_tag(args.eps)}" if eps > 0 else "")
           + ("_data" if data is not None else "") + f"_s{args.seed}")
    path = os.path.join(args.out, tag + ".pt")
    torch.save({"state_dict": net.state_dict(), "formulation": args.formulation, "case": args.case,
                "eps_train": eps, "seed": args.seed, "args": vars(args), "data_sources": sources,
                "cfg": {k: getattr(cfg, k) for k in ["Lx", "Ly", "N", "T", "rho0", "gamma", "kappa",
                                                      "hidden_dim", "n_layers", "n_fourier_modes"]},
                "history": hist, "lbfgs_log": lbfgs_log, "weights": weights,
                "time_adam_s": t_adam, "time_total_s": t_total, "n_params": n_params(net)}, path)
    print(f"saved {path}  (params {n_params(net)}, wall {t_total:.0f}s)")
    return path


def eps_tag(x):
    """0.01 -> '0p01' (used in file names)."""
    return f"{x:g}".replace(".", "p")


# ---------------------------------------------------------------------
# Evaluation (same metrics for vanilla and AP-PINN checkpoints)
# ---------------------------------------------------------------------

def _nearest_time(path, t_query):
    with h5py.File(path, "r") as f:
        times = f["fields/times"][:]
    return float(times[int(np.argmin(np.abs(times - t_query)))])


def load_reference(path, t_query, N_target):
    """(t, u, v, rho) of the reference snapshot nearest t_query, on the N_target grid."""
    with h5py.File(path, "r") as f:
        times = f["fields/times"][:]
        i = int(np.argmin(np.abs(times - t_query)))
        u = m._spectral_downsample(f["fields/ux"][i].T, N_target)
        v = m._spectral_downsample(f["fields/uy"][i].T, N_target)
        r = m._spectral_downsample(f["fields/rho"][i].T, N_target)
    return float(times[i]), u, v, r


def rel_l2(a, b):
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-300))


def rel_linf(a, b):
    return float(np.abs(a - b).max() / (np.abs(b).max() + 1e-300))


def eval_fields_vanilla(ckpt, eps, t_val, device):
    cfg = m.Config()
    for k, val in ckpt["cfg"].items():
        setattr(cfg, k, val)
    cfg.device = device
    grid = m.SpectralGrid(cfg)
    net = FieldNet(cfg, n_out=3).to(device)
    net.load_state_dict(ckpt["state_dict"])
    net, grid = _to_double(net, grid)
    t = torch.tensor(float(t_val), dtype=torch.float64, device=device).requires_grad_(True)
    f = ckpt["formulation"]
    e = eps if f == "incompressible_soft" else ckpt["eps_train"]
    rho, u, v, a = fields(net, f, grid, cfg, grid.x, grid.y, t, e)
    div = grid.divergence(u, v)
    R_m, Rqx, Rqy = compressible_residuals(grid, cfg, rho, u, v, t, e)
    return cfg, grid, rho, u, v, div, R_m, Rqx, Rqy


def eval_fields_ap(path, case, eps, t_val, device, eval_N=None):
    net, net_sol, grid, cfg, _ = m.load_checkpoint(path, device=device)
    cfg.problem = "taylor_green" if case == "tg" else "kelvin_helmholtz"
    if eval_N:  # evaluate on another grid (sensitivity study)
        cfg.N = eval_N
    net, grid = _to_double(net, grid, N=eval_N)
    net_sol = net_sol.double()
    t = torch.tensor(float(t_val), dtype=torch.float64, device=device).requires_grad_(True)
    u0, v0, p2 = m.leading_order_fields(net, grid, grid.x, grid.y, t, cfg)
    u2cf, v2cf, rho2, divt = m.compute_correction_field(grid, u0, v0, p2, t, cfg)
    _, _, u2, v2, _ = m.compute_solenoidal_correction(net_sol, grid, grid.x, grid.y, t, u0, v0, u2cf, v2cf, divt)
    u, v, rho, _ = m.reconstruct_physical_fields(u0, v0, p2, u2, v2, rho2, cfg, eps)
    # div(u0) + eps^2 div(u2), term by term
    div = grid.divergence(u0, v0) + eps ** 2 * grid.divergence(u2, v2)
    R_m, Rqx, Rqy = compressible_residuals(grid, cfg, rho, u, v, t, eps)
    return cfg, grid, rho, u, v, div, R_m, Rqx, Rqy


def _to_double(net, grid, N=None):
    """float64 network and a grid built in float64 (casting a float32 grid would
    keep float32 rounding in the wavenumbers)."""
    net = net.double()
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        cfg = m.Config()
        cfg.N, cfg.Lx, cfg.Ly, cfg.device = (N or grid.N), 1.0, 1.0, grid.device
        g64 = m.SpectralGrid(cfg)
    finally:
        torch.set_default_dtype(old)
    if not N or N == grid.N:
        assert abs(g64.x[1, 0].item() - grid.x[1, 0].item()) < 1e-6, "grid mismatch (Lx != 1?)"
    return net, g64


def evaluate(args):
    device = args.device or "cpu"
    rows = []
    if args.ap:
        _ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["cfg"]
        method, ck = (args.label or ("AP-PINN" + ("+data" if _ck.get("imex_data_path") else ""))), None
        eps_list, case = args.eps, args.case
    else:
        ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        method, case = ck["formulation"] + ("+data" if ck.get("data_sources") else ""), ck["case"]
        eps_list = args.eps if ck["formulation"] == "incompressible_soft" else [ck["eps_train"]]
    for eps in eps_list:
        for t_nom in args.times:
            # evaluate at the time of the nearest stored reference snapshot
            t_val = _nearest_time(args.reference, t_nom) if args.reference else t_nom
            if args.ap:
                cfg, grid, rho, u, v, div, R_m, Rqx, Rqy = eval_fields_ap(args.checkpoint, case, eps, t_val, device, args.eval_N)
            else:
                cfg, grid, rho, u, v, div, R_m, Rqx, Rqy = eval_fields_vanilla(ck, eps, t_val, device)
            to = lambda z: z.detach().cpu().numpy()
            U, V, RHO = to(u), to(v), to(rho)
            if args.reference:
                t_ref, Ur, Vr, Rr = load_reference(args.reference, t_val, cfg.N)
                rho2_ref = (Rr - Rr.mean()) / eps ** 2
            else:
                if case != "tg":
                    raise ValueError("Kelvin-Helmholtz evaluation needs --reference")
                # exact solution on a float64 grid (the default dtype here is float32)
                old_dt = torch.get_default_dtype()
                torch.set_default_dtype(torch.float64)
                g = m.SpectralGrid(cfg)
                Ur, Vr, rho2_ref = (z.cpu().numpy().astype(np.float64)
                                    for z in m.initial_condition_taylor_green(g.x, g.y, cfg))
                torch.set_default_dtype(old_dt)
                t_ref = t_val
            err_u = rel_l2(np.stack([U, V]), np.stack([Ur, Vr]))
            d_r = (RHO - RHO.mean()) / eps ** 2 - (rho2_ref - rho2_ref.mean())
            # NaN where the reference rho2 vanishes (Kelvin-Helmholtz at t = 0)
            ref_norm = np.linalg.norm(rho2_ref - rho2_ref.mean())
            err_r = float(np.linalg.norm(d_r) / ref_norm) if ref_norm > 1e-10 else float("nan")
            err_r_abs = float(np.sqrt((d_r ** 2).mean()))
            err_u_inf = rel_linf(np.stack([U, V]), np.stack([Ur, Vr]))
            err_r_inf = (float(np.abs(d_r).max() / np.abs(rho2_ref - rho2_ref.mean()).max())
                         if ref_norm > 1e-10 else float("nan"))
            rows.append({
                "method": method, "case": case, "eps": eps, "t": t_nom, "t_ref": t_ref,
                "seed": (ck or {}).get("seed", ""), "checkpoint": os.path.basename(args.checkpoint),
                "err_u_rel_l2": err_u, "err_u_rel_linf": err_u_inf,
                "err_rho2_rel_l2": err_r, "err_rho2_rel_linf": err_r_inf, "err_rho2_rms": err_r_abs,
                "div_over_eps2": float(np.abs(to(div)).max() / eps ** 2),
                "mass_res_rms": float(np.sqrt((to(R_m) ** 2).mean())),
                "mom_res_rms": float(np.sqrt((to(Rqx) ** 2 + to(Rqy) ** 2).mean())),
                "n_params": (ck or {}).get("n_params", ""),
                "time_total_s": (ck or {}).get("time_total_s", ""),
            })
            print(rows[-1])
    write_header = not os.path.exists(args.csv)
    with open(args.csv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if write_header:
            w.writeheader()
        w.writerows(rows)
    print(f"appended {len(rows)} rows to {args.csv}")


# ---------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--case", choices=["tg", "kh"], default="tg")
    tr.add_argument("--formulation", choices=["compressible", "compressible_scaled", "incompressible_soft"],
                    required=True)
    tr.add_argument("--eps", type=float, default=0.01, help="Mach number (ignored for incompressible_soft)")
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--N", type=int, default=32)
    tr.add_argument("--T", type=float, default=10.0)
    tr.add_argument("--hidden-dim", type=int, default=64)
    tr.add_argument("--n-layers", type=int, default=4)
    tr.add_argument("--n-fourier-modes", type=int, default=4)
    tr.add_argument("--epochs", type=int, default=8000)
    tr.add_argument("--batch-t", type=int, default=8)
    tr.add_argument("--lr", type=float, default=1e-3)
    tr.add_argument("--balance-every", type=int, default=250)
    tr.add_argument("--curriculum-fraction", type=float, default=0.5)
    tr.add_argument("--causal-eps-final", type=float, default=1.0)
    tr.add_argument("--lbfgs-iters", type=int, default=500)
    tr.add_argument("--lbfgs-collocation", type=int, default=16)
    tr.add_argument("--double", action="store_true", help="train in float64")
    tr.add_argument("--device", type=str, default=None)
    tr.add_argument("--out", type=str, default="results")
    tr.add_argument("--data", type=str, nargs="*", default=None,
                    help="IMEX data supervision, e.g. IMEXdata_0p1.h5@0,2,4,6 IMEXdata_0p01.h5@0,2,4,6")
    tr.add_argument("--data-dir", type=str, default=".")
    ev = sub.add_parser("eval")
    ev.add_argument("--checkpoint", required=True)
    ev.add_argument("--ap", action="store_true", help="checkpoint is an AP-PINN checkpoint (low_mach_ap_pinn)")
    ev.add_argument("--case", choices=["tg", "kh"], default="tg", help="only needed with --ap")
    ev.add_argument("--eps", type=float, nargs="+", default=[0.001, 0.01, 0.1, 0.3])
    ev.add_argument("--times", type=float, nargs="+", default=[0, 2, 4, 6, 8, 10])
    ev.add_argument("--reference", type=str, default=None, help="IMEX HDF5 at the same eps")
    ev.add_argument("--csv", type=str, default="baseline_results.csv")
    ev.add_argument("--label", type=str, default=None, help="method name written to the CSV (AP checkpoints)")
    ev.add_argument("--device", type=str, default=None)
    ev.add_argument("--eval-N", dest="eval_N", type=int, default=None,
                    help="AP only: evaluate on an N x N grid instead of the training grid")
    args = ap.parse_args()
    if args.cmd == "train":
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
