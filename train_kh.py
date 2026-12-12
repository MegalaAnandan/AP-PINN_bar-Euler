"""Train the Kelvin--Helmholtz AP-PINN variants (Section 5 of the paper).

  --mode physics       AP-PINN, residual losses only
  --mode physics_data  AP-PINN + data
  --mode data_only     projected network without base flow, data term only

Data: reference snapshots nearest t = 0, 2, 4, 6 at eps = 0.1 and 0.01.

    python train_kh.py --mode physics_data --seed 0 --out results_kh
"""
import torch  
import argparse
import os
import time

import low_mach_ap_pinn as m

p = argparse.ArgumentParser()
p.add_argument("--mode", choices=["physics", "physics_data", "data_only"], required=True)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--epochs", type=int, default=8000)
p.add_argument("--lbfgs-iters", type=int, default=500)
p.add_argument("--batch-t", type=int, default=8)
p.add_argument("--N", type=int, default=32)
p.add_argument("--hidden-dim", type=int, default=64)
p.add_argument("--n-layers", type=int, default=4)
p.add_argument("--n-fourier-modes", type=int, default=4)
p.add_argument("--hidden-dim-sol", type=int, default=24)
p.add_argument("--n-layers-sol", type=int, default=2)
p.add_argument("--balance-every", type=int, default=250)
p.add_argument("--data-dir", type=str, default="data")
p.add_argument("--data-times", type=str, default="0,2,4,6")
p.add_argument("--tag", type=str, default="", help="extra suffix for the checkpoint name")
p.add_argument("--out", type=str, default="results_kh")
a = p.parse_args()

cfg = m.Config()
cfg.problem = "kelvin_helmholtz"
cfg.kappa, cfg.T = 1.0, 10.0
cfg.N, cfg.batch_t, cfg.epochs = a.N, a.batch_t, a.epochs
cfg.hidden_dim, cfg.n_layers, cfg.n_fourier_modes = a.hidden_dim, a.n_layers, a.n_fourier_modes
cfg.hidden_dim_sol, cfg.n_layers_sol = a.hidden_dim_sol, a.n_layers_sol
cfg.balance_every = a.balance_every
cfg.curriculum_fraction = 0.5
cfg.seed = a.seed

times = [float(x) for x in a.data_times.split(",")]
sources = [(os.path.join(a.data_dir, "IMEXdata_0p1.h5"), times),
           (os.path.join(a.data_dir, "IMEXdata_0p01.h5"), times)]
use_pde = a.mode != "data_only"
cfg.u0_hard_constraint = None if a.mode == "data_only" else "kh_base_only"
cfg.imex_data_path = None if a.mode == "physics" else sources
cfg.imex_data_times = "all"   # ignored for a list of sources (each carries its own times)

os.makedirs(a.out, exist_ok=True)
stem = os.path.join(a.out, f"kh_{a.mode}{a.tag}_s{a.seed}")
t0 = time.time()
net, net_sol, grid, history, w = m.train(cfg, use_pde_losses=use_pde)
m.save_checkpoint(net, net_sol, cfg, stem + "_phase1.pt", history=history, weights=w)
t1 = time.time()
net, net_sol, history = m.finetune_lbfgs(net, net_sol, grid, cfg, weights=w,
                                         n_collocation=16, history_size=20,
                                         max_iter=a.lbfgs_iters, history=history,
                                         imex_data_path=cfg.imex_data_path,
                                         imex_data_times=cfg.imex_data_times,
                                         use_pde_losses=use_pde)
m.save_checkpoint(net, net_sol, cfg, stem + ".pt", history=history, weights=w)
t2 = time.time()
print(f"TIMING adam={t1 - t0:.1f}s ({(t1 - t0) / max(a.epochs, 1):.3f}s/epoch) "
      f"lbfgs={t2 - t1:.1f}s total={t2 - t0:.1f}s")
