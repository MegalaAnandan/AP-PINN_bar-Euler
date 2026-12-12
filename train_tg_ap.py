"""Train the Taylor--Green AP-PINN (Section 4 of the paper).

Defaults as in Table 2: N = 32, T = 10, N_theta 64x4, N_phi 24x2,
8000 Adam epochs + 500 L-BFGS iterations.

    python train_tg_ap.py --seed 0 --out results_tg
"""
import torch  
import argparse
import os
import time

import low_mach_ap_pinn as m

p = argparse.ArgumentParser()
p.add_argument("--seed", type=int, default=0)
p.add_argument("--epochs", type=int, default=8000)
p.add_argument("--lbfgs-iters", type=int, default=500)
p.add_argument("--batch-t", type=int, default=8)
p.add_argument("--N", type=int, default=32)
p.add_argument("--out", type=str, default="results_tg")
p.add_argument("--balance-every", type=int, default=250)
a = p.parse_args()

cfg = m.Config()
cfg.problem = "taylor_green"
cfg.kappa = 1.0
cfg.T = 10.0
cfg.N = a.N
cfg.batch_t = a.batch_t
cfg.epochs = a.epochs
cfg.hidden_dim, cfg.n_layers, cfg.n_fourier_modes = 64, 4, 4
cfg.hidden_dim_sol, cfg.n_layers_sol = 24, 2
cfg.u0_hard_constraint = None
cfg.imex_data_path = None
cfg.seed = a.seed
cfg.balance_every = a.balance_every

os.makedirs(a.out, exist_ok=True)
stem = os.path.join(a.out, f"checkpoint_tg_s{a.seed}")
t0 = time.time()
net, net_sol, grid, history, w = m.train(cfg)
m.save_checkpoint(net, net_sol, cfg, stem + "_phase1.pt", history=history, weights=w)
t1 = time.time()
net, net_sol, history = m.finetune_lbfgs(net, net_sol, grid, cfg, weights=w,
                                         n_collocation=16, history_size=20,
                                         max_iter=a.lbfgs_iters, history=history)
m.save_checkpoint(net, net_sol, cfg, stem + ".pt", history=history, weights=w)
t2 = time.time()
print(f"TIMING adam={t1 - t0:.1f}s ({(t1 - t0) / max(a.epochs, 1):.3f}s/epoch) "
      f"lbfgs={t2 - t1:.1f}s total={t2 - t0:.1f}s")
