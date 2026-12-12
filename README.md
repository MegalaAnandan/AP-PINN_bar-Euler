# Asymptotic-Preserving PINNs for the barotropic Euler equations

This repository contains the code and the reference data for the paper

> Megala Anandan, *Asymptotic-Preserving Physics-Informed Neural Networks for barotropic Euler equations in the weakly compressible regime*, arXiv:2612.06590, 2026. https://arxiv.org/abs/2612.06590

The AP-PINN follows the low Mach number expansion of the barotropic Euler equations: the leading-order velocity is a neural network followed by an exact discrete Leray projection, the pressure and density corrections and the curl-free part of the velocity correction are computed by spectral elliptic solves, and only the solenoidal part of the velocity correction is learned. One trained network gives the solution at every Mach number. The code trains and evaluates every network of the paper (Taylor–Green vortex, Section 4; Kelvin–Helmholtz instability, Section 5; sensitivity study, Section 6) and writes the errors reported in its tables and figures to CSV files.

## Contents

| File | Purpose |
|---|---|
| `low_mach_ap_pinn.py` | AP-PINN: grid, Leray projection, elliptic solves, networks, losses, training |
| `vanilla_pinn_baseline.py` | Vanilla PINNs V1, V2, V3 (training) and the float64 evaluation of all methods |
| `train_tg_ap.py` | Training of the AP-PINN for the Taylor–Green vortex |
| `train_kh.py` | Training of the AP-PINN variants for the Kelvin–Helmholtz instability (`--mode physics`, `physics_data`, `data_only`) |
| `run.sh` | Every training run of the paper, with its settings, followed by `evaluate.sh` |
| `evaluate.sh` | Evaluation of the trained networks in float64; writes the result CSVs |
| `data/IMEXdata_0p1.h5`, `data/IMEXdata_0p01.h5`, `data/IMEXdata_0p001.h5` | Reference solutions of the Kelvin–Helmholtz instability at ε = 0.1, 0.01, 0.001 |

## Installation

The code runs on a CPU; no GPU is needed. It was tested with Python 3.8.8, PyTorch 2.2.2, NumPy 1.21.2 and h5py 2.10.0.

```bash
git clone <repository URL>
cd <repository folder>
python -m pip install -r requirements.txt
```

## Usage

All commands are run from the repository folder.

**Quick check** (about a minute): a short Taylor–Green run and its evaluation.

```bash
python train_tg_ap.py --epochs 50 --lbfgs-iters 5 --out quick
python vanilla_pinn_baseline.py eval --ap --case tg --checkpoint quick/checkpoint_tg_s0.pt --csv quick/tg.csv
```

**Reproduce the paper.** Train and evaluate all networks:

```bash
bash run.sh
```

The runs can also be done in stages, in this order: `bash run.sh main` (Sections 4 and 5), `bash run.sh sens` (sensitivity study, Section 6) and `bash run.sh large` (large networks, Section 6); the sensitivity results use one main run, and the large-network results one sensitivity run. `bash evaluate.sh` recomputes the CSVs from existing checkpoints. The trained networks, training logs and result CSVs are written to `results_tg/`, `results_kh/`, `results_sens/` and `results_large/`:

| CSV | Paper |
|---|---|
| `results_tg/tg.csv` | Tables 3–5, Figures 4–5 |
| `results_kh/kh.csv` | Tables 7–8, Figure 6 |
| `results_kh/kh_ap_validation.csv` | Table 9 |
| `results_sens/sens.csv` | Table 10, Figure 9 |
| `results_large/large.csv` | Table 11 |

Each row gives the relative L2 and L∞ errors of the velocity and of ρ₂, max|div u|/ε² and the residuals of the compressible equations, for one network, Mach number and time. Figure 7 shows the vorticity of the trained networks themselves. The loss histories (Figure 8) are saved next to each AP-PINN checkpoint as `*_loss_history.csv` and `*_lbfgs_history.csv`; the training times (Table 6) are at the end of each training log and in the vanilla checkpoints. `run.sh` skips runs whose checkpoint already exists, so it can be restarted after an interruption. It runs three trainings in parallel with two threads each (set `W` and `THR`, e.g. `W=2 THR=3 bash run.sh`).

On a 6-core Intel Core i7-9750H laptop CPU, the main runs took about 7.5 hours, the sensitivity runs about 4.5 hours and the large networks about 3 hours. One training takes between 20 minutes and about 4.5 hours, depending on the method, the network size and the grid (Tables 6 and 10 of the paper). Since training on a CPU is not bitwise reproducible across machines and library versions, the errors of a new run may differ slightly from those in the paper.

## Reference data

The files in `data/` contain the solutions of the barotropic Euler equations for the Kelvin–Helmholtz instability of Section 5 at ε = 0.1, 0.01 and 0.001, computed with the IMEX finite-volume scheme of Megala Anandan and Mária Lukáčová-Medviďová on a 256 × 256 grid. Each HDF5 file contains

| Dataset | Shape | Content |
|---|---|---|
| `x`, `y` | (256,) | grid coordinates 0, 1/256, …, 255/256 |
| `fields/times` | (56,) | times of the stored snapshots, from 0 to 10 |
| `fields/rho`, `fields/ux`, `fields/uy` | (56, 256, 256) | density and velocity components at these times |
| `energy/t`, `energy/KE`, `energy/PE`, `energy/TE` | (n,) | kinetic, potential and total energy at every time step |

The fields are stored in the axis order of the solver (Julia, column-major); `vanilla_pinn_baseline.load_reference` reads a snapshot and transposes it to the order used in the Python code.

## Citation

If you use this code or the data, please cite the paper:

```bibtex
@article{anandan2026appinn,
  author  = {Anandan, Megala},
  title   = {Asymptotic-Preserving Physics-Informed Neural Networks for barotropic {E}uler equations in the weakly compressible regime},
  journal = {arXiv:2612.06590},
  year    = {2026},
  doi     = {10.48550/arXiv.2612.06590}
}
```

## Licence

The code and data are released under the MIT licence (see `LICENSE`).
