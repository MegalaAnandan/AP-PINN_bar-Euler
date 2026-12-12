#!/usr/bin/env bash
# Trains the networks of the paper, then writes the result CSVs with evaluate.sh.
# W trainings run in parallel with THR threads each; finished runs are skipped on restart.
#
# Usage: bash run.sh [main|sens|large|all]     (default: all)
#   main   Taylor-Green and Kelvin-Helmholtz runs (Sections 4 and 5)
#   sens   sensitivity study (Section 6)
#   large  large networks (Section 6)
set -uo pipefail
STAGE=${1:-all}
E=${E:-8000}; L=${L:-500}; W=${W:-3}; THR=${THR:-2}
TG=results_tg; KH=results_kh; S=results_sens; LG=results_large
D="data/IMEXdata_0p1.h5@0,2,4,6 data/IMEXdata_0p01.h5@0,2,4,6"
D2="data/IMEXdata_0p01.h5@0,2,4,6"
mkdir -p $TG $KH $S $LG logs
Q=logs/queue.txt; : > $Q

# job <checkpoint> <log> <script and arguments>: queued unless the checkpoint exists
job(){ local ck=$1 log=$2; shift 2
  [ -f "$ck" ] && return
  echo "OMP_NUM_THREADS=$THR python $* > $log.log 2>&1 && echo \"\$(date +%T) done $log\" || echo \"\$(date +%T) FAILED $log\"" >> $Q; }
tag(){ python -c "print(f'{float(\"$1\"):g}'.replace('.','p'))"; }   # 0.01 -> 0p01

main(){   # longest first: AP-PINN, then vanilla PINNs
  for s in 0 1; do
    for md in physics_data physics; do
      job $KH/kh_${md}_s$s.pt $KH/${md}_s$s train_kh.py --mode $md --seed $s --epochs $E --lbfgs-iters $L --out $KH
    done
  done
  for s in 0 1 2; do job $TG/checkpoint_tg_s$s.pt $TG/ap_s$s train_tg_ap.py --seed $s --epochs $E --lbfgs-iters $L --out $TG; done
  for s in 0 1; do job $KH/kh_data_only_s$s.pt $KH/data_only_s$s train_kh.py --mode data_only --seed $s --epochs $E --lbfgs-iters $L --out $KH; done
  for s in 0 1; do
    V="vanilla_pinn_baseline.py train --seed $s --epochs $E --lbfgs-iters $L"
    job $KH/kh_incompressible_soft_data_s$s.pt $KH/v2data_s$s $V --case kh --formulation incompressible_soft --data $D --out $KH
    job $KH/kh_incompressible_soft_s$s.pt $KH/v2_s$s $V --case kh --formulation incompressible_soft --out $KH
    job $KH/kh_compressible_scaled_eps0p01_data_s$s.pt $KH/v3data_s$s $V --case kh --formulation compressible_scaled --eps 0.01 --data $D2 --out $KH
    job $TG/tg_incompressible_soft_s$s.pt $TG/v2_s$s $V --case tg --formulation incompressible_soft --out $TG
    for e in 0.1 0.01 0.001; do for f in compressible_scaled compressible; do
      job $TG/tg_${f}_eps$(tag $e)_s$s.pt $TG/${f}_eps$(tag $e)_s$s $V --case tg --formulation $f --eps $e --out $TG
    done; done
  done
}

sens(){   # AP-PINN + data, seed 0, one setting changed at a time
  sjob(){ local t=$1; shift
    job $S/kh_physics_data${t}_s0.pt $S/$t train_kh.py --mode physics_data --seed 0 --lbfgs-iters $L --out $S --tag $t "$@"; }
  sjob _N64    --epochs $E --N 64
  sjob _large  --epochs $E --hidden-dim 128 --n-layers 5 --hidden-dim-sol 32 --n-layers-sol 3
  sjob _small  --epochs $E --hidden-dim 32 --n-layers 3 --hidden-dim-sol 16 --n-layers-sol 2
  sjob _N16    --epochs $E --N 16
  sjob _ep4000 --epochs 4000
  sjob _ep2000 --epochs 2000
  sjob _ep1000 --epochs 1000
}

large(){  # second seed of the large AP-PINN (the first is the sensitivity run _large), V2 and V3 + data
  job $LG/kh_physics_data_large_s1.pt $LG/ap_large_s1 train_kh.py --mode physics_data --seed 1 --epochs $E --lbfgs-iters $L \
      --hidden-dim 128 --n-layers 5 --hidden-dim-sol 32 --n-layers-sol 3 --tag _large --out $LG
  V="vanilla_pinn_baseline.py train --case kh --seed 0 --epochs $E --lbfgs-iters $L --hidden-dim 128 --n-layers 5 --out $LG"
  job $LG/kh_incompressible_soft_data_s0.pt $LG/v2data_large_s0 $V --formulation incompressible_soft --data $D
  job $LG/kh_compressible_scaled_eps0p01_data_s0.pt $LG/v3data_large_s0 $V --formulation compressible_scaled --eps 0.01 --data $D2
}

case $STAGE in
  main|sens|large) $STAGE ;;
  all) main; sens; large ;;
  *) echo "usage: bash run.sh [main|sens|large|all]"; exit 1 ;;
esac
echo "$(date +%T) $(wc -l < $Q) jobs queued, $W workers x $THR threads"
tr '\n' '\0' < $Q | xargs -0 -n 1 -P $W bash -c
echo "$(date +%T) training finished; evaluating"
bash evaluate.sh $STAGE
echo "$(date +%T) all done"
