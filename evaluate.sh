#!/usr/bin/env bash
# Float64 evaluation of the trained networks; writes the result CSVs.
#
# Usage: bash evaluate.sh [main|sens|large|all]     (default: all)
#   main   results_tg/tg.csv, results_kh/kh.csv, results_kh/kh_ap_validation.csv
#   sens   results_sens/sens.csv   (on a 64 x 64 grid)
#   large  results_large/large.csv
set -uo pipefail
STAGE=${1:-all}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-6}
TG=results_tg; KH=results_kh; S=results_sens; LG=results_large
EV="python vanilla_pinn_baseline.py eval"
T="0 1 2 3 4 5 6 7 8 9 10"
R3=data/IMEXdata_0p001.h5; R2=data/IMEXdata_0p01.h5

main(){
  rm -f $TG/tg.csv $KH/kh.csv $KH/kh_ap_validation.csv
  for c in $TG/checkpoint_tg_s?.pt; do $EV --ap --case tg --checkpoint $c --eps 0.8 0.5 0.3 0.1 0.01 0.001 --times $T --label AP-PINN --csv $TG/tg.csv > /dev/null; done
  for c in $TG/tg_*_s?.pt; do $EV --checkpoint $c --eps 0.8 0.5 0.3 0.1 0.01 0.001 --times $T --csv $TG/tg.csv > /dev/null; done
  # Kelvin-Helmholtz: eps-independent methods against the eps = 0.001 reference, V3 against its own eps
  for md in physics physics_data data_only; do for c in $KH/kh_${md}_s?.pt; do
    [ -f $c ] || continue
    $EV --ap --case kh --checkpoint $c --eps 0.001 --times $T --reference $R3 --label AP:$md --csv $KH/kh.csv > /dev/null
    # AP validation: div/eps^2 across eps (the errors in this file are meaningful only at eps = 0.001)
    $EV --ap --case kh --checkpoint $c --eps 0.8 0.5 0.1 0.01 0.001 --times 2 6 10 --reference $R3 --label AP:$md --csv $KH/kh_ap_validation.csv > /dev/null
  done; done
  for c in $KH/kh_incompressible_soft*_s?.pt; do [ -f $c ] && $EV --checkpoint $c --eps 0.001 --times $T --reference $R3 --csv $KH/kh.csv > /dev/null; done
  for c in $KH/kh_compressible_scaled_eps0p01*_s?.pt; do [ -f $c ] && $EV --checkpoint $c --times $T --reference $R2 --csv $KH/kh.csv > /dev/null; done
  echo "written: $TG/tg.csv $KH/kh.csv $KH/kh_ap_validation.csv"
}

sens(){   # includes the main run kh_physics_data_s0 as the reference setting
  rm -f $S/sens.csv
  for c in $KH/kh_physics_data_s0.pt $S/kh_physics_data_*_s0.pt; do
    [ -f $c ] || continue
    lab=$(basename $c .pt); lab=${lab#kh_physics_data}; lab=${lab%_s0}; lab=${lab:-_ref}
    $EV --ap --case kh --checkpoint $c --eps 0.001 --times $T --reference $R3 --eval-N 64 --label "sens${lab}" --csv $S/sens.csv > /dev/null || echo "eval FAILED $c"
  done
  echo "written: $S/sens.csv"
}

large(){  # the first seed of the large AP-PINN is the sensitivity run _large
  rm -f $LG/large.csv
  for c in $S/kh_physics_data_large_s0.pt $LG/kh_physics_data_large_s1.pt; do
    [ -f $c ] && $EV --ap --case kh --checkpoint $c --eps 0.001 --times $T --reference $R3 --label "AP:physics_data_large" --csv $LG/large.csv > /dev/null
  done
  c=$LG/kh_incompressible_soft_data_s0.pt; [ -f $c ] && $EV --checkpoint $c --eps 0.001 --times $T --reference $R3 --csv $LG/large.csv > /dev/null
  c=$LG/kh_compressible_scaled_eps0p01_data_s0.pt; [ -f $c ] && $EV --checkpoint $c --times $T --reference $R2 --csv $LG/large.csv > /dev/null
  echo "written: $LG/large.csv"
}

case $STAGE in
  main|sens|large) $STAGE ;;
  all) main; sens; large ;;
  *) echo "usage: bash evaluate.sh [main|sens|large|all]"; exit 1 ;;
esac
