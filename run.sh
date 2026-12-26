#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export TASK=${2:?Usage: bash run.sh demo|train|eval SwingXtimes|PickXtimes [seed method]}
case "$TASK" in
  SwingXtimes) path="$PWD/outputs/counting_transfer_v1"; demos="$path/$TASK/demo" ;;
  PickXtimes) path="$PWD/outputs/pick_mirror_v1"; demos="$path/demo" ;;
  *) echo "Unknown task" >&2; exit 2 ;;
esac
: "${LEROBOT:?Set LEROBOT to the absolute path of a LeRobot checkout with the src overlay}"
export PYTHONPATH="$path:$PWD/simulation:$LEROBOT/src:${PYTHONPATH:-}"
export SPREAD=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=2
if [[ $1 == demo || $1 == eval ]]; then
  : "${SIM:?Set SIM to the Python executable in the simulator environment}"
  : "${ROBOMME:?Set ROBOMME to the benchmark source root}"
  : "${MANISKILL:?Set MANISKILL to the ManiSkill-robomme source root}"
  export PYTHONPATH="$ROBOMME/src:$MANISKILL:$PYTHONPATH"
fi
if [[ $1 == demo ]]; then
  mkdir -p "$demos"
  if [[ $TASK == SwingXtimes ]]; then
    "$SIM" "$path/expert.py" demo 0 1
  else
    if compgen -G "$demos/*.npz" >/dev/null; then echo "Pick demo directory already populated" >&2; exit 1; fi
    "$SIM" "$path/expert.py" {850000..850031}
  fi
  exit 0
fi
export TRAIN_SEED="${3:?Specify a training seed}"
method="${4:?Specify a method}"
case "$TRAIN_SEED" in 1000|1001|1002|1003) ;; *) exit 2 ;; esac
case "$method" in
  full|act|norecur|noaction|uniform|frozen) evaluator=eval_act.py ;;
  history|dp) evaluator=eval_other.py ;;
  *) echo "Unknown method" >&2; exit 2 ;;
esac
folder="$PWD/simulation/$TASK/$TRAIN_SEED"
case "$1" in
  train)
    mkdir -p "$folder"
    if [[ $evaluator == eval_act.py ]]; then
      "${TRAIN:-python}" "$path/jitter.py" "$folder/$method" "$method" --steps 4000 --seed "$TRAIN_SEED"
    else
      "${TRAIN:-python}" simulation/fit.py "$method" --steps 4000 --seed "$TRAIN_SEED"
    fi ;;
  eval) "$SIM" "simulation/$evaluator" 0 1 "$method" ;;
  *) exit 2 ;;
esac

