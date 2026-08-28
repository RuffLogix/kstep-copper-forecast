#!/bin/bash
# run_loro.sh — train the +10-step copper forecaster under leave-one-recording-out.
#
# Each job trains on ONE copper recording and is evaluated on the WHOLE of the other, which is
# the generalisation question the pipeline paper actually asks: given a new image of the same
# metal, what does it look like 10 accelerated units later?
#
# 3 concurrent jobs (shared server cap). Restartable: a job is skipped if results.json exists.
set -u
cd "$(dirname "$0")"
mkdir -p logs runs_loro

N=5; K=10; SIZE=128; EPOCHS=12; BATCH=4; MASK=0.002
MODELS="patinanet convlstm predformer horizonnet affinergb"
JOBS=3

queue=()
for d in A B; do
  for m in $MODELS; do queue+=("$d:$m"); done
done

running=0
for item in "${queue[@]}"; do
  d="${item%%:*}"; m="${item##*:}"
  tag="cu${d}_${m}"
  if [ -f "runs_loro/${m}_cu${d}/results.json" ]; then echo "skip $tag"; continue; fi
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do sleep 10; done
  echo "[$(date +%H:%M:%S)] START $tag"
  python -u train.py \
    --data "./dataset_cu_${d}" --model "$m" --runs-root runs_loro \
    --n $N --k $K --size $SIZE --epochs $EPOCHS --batch $BATCH \
    --mask-thr $MASK --color --seed 0 --tag "cu${d}" \
    --viz-samples 6 --workers 1 --threads 8 --eval-test \
    > "logs/${tag}.log" 2>&1 &
  sleep 2
done
wait
echo "[$(date +%H:%M:%S)] ALL LORO JOBS DONE"
for d in A B; do for m in $MODELS; do
  t="runs_loro/${m}_cu${d}/results.json"
  [ -f "$t" ] || echo "MISSING: $t"
done; done
