#!/bin/bash
# Headless mini-benchmark of REMP (PMMR = MCTS planner, HBFS = greedy planner).
# Env vars: CASES (space-separated names from sim_tests/), METHODS ("mcts greedy"),
#           TRIALS (runs per case/method, default 1), MCTS_TIME (s per MCTS call, default 40 = paper PMMR-40),
#           MCTS_TIMEOUT / GREEDY_TIMEOUT (wall-clock cap per run; upstream uses 1000 / 200).
set -u
cd /root/remp
source /root/miniforge3/etc/profile.d/conda.sh
conda activate drag
CASES=${CASES:-"case_4_1 case_5_1 case_6_1"}
METHODS=${METHODS:-"mcts greedy"}
TRIALS=${TRIALS:-1}
export MCTS_TIME=${MCTS_TIME:-40}
MCTS_TIMEOUT=${MCTS_TIMEOUT:-1000}
GREEDY_TIMEOUT=${GREEDY_TIMEOUT:-200}
mkdir -p logs
LOG=logs/bench-$(date '+%Y-%m-%d-%H-%M-%S').txt
: > "$LOG"
echo "[demo] cases: $CASES | methods: $METHODS | trials: $TRIALS | MCTS budget: ${MCTS_TIME}s (PMMR-${MCTS_TIME%.*}) | log: $LOG"
expected=0
T0=$(date +%s)
for c in $CASES; do
  for m in $METHODS; do
    for i in $(seq 1 "$TRIALS"); do
      expected=$((expected+1))
      to=$GREEDY_TIMEOUT; [ "$m" = mcts ] && to=$MCTS_TIMEOUT
      echo "[demo] === $c / $m / trial $i ==="
      before=$(wc -l < "$LOG")
      # output to a file (not a pipe): orphaned worker processes must not keep the pipeline open
      timeout -k 5 ${to}s python docker/run_case.py --method "$m" --case "$c" --log "$LOG" > /tmp/run.out 2>&1
      pkill -9 -f docker/run_case.py 2>/dev/null
      tr '\r' '\n' < /tmp/run.out | grep -E "Step:|Problem solved|MCTS search:|Error|Traceback" | uniq
      after=$(wc -l < "$LOG")
      if [ "$after" = "$before" ]; then
        echo "[demo] run did not finish (timeout or crash) -> counted as failure"
        echo "$c, $m, False, nan, nan, nan" >> "$LOG"
      fi
    done
  done
done
echo "[demo] wall time: $(( $(date +%s) - T0 )) s"
python docker/summarize.py "$LOG"
nok=$(grep -c "True" "$LOG" || true)
nrows=$(wc -l < "$LOG")
if [ "$nrows" -eq "$expected" ] && [ "$nok" -ge 1 ]; then
  echo "[demo] RESULT: PASS ($nok/$nrows runs solved)"
else
  echo "[demo] RESULT: FAIL ($nok/$nrows runs solved)"; exit 1
fi
