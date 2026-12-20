#!/usr/bin/env bash
# E1 120k 完成 -> 结束被暂停的旧队列（避免启动 180k）-> 60k Delta 比例重跑
# 旧队列已 SIGSTOP 在 180k 之前；本脚本只等待，不触碰正在跑的 E1 120k。
set -u

ROOT=/d/test-aliyun/aliyun/ailiyun
RES="$ROOT/experiment_prep/results"
PY=/d/Anaconda/envs/trustmem/python.exe
cd "$ROOT/encrypt_rag" || exit 1

echo "[queue2] 等待 E1 120k 完成 $(date)"
while ps -ef | grep -q "[r]un_e1_update_experiment.py --scale 120k"; do
    sleep 30
done

# 用 run_manifest.json 判断正常结束，避免中文编码导致 grep 误判
RUN_DIR=$(ls -dt "$RES"/E1/120k/main/*/ 2>/dev/null | head -1)
RUN_DIR=${RUN_DIR%/}
if [ -z "${RUN_DIR:-}" ] || [ ! -f "$RUN_DIR/run_manifest.json" ] || [ ! -f "$RUN_DIR/consolidation.csv" ]; then
    echo "[queue2] E1 120k 未正常完成（缺 run_manifest.json 或 consolidation.csv），跳过 60k 重跑 $(date)"
    exit 1
fi

# 旧队列已被 SIGSTOP 在 180k 之前；E1 结束后结束它，防止误启动 180k
OLDQ=$(ps -ef | awk '/queue_e3_240_300_then_e1\.sh/ && !/awk/ {print $2}' | head -1)
if [ -n "${OLDQ:-}" ]; then
    kill -9 "$OLDQ" 2>/dev/null || true
    echo "[queue2] 已结束旧队列 PID=$OLDQ $(date)"
fi

echo "[queue2] E1 120k 完成，开始 60k Delta 比例重跑 $(date)"
"$PY" tools/run_e1_update_experiment.py \
    --scale 60k --queries 78 --repeats 1 --stages delta \
    --experiment E1_delta_ratio --variant main \
    --delta-ratios 0,0.01,0.05,0.10 \
    --max-delta-records -1 --delta-candidates 200 \
    --delta-nested --instrument-delta-phases \
    --max-cluster-size 5000 --tree-depth 4 --branching-factor 5 \
    --full-rebuild > "$RES/E1_60k_delta_ratio_run.log" 2>&1
RC=$?

if [ $RC -eq 0 ]; then
    echo "[queue2] 60k Delta 重跑完成 $(date)"
else
    echo "[queue2] 60k Delta 重跑失败 rc=$RC $(date)"
fi
echo "[queue2] 全部结束 $(date)"
