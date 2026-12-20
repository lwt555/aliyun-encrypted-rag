#!/usr/bin/env bash
# 队列：等 E2 退出 -> E3 表 B 240k(347) / 300k(440) -> 汇总 -> E1 120k -> E1 180k
# 只调度，不停止任何正在运行的实验。
set -u

ROOT=/d/test-aliyun/aliyun/ailiyun
RES="$ROOT/experiment_prep/results"
D3="$ROOT/datasets3"
PY=/d/Anaconda/envs/trustmem/python.exe
cd "$ROOT/encrypt_rag" || exit 1

# 1) 等 E2 180k 完全退出，释放 GPU
while ps -ef | grep -q "[r]un_e2_verification_overhead.py"; do
    sleep 30
done
echo "[queue] E2 已退出，开始 E3 240k $(date)"

# 2) E3 表 B：240k，全部 347 条 gold-bearing 查询
if "$PY" tools/run_e3_retrieval_attacks.py \
    --scales 240k --queries 0 --top-k 30 --replace-ratio 0.10 \
    --cache-dir "$D3/encrypt_rag_data240k" --experiment E3_retrieval \
    > "$RES/E3_retrieval_240k_run.log" 2>&1; then
    echo "[queue] E3 240k 完成 $(date)"
else
    echo "[queue] E3 240k 失败，继续 300k $(date)"
fi

# 3) E3 表 B：300k，全部 440 条 gold-bearing 查询
if "$PY" tools/run_e3_retrieval_attacks.py \
    --scales 300k --queries 0 --top-k 30 --replace-ratio 0.10 \
    --cache-dir "$D3/encrypt_rag_data300k" --experiment E3_retrieval \
    > "$RES/E3_retrieval_300k_run.log" 2>&1; then
    echo "[queue] E3 300k 完成 $(date)"
else
    echo "[queue] E3 300k 失败 $(date)"
fi

# 4) 合并表 B + 跨规模统计
"$PY" tools/aggregate_e3_retrieval.py > "$RES/E3_retrieval_aggregate.log" 2>&1
"$PY" tools/aggregate_e3_statistics.py >> "$RES/E3_retrieval_aggregate.log" 2>&1
echo "[queue] E3 汇总完成 $(date)"

# 5) E1 120k
"$PY" tools/run_e1_update_experiment.py --scale 120k --queries 159 \
    --repeats 1 --ops-per-config 1000 --batch-sizes 1,100,1000 \
    --delta-ratios 0,0.01,0.05,0.10 --max-delta-records 500 \
    --max-cluster-size 5000 --tree-depth 4 --branching-factor 5 \
    --variant main --full-rebuild > "$RES/E1_120k_run.log" 2>&1
if grep -q "✅ 完成" "$RES/E1_120k_run.log" 2>/dev/null; then
    echo "[queue] E1 120k 完成，开始 E1 180k $(date)"
    "$PY" tools/run_e1_update_experiment.py --scale 180k --queries 252 \
        --repeats 1 --ops-per-config 1000 --batch-sizes 1,100,1000 \
        --delta-ratios 0,0.01,0.05,0.10 --max-delta-records 500 \
        --max-cluster-size 5000 --tree-depth 4 --branching-factor 5 \
        --variant main --full-rebuild > "$RES/E1_180k_run.log" 2>&1
else
    echo "[queue] E1 120k 未完成，跳过 E1 180k $(date)"
fi
echo "[queue] 全部结束 $(date)"
