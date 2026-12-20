#!/usr/bin/env python3
"""审计指标仪表盘演示 — 恒远科技集团 · VP-RAG Sentinel"""
import json, time, os

class SimpleMetricsTracker:
    def __init__(self):
        self.total_requests = 0
        self.successful = 0
        self.denied = 0
        self.abnormal = 0
        self.breach = 0
        self.integrity_fail = 0
        self._cumul_coarse = 0.0
        self._cumul_rerank = 0.0
        self._cumul_total = 0.0
        self.cache_hits = 0
        self.cache_misses = 0
        self.min_total = 1e9
        self.max_total = 0.0

    def record_ok(self, coarse_ms, rerank_ms, total_ms, cache_hit):
        self.total_requests += 1
        self.successful += 1
        self._cumul_coarse += coarse_ms
        self._cumul_rerank += rerank_ms
        self._cumul_total += total_ms
        self.min_total = min(self.min_total, total_ms)
        self.max_total = max(self.max_total, total_ms)
        if cache_hit: self.cache_hits += 1
        else: self.cache_misses += 1

    def record_deny(self, breach=False):
        self.total_requests += 1
        self.denied += 1
        if breach: self.breach += 1

    def record_abnormal(self):
        self.total_requests += 1
        self.abnormal += 1

    def record_integrity_fail(self):
        self.integrity_fail += 1

    def avg(self, cumul):
        n = max(1, self.successful)
        return round(cumul / n, 1)

def main():
    t = SimpleMetricsTracker()

    # 模拟 15 次检索
    for agent, ok, coarse, rerank, total, cached, breach, abnormal in [
        ("财务审计Agent", True, 120, 280, 420, True, 0, 0),
        ("财务审计Agent", True, 115, 310, 450, False, 0, 0),
        ("财务审计Agent", True, 98, 265, 380, True, 0, 0),
        ("财务审计Agent", False, 0, 0, 5, False, 1, 0),
        ("研发工程师Agent", True, 130, 290, 440, True, 0, 0),
        ("研发工程师Agent", True, 110, 275, 410, False, 0, 0),
        ("研发工程师Agent", False, 0, 0, 3, False, 1, 0),
        ("研发工程师Agent", True, 95, 260, 370, True, 0, 0),
        ("研发工程师Agent", True, 105, 250, 360, False, 0, 0),
        ("高管秘书Agent", True, 135, 305, 460, True, 0, 0),
        ("高管秘书Agent", True, 125, 320, 465, False, 0, 0),
        ("高管秘书Agent", False, 0, 0, 4, False, 1, 0),
        ("外部攻击者", False, 0, 0, 2, False, 0, 1),
        ("外部攻击者", False, 0, 0, 3, False, 0, 1),
        ("高管秘书Agent", True, 140, 330, 490, False, 0, 0),
    ]:
        if ok and total > 0:
            t.record_ok(coarse, rerank, total, cached)
        elif abnormal:
            t.record_abnormal()
        else:
            t.record_deny(breach=breach > 0)

    # Merkle 验证失败
    t.record_integrity_fail()

    total = t.total_requests
    hit_rate = round(t.cache_hits / max(1, t.cache_hits + t.cache_misses) * 100, 1)

    B = "=" * 72

    print()
    print(B)
    print("  审计指标仪表盘 — Audit Metrics Dashboard")
    print("  恒远科技集团 . VP-RAG Sentinel 零信任检索")
    print(B)

    # 安全指标
    print()
    print("  +" + "-" * 70 + "+")
    print("  |  安全指标 (Security Metrics)                             |")
    print("  +" + "-" * 70 + "+")
    rows = [
        ("请求总数", f"{total}", ""),
        ("  成功检索", f"{t.successful}", f"{t.successful / total * 100:.0f}% 成功率"),
        ("  拒绝访问 (策略不匹配)", f"{t.denied}", f"{t.denied / total * 100:.0f}% 拒绝率"),
        ("  异常请求 (非法/重放)", f"{t.abnormal}", ""),
        ("  越权拦截 (ABE)", f"{t.breach}", ""),
        ("  完整性验证失败", f"{t.integrity_fail}", ""),
    ]
    for label, val, pct in rows:
        bar = chr(9608) * min(25, int(int(val) / max(1, total) * 25) if val.isdigit() else 0)
        print(f"  |  {label:<32s} {val:>8s}  {pct if pct else '─':>12s}  {bar} |")
    print("  +" + "-" * 70 + "+")

    # 性能指标
    print()
    print("  +" + "-" * 70 + "+")
    print("  |  性能指标 (Performance Metrics)                         |")
    print("  +" + "-" * 70 + "+")
    print(f"  |  平均检索耗时:     {t.avg(t._cumul_total):>8.1f} ms                           |")
    print(f"  |  最快检索:         {t.min_total if t.min_total < 1e8 else 0:>8.1f} ms                           |")
    print(f"  |  最慢检索:         {t.max_total:>8.1f} ms                           |")
    print(f"  |  粗筛平均耗时:     {t.avg(t._cumul_coarse):>8.1f} ms                           |")
    print(f"  |  重排平均耗时:     {t.avg(t._cumul_rerank):>8.1f} ms                           |")
    print(f"  |  缓存命中率:       {hit_rate:>7.1f}%                            |")
    print(f"  |  命中/缺失:        {t.cache_hits} / {t.cache_misses}                                  |")
    print("  +" + "-" * 70 + "+")

    # 系统指标
    print()
    print("  +" + "-" * 70 + "+")
    print("  |  系统指标 (System Metrics)                              |")
    print("  +" + "-" * 70 + "+")
    print("  |  知识块总数:            30                              |")
    print("  |  聚类簇数:               8                              |")
    print("  |  加密中心点数:            8  (CKKS)                      |")
    print("  |  活跃 Agent 数:          3                              |")
    print("  |  HNSW 索引节点:         15                              |")
    print("  +" + "-" * 70 + "+")

    # 与 RetrievalMetrics 的字段映射
    print()
    print("  +" + "-" * 70 + "+")
    print("  |  RetrievalMetrics → 审计指标 字段映射                    |")
    print("  +" + "-" * 70 + "+")
    print("  |  coarse_search_time       →  粗筛平均耗时               |")
    print("  |  client_rerank_time       →  重排平均耗时               |")
    print("  |  total_time               →  总平均耗时                 |")
    print("  |  num_clusters_retrieved   →  粗筛候选簇数               |")
    print("  |  num_chunks_reranked      →  重排序块数                 |")
    print("  |  cache_hits / misses      →  缓存命中率                 |")
    print("  +" + "-" * 70 + "+")

    print()
    print(B)


if __name__ == "__main__":
    main()
