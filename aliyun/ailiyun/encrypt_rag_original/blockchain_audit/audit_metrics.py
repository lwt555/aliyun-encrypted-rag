#!/usr/bin/env python3
"""
审计指标追踪模块 — 持久化检索安全与性能指标

维护指标:
  安全指标: 请求总数 / 成功检索_times / 拒绝访问_times / 异常请求_times /
           越权拦截_times / 完整性验证失败_times
  性能指标: 粗筛平均耗时 / 重排平均耗时 / 总平均耗时 / 缓存命中率
  系统指标: 知识块总数 / 索引簇数 / 加密向量数 / 活跃Agent数
"""
import time, json, os, threading
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional
from datetime import datetime


@dataclass
class AuditMetricsSnapshot:
    """审计指标快照"""
    # ── 安全指标 ──
    total_requests: int = 0           # 请求总数
    successful_retrievals: int = 0     # 成功检索次数
    denied_access_count: int = 0       # 拒绝访问次数 (策略不匹配)
    abnormal_request_count: int = 0    # 异常请求次数 (非法Token/重放/高频)
    breach_intercept_count: int = 0    # 越权拦截次数 (ABE拒绝)
    integrity_fail_count: int = 0      # Merkle 完整性验证失败次数

    # ── 性能指标 ──
    avg_coarse_search_ms: float = 0.0  # 粗筛平均耗时 (ms)
    avg_rerank_ms: float = 0.0         # 重排序平均耗时 (ms)
    avg_total_ms: float = 0.0          # 总平均耗时 (ms)
    min_total_ms: float = float('inf') # 最快检索
    max_total_ms: float = 0.0          # 最慢检索
    total_cache_hits: int = 0          # 缓存命中总次数
    total_cache_misses: int = 0        # 缓存缺失总次数
    cache_hit_rate: float = 0.0        # 缓存命中率

    # ── 系统指标 ──
    total_chunks: int = 0              # 知识块总数
    total_clusters: int = 0            # 聚类簇数
    encrypted_vectors: int = 0         # 加密向量数
    active_agents: int = 0             # 活跃Agent数
    blockchain_tx_count: int = 0       # 区块链交易数

    # ── 元数据 ──
    last_updated: str = ""             # 最后更新时间
    uptime_seconds: float = 0.0        # 运行时长 (秒)


class AuditMetricsTracker:
    """审计指标追踪器 (线程安全)"""

    STORAGE_PATH = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "audit_metrics.json"
    )

    def __init__(self):
        self._lock = threading.Lock()
        self.snapshot = AuditMetricsSnapshot()
        self._start_time = time.time()

        # 累积值 (用于计算平均值)
        self._cumulative_coarse = 0.0
        self._cumulative_rerank = 0.0
        self._cumulative_total = 0.0

        # 从磁盘恢复
        self._load()

    # ── 记录方法 ──

    def record_request(self, access_granted: bool):
        with self._lock:
            self.snapshot.total_requests += 1
            if access_granted:
                self.snapshot.successful_retrievals += 1
            else:
                self.snapshot.denied_access_count += 1
            self._update_uptime()
            self._save()

    def record_retrieval_metrics(self, metrics_dict: dict):
        """记录检索性能指标 (来自 RetrievalMetrics)"""
        with self._lock:
            coarse = metrics_dict.get("coarse_search_time", 0) * 1000
            rerank = metrics_dict.get("rerank_time", 0) * 1000
            total = metrics_dict.get("total_time", 0) * 1000

            n = self.snapshot.successful_retrievals or 1
            self._cumulative_coarse += coarse
            self._cumulative_rerank += rerank
            self._cumulative_total += total

            self.snapshot.avg_coarse_search_ms = round(self._cumulative_coarse / n, 1)
            self.snapshot.avg_rerank_ms = round(self._cumulative_rerank / n, 1)
            self.snapshot.avg_total_ms = round(self._cumulative_total / n, 1)
            self.snapshot.min_total_ms = min(self.snapshot.min_total_ms, total)
            self.snapshot.max_total_ms = max(self.snapshot.max_total_ms, total)
            self.snapshot.total_cache_hits += metrics_dict.get("cache_hits", 0)
            self.snapshot.total_cache_misses += metrics_dict.get("cache_misses", 0)

            total_caches = self.snapshot.total_cache_hits + self.snapshot.total_cache_misses
            if total_caches > 0:
                self.snapshot.cache_hit_rate = round(
                    self.snapshot.total_cache_hits / total_caches * 100, 1
                )
            self._update_uptime()
            self._save()

    def record_breach(self):
        with self._lock:
            self.snapshot.breach_intercept_count += 1
            self._update_uptime()
            self._save()

    def record_integrity_fail(self):
        with self._lock:
            self.snapshot.integrity_fail_count += 1
            self._update_uptime()
            self._save()

    def record_abnormal(self):
        with self._lock:
            self.snapshot.abnormal_request_count += 1
            self._update_uptime()
            self._save()

    def update_system(self, total_chunks=0, total_clusters=0,
                      encrypted_vectors=0, active_agents=0, blockchain_tx=0):
        with self._lock:
            self.snapshot.total_chunks = total_chunks
            self.snapshot.total_clusters = total_clusters
            self.snapshot.encrypted_vectors = encrypted_vectors
            self.snapshot.active_agents = active_agents
            self.snapshot.blockchain_tx_count = blockchain_tx
            self._update_uptime()
            self._save()

    def get_dashboard(self) -> dict:
        """获取审计仪表盘数据"""
        with self._lock:
            self._update_uptime()
            d = asdict(self.snapshot)
            d["uptime_formatted"] = self._format_uptime(self.snapshot.uptime_seconds)
            d["min_total_ms"] = (
                None if self.snapshot.min_total_ms == float("inf")
                else self.snapshot.min_total_ms
            )
            return d

    # ── 内部 ──

    def _update_uptime(self):
        self.snapshot.uptime_seconds = round(time.time() - self._start_time, 1)
        self.snapshot.last_updated = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    @staticmethod
    def _format_uptime(seconds: float) -> str:
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = int(seconds % 60)
        return f"{h}h {m}m {s}s" if h > 0 else f"{m}m {s}s"

    def _save(self):
        try:
            with open(self.STORAGE_PATH, "w", encoding="utf-8") as f:
                json.dump(self.get_dashboard(), f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def _load(self):
        if not os.path.exists(self.STORAGE_PATH):
            return
        try:
            with open(self.STORAGE_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.snapshot = AuditMetricsSnapshot(**{
                k: v for k, v in data.items()
                if k in AuditMetricsSnapshot.__dataclass_fields__
            })
            # 从累计值恢复
            n = self.snapshot.successful_retrievals or 1
            self._cumulative_coarse = self.snapshot.avg_coarse_search_ms * n
            self._cumulative_rerank = self.snapshot.avg_rerank_ms * n
            self._cumulative_total = self.snapshot.avg_total_ms * n
        except Exception:
            pass


# 全局单例
audit_tracker = AuditMetricsTracker()
