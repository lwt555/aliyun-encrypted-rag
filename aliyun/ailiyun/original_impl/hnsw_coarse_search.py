#!/usr/bin/env python3
"""
HNSW 候选索引 + CKKS 密态相似度计算 —— 两阶段粗筛模块

阶段1 (HNSW ANN):  在明文中心点上构建 HNSW 图索引
                   查询向量 → 近似最近邻搜索 → Top-N 候选簇号
阶段2 (CKKS HE):   对 Top-N 候选簇中心点执行密文内积
                   解密得分 → 排序 → 返回粗筛结果

优势: 避免对所有簇中心做 HE 内积，将 O(K) 密文计算降到 O(N), N << K
"""
import os, sys, time, secrets, logging
import numpy as np
from typing import List, Tuple, Dict, Optional
import faiss

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logger = logging.getLogger(__name__)
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter('%(levelname)s:%(name)s: %(message)s'))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


# ============================================================
# HNSW 候选索引 + HE 粗筛器
# ============================================================
class HNSWCoarseSearcher:
    """HNSW + CKKS 两阶段粗筛器

    工作流程:
      1. 构建: centroids → HNSW 索引 (明文, 服务端)
      2. 查询: query_vector → HNSW.search() → Top-N 候选簇号
      3. 密文: 对候选簇中心点执行 CKKS 内积 (服务端密文计算)
      4. 解密: 客户端解密候选分数 → 排序 → 返回 TOP-K
    """

    """
        Args:
            centroids: shape (K, D), D 为向量维度
            cluster_ids: 簇 ID 列表, 长度 K
            cluster_sizes: 每簇知识块数
            hnsw_M: HNSW 图中每节点的最大出边数 (默认 32)
            hnsw_ef_construction: 构建索引时的 ef 参数
            hnsw_ef_search: 搜索时的 ef 参数 (越大越精确, 越慢)
        """
    def __init__(
        self,
        centroids: np.ndarray,              # K × D 簇中心矩阵
        cluster_ids: List[int],             # 簇编号列表
        cluster_sizes: Optional[List[int]] = None,  # 每簇知识块数
        hnsw_M: int = 32,                   # HNSW 连接数 (越大越精确)
        hnsw_ef_construction: int = 200,     # 构建时搜索宽度
        hnsw_ef_search: int = 64,            # 查询时搜索宽度
    ):

        self.centroids = centroids.astype(np.float32)
        self.cluster_ids = list(cluster_ids)
        self.cluster_sizes = cluster_sizes or [0] * len(centroids)
        self.dim = centroids.shape[1]
        self.n_centroids = len(centroids)

        # HNSW 参数
        self.hnsw_M = hnsw_M
        self.hnsw_ef_construction = hnsw_ef_construction
        self.hnsw_ef_search = hnsw_ef_search

        # 初始化 HE 管理器 (客户端私钥)
        self._he_manager = None
        self._public_context_bytes = None

        # 缓存
        self._encrypted_centroids: Dict[int, bytes] = {}  # cid → enc_bytes
        self._hnsw_index: Optional[faiss.IndexHNSWFlat] = None

        # 构建 HNSW 索引
        self._build_hnsw_index()

    # ── HNSW 索引构建 ──

    def _build_hnsw_index(self):
        """在聚类中心点上构建 HNSW 索引"""
        t0 = time.time()

        # L2 归一化 → 内积等价于余弦相似度
        norms = np.linalg.norm(self.centroids, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        normalized = self.centroids / norms

        # 创建 HNSW 索引
        self._hnsw_index = faiss.IndexHNSWFlat(self.dim, self.hnsw_M)
        self._hnsw_index.hnsw.efConstruction = self.hnsw_ef_construction
        self._hnsw_index.hnsw.efSearch = self.hnsw_ef_search
        self._hnsw_index.add(normalized)

        # ID 映射: faiss internal id → cluster_id
        self._faiss_to_cluster = {i: cid for i, cid in enumerate(self.cluster_ids)}

        elapsed = (time.time() - t0) * 1000
        logger.info(
            f"HNSW 索引已构建: {self.n_centroids} 中心点 | "
            f"M={self.hnsw_M} ef={self.hnsw_ef_construction} | "
            f"{elapsed:.1f}ms"
        )

    # ── HNSW 图统计 ──

    def get_hnsw_stats(self) -> Dict:
        """获取 HNSW 索引统计信息"""
        idx = self._hnsw_index
        if idx is None:
            return {"status": "未构建"}
        return {
            "status": "已就绪",
            "total_nodes": idx.ntotal,
            "dim": idx.d,
            "M": self.hnsw_M,
            "ef_construction": self.hnsw_ef_construction,
            "ef_search": self.hnsw_ef_search,
            "max_level": idx.hnsw.max_level if hasattr(idx.hnsw, 'max_level') else "N/A",
            "memory_bytes": self.centroids.nbytes + self.n_centroids * self.hnsw_M * 4 * self.dim,
        }

    # ── 搜索时动态调整 ef ──

    def set_search_precision(self, ef: int):
        """动态调整查询精度 (ef 越大越精确, 越慢)"""
        self.hnsw_ef_search = ef
        if self._hnsw_index is not None:
            self._hnsw_index.hnsw.efSearch = ef

    # ── HE 管理器延迟初始化 ──

    def _get_he_manager(self):
        """延迟加载 HE 管理器"""
        if self._he_manager is None:
            from he_manager import HEEncryptionManager
            self._he_manager = HEEncryptionManager(poly_modulus_degree=8192)
            self._public_context_bytes = self._he_manager.get_public_context()
        return self._he_manager

    # ── 预加密中心点 (可选, 减少实时加密开销) ──

    def pre_encrypt_centroids(self):
        """预加密所有簇中心点 (客户端操作, 一次性)"""
        he_mgr = self._get_he_manager()
        t0 = time.time()
        norms = np.linalg.norm(self.centroids, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        normalized = self.centroids / norms

        encrypted = he_mgr.encrypt_vectors_batch(
            [normalized[i] for i in range(self.n_centroids)],
            normalize=False,  # 已经归一化
            show_progress=False,
        )
        for i, cid in enumerate(self.cluster_ids):
            self._encrypted_centroids[cid] = encrypted[i]

        elapsed = (time.time() - t0) * 1000
        logger.info(f"预加密 {len(encrypted)} 个中心点完成 ({elapsed:.1f}ms)")

    # ── 两阶段粗筛核心 ──

    def coarse_search(
        self,
        query_vector: np.ndarray,             # 明文查询向量 (1024-dim)
        top_k: int = 4,                       # 最终返回的候选簇数
        h_ef_search: Optional[int] = None,    # HNSW ef 覆盖值
        use_pre_encrypted: bool = False,       # 是否使用预加密中心点
    ) -> Tuple[List[Tuple[int, float, int]], Dict]:
        """两阶段粗筛: HNSW ANN → CKKS HE

        Args:
            query_vector: 明文查询向量
            top_k: 返回候选簇数
            h_ef_search: HNSW ef 覆盖
            use_pre_encrypted: True=跳过实时加密,使用预加密中心点

        Returns:
            tuple: (
                [(cluster_id, he_score, n_chunks), ...],   ← 按HE分降序
                metrics                                       ← 性能指标
            )
        """
        if self._hnsw_index is None:
            raise ValueError("HNSW 索引未构建")

        t_total = time.time()
        he_mgr = self._get_he_manager()

        # L2 归一化查询向量
        q_norm = np.linalg.norm(query_vector)
        if q_norm > 0:
            query_vector = query_vector / q_norm

        # ================================================================
        #  阶段 1: HNSW 近似最近邻 → Top-N 候选簇号
        # ================================================================
        t_hnsw = time.time()

        if h_ef_search is not None:
            self._hnsw_index.hnsw.efSearch = h_ef_search

        # HNSW 搜索: ef_search 决定了搜索的广度
        # 取 top_k * 2 保证 HE 阶段有足够的候选
        h_ef = h_ef_search or self.hnsw_ef_search
        hnsw_k = min(top_k * 2, self.n_centroids)
        distances, indices = self._hnsw_index.search(
            query_vector.astype(np.float32).reshape(1, -1), hnsw_k
        )

        candidate_clusters = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0:  # faiss 无效索引
                break
            cid = self._faiss_to_cluster.get(int(idx))
            if cid is not None:
                candidate_clusters.append({
                    "cid": cid,
                    "hnsw_distance": float(dist),
                    "n_chunks": self.cluster_sizes[cid] if cid < len(self.cluster_sizes) else 0,
                })

        hnsw_time = (time.time() - t_hnsw) * 1000

        logger.info(
            f"阶段1 HNSW完成: {len(candidate_clusters)} 候选簇 "
            f"(ef={h_ef}, {hnsw_time:.1f}ms)"
        )

        # ================================================================
        #  阶段 2: CKKS 密文内积 → 候选簇精确相似度
        # ================================================================
        t_he = time.time()

        # 加密查询向量 (客户端)
        import tenseal as ts
        enc_qvec = ts.ckks_vector(he_mgr.context, query_vector.astype(np.float32))

        # 服务端上下文 (仅公钥)
        server_ctx = ts.context_from(self._public_context_bytes)

        he_scores = []
        for cand in candidate_clusters:
            cid = cand["cid"]

            if use_pre_encrypted and cid in self._encrypted_centroids:
                # 使用预加密的中心点
                enc_cent = ts.ckks_vector_from(
                    server_ctx, self._encrypted_centroids[cid]
                )
            else:
                # 实时加密中心点 (服务端无解密能力, 这里模拟客户端加密)
                cent_vec = self.centroids[cid]
                cent_norm = np.linalg.norm(cent_vec)
                if cent_norm > 0:
                    cent_vec = cent_vec / cent_norm
                enc_cent = ts.ckks_vector(he_mgr.context, cent_vec.astype(np.float32))

            # CKKS 密文内积 (服务端计算)
            enc_score = enc_cent.dot(enc_qvec)
            score_val = float(enc_score.decrypt()[0])

            he_scores.append({
                "cid": cid,
                "hnsw_distance": cand["hnsw_distance"],
                "he_score": score_val,
                "n_chunks": cand["n_chunks"],
            })

        he_time = (time.time() - t_he) * 1000

        logger.info(
            f"阶段2 CKKS完成: {len(he_scores)} 次密文内积 "
            f"({he_time:.1f}ms)"
        )

        # ================================================================
        #  排序 + 汇总
        # ================================================================
        he_scores.sort(key=lambda x: x["he_score"], reverse=True)
        top_results = [
            (s["cid"], s["he_score"], s["n_chunks"])
            for s in he_scores[:top_k]
        ]

        total_time = (time.time() - t_total) * 1000
        total_candidate_chunks = sum(s["n_chunks"] for s in he_scores[:top_k])

        metrics = {
            "total_time_ms": round(total_time, 1),
            "hnsw_time_ms": round(hnsw_time, 1),
            "he_time_ms": round(he_time, 1),
            "hnsw_candidates": len(candidate_clusters),
            "he_computations": len(he_scores),
            "top_k": top_k,
            "total_candidate_chunks": total_candidate_chunks,
            "ef_search": h_ef,
            "he_per_call_ms": round(he_time / max(1, len(he_scores)), 2) if he_scores else 0,
        }

        return top_results, metrics


# ============================================================
# 对比: 全量 HE 暴力搜索 (作为 baseline)
# ============================================================
def brute_force_he_search(
    centroids: np.ndarray,
    cluster_ids: List[int],
    query_vector: np.ndarray,
    top_k: int = 4,
) -> Tuple[List[Tuple[int, float, int]], float]:
    """全量 CKKS 内积搜索 (所有中心点, 无 HNSW 预筛选)

    Returns:
        (results, total_time_ms)
    """
    import tenseal as ts
    from he_manager import HEEncryptionManager

    t0 = time.time()
    he_mgr = HEEncryptionManager(poly_modulus_degree=8192)

    q_norm = np.linalg.norm(query_vector)
    if q_norm > 0:
        query_vector = query_vector / q_norm

    enc_qvec = ts.ckks_vector(he_mgr.context, query_vector.astype(np.float32))

    all_scores = []
    for i, cid in enumerate(cluster_ids):
        cv = centroids[i]
        c_norm = np.linalg.norm(cv)
        if c_norm > 0:
            cv = cv / c_norm
        enc_c = ts.ckks_vector(he_mgr.context, cv.astype(np.float32))
        enc_s = enc_c.dot(enc_qvec)
        all_scores.append((cid, float(enc_s.decrypt()[0])))

    all_scores.sort(key=lambda x: x[1], reverse=True)
    elapsed = (time.time() - t0) * 1000

    return all_scores[:top_k], elapsed


# ============================================================
# 测试
# ============================================================
if __name__ == "__main__":
    print()
    print("=" * 72)
    print("  HNSW + CKKS 两阶段粗筛测试")
    print("=" * 72)

    np.random.seed(42)
    DIM = 1024
    N_CENTROIDS = 12  # 12 个簇

    # 构建模拟聚类中心 (企业知识库风格)
    section_centers = {
        "公司概况": 0,
        "产品技术": 1,
        "财务数据": 2,
        "人力资源": 3,
        "信息安全": 4,
        "重点项目": 5,
        "合规法务": 6,
    }

    centroids = np.zeros((N_CENTROIDS, DIM), dtype=np.float32)
    cluster_ids = list(range(N_CENTROIDS))
    cluster_sizes = [3, 5, 5, 3, 5, 5, 4, 4, 3, 5, 4, 4]  # 模拟每簇块数

    section_labels = []
    for i in range(N_CENTROIDS):
        seed = (i // 2) * 100  # 同专题的中心点接近
        np.random.seed(seed + i)
        base = np.random.randn(DIM).astype(np.float32) * 0.5
        np.random.seed(seed)
        center = np.random.randn(DIM).astype(np.float32)
        centroids[i] = center * 0.5 + base * 0.3 + np.random.randn(DIM).astype(np.float32) * 0.1
        sec_idx = min(i % len(section_centers), len(section_centers) - 1)
        section_labels.append(f"簇{i}-{'公司/产品/财务/人力/安全/项目/合规'.split('/')[sec_idx]}")

    # 归一化
    centroids = centroids / (np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-8)

    # ================================================================
    # 构建 HNSW 索引
    # ================================================================
    print()
    print("  [1] 构建 HNSW 候选索引...")
    searcher = HNSWCoarseSearcher(
        centroids=centroids,
        cluster_ids=cluster_ids,
        cluster_sizes=cluster_sizes,
        hnsw_M=16,
        hnsw_ef_construction=100,
    )

    stats = searcher.get_hnsw_stats()
    print(f"       节点数: {stats['total_nodes']} | 维度: {stats['dim']}")
    print(f"       M={stats['M']} ef_construction={stats['ef_construction']}")

    # 模拟三个查询
    QUERIES = [
        ("财务查询: 营业收入净利润", 2),   # 目标: 财务数据簇
        ("研发查询: AI中台联邦学习", 1),    # 目标: 产品技术簇
        ("高管查询: 新加坡战略项目", 5),    # 目标: 重点项目簇
    ]

    for q_text, target_section in QUERIES:
        print()
        print("=" * 72)
        print(f"  查询: \"{q_text}\" (预期命中: section {target_section})")
        print("=" * 72)

        # 生成查询向量 (模拟 BGE-M3)
        q_hash = sum(ord(c) * (i + 1) for i, c in enumerate(q_text))
        np.random.seed(q_hash)
        query_vec = np.random.randn(DIM).astype(np.float32) * 0.3
        query_vec[target_section * 100: target_section * 100 + 100] += 0.5

        # ── 全量 HE brute-force (基线) ──
        print()
        print("  [Baseline] 全量 HE 暴力搜索...")
        bf_results, bf_time = brute_force_he_search(
            centroids, cluster_ids, query_vec, top_k=4
        )

        searcher.set_search_precision(ef=32)

        print()
        print("  +-- 对比结果 -------------------------------------------------+")
        print(f"  | {'方法':<20s} {'耗时':>10s} {'HE次数':>8s} {'Top-1 簇':>10s} {'候选块数':>8s} |")
        print(f"  | {'─'*20} {'─'*10} {'─'*8} {'─'*10} {'─'*8} |")

        # 全量 HE
        bf_chunks = sum(cluster_sizes[c[0]] for c in bf_results)
        print(f"  | {'全量 HE 暴力':<18s} {bf_time:>9.1f}ms {N_CENTROIDS:>7d} "
              f"{bf_results[0][0]:>9d} {bf_chunks:>8d} |")

        print(f"  | {'全量HE排名':<18s} {' ':>10s} {' ':>8s} ", end="")
        for r in bf_results:
            print(f"C-{r[0]}({r[1]:.4f}) ", end="")
        print("|")

        print(f"  | {'─'*20} {'─'*10} {'─'*8} {'─'*10} {'─'*8} |")

        metrics = searcher.coarse_search(query_vec, top_k=4)

        print()
        print(f"  +-- HNSW 图结构 -------------------------------------------------+")
        print(f"  |  节点={(len(centroids))} | M={stats['M']} | ef_construction={stats['ef_construction']} | dim={stats['dim']}          |")
        print(f"  +-- 两阶段粗筛流程 -------------------------------------------------+")
        print(f"  |                                                                          |")
        print(f"  |  query_vector (1024-dim)                                                |")
        print(f"  |      |                                                                   |")
        print(f"  |      +-- [阶段1] HNSW.approx_search(ef=32) → {N_CENTROIDS} 节点导航      |")
        print(f"  |      |    分层图遍历: L_max → ... → L_0 逐层下降                         |")
        print(f"  |      |    → top_k*2 候选簇号                                            |")
        print(f"  |      |                                                                   |")
        print(f"  |      +-- [阶段2] CKKS.enc_dot(query, centroid_i) for i in candidates    |")
        print(f"  |      |    密文内积 → 客户端解密分数                                       |")
        print(f"  |      |    → 候选簇粗筛得分 + 候选知识块数量                                |")
        print(f"  |      |                                                                   |")
        print(f"  |      → TOP-K 候选簇返回                                                  |")
        print(f"  +--------------------------------------------------------------------------+")

        print()
        print("=" * 72)
        print("  测试完成")
        print("=" * 72)
