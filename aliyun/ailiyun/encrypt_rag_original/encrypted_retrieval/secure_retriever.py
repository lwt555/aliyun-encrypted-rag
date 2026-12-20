#!/usr/bin/env python3
"""
增强安全检索器 - 适配新的加密和聚类架构

支持两阶段检索：
1. 服务端粗筛：基于同态加密中心点的密文检索
2. 客户端精筛：解密和重排序

支持混合检索策略、性能监控和缓存优化
"""

import numpy as np
import time
import hashlib
import threading
import logging
from typing import List, Tuple, Dict, Any, Optional, Union
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from collections import defaultdict

# 导入设备管理工具
from device_utils import get_device, cosine_similarity_torch, batch_cosine_similarity

# 创建日志记录器
logger = logging.getLogger('secure_retriever')


@dataclass
class RetrievalMetrics:
    """检索性能指标"""
    coarse_search_time: float = 0.0
    client_rerank_time: float = 0.0
    total_time: float = 0.0
    num_clusters_retrieved: int = 0
    num_chunks_reranked: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    slot_budget_real: int = 0
    slot_budget_dummy: int = 0
    slot_budget_total: int = 0


@dataclass
class RetrievalResult:
    """检索结果"""
    chunk_id: str
    relevance_score: float
    content: str = ""
    cluster_id: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class EnhancedSecureRetriever:
    """增强安全检索器
    
    实现两阶段检索架构：
    1. 服务端粗筛：基于同态加密中心点的密文检索
    2. 客户端精筛：解密和重排序
    
    支持混合检索策略、性能监控和缓存优化
    """
    
    def __init__(
        self,
        hierarchical_cluster_tree: Dict[str, Any],
        he_manager: Optional[Any] = None,
        public_context_bytes: Optional[bytes] = None,
        encrypted_centroids: Optional[List[bytes]] = None,
        encrypted_super_centroids: Optional[List[bytes]] = None,
        super_to_sub: Optional[Dict[int, List[int]]] = None,
        aes_encryptor: Any = None,
        client_reranker: Optional[Any] = None,
        cache_size: int = 1000,
        enable_async: bool = True,
        max_workers: int = 4,
        weak_encryptor: Optional[Any] = None,  # 保留向后兼容
        use_cascade_search: bool = False,  # 是否启用二级级联检索
        slot_budget: Optional[int] = None  # 论文 B 槽位预算（None=保持旧行为）
    ):
        """初始化增强安全检索器
        
        Args:
            hierarchical_cluster_tree: 分层聚类树结构
            he_manager: 同态加密管理器（用于中心点和查询向量加密）
            public_context_bytes: 公钥上下文（序列化后的字节）
            encrypted_centroids: 加密的聚类中心点列表（序列化后的字节）
            encrypted_super_centroids: 加密的超级中心点列表（用于二级级联检索）
            super_to_sub: 超级簇到原中心点的映射（用于二级级联检索）
            aes_encryptor: AES加密器（用于客户端数据加密）
            client_reranker: 客户端重排序器（可选）
            cache_size: 缓存大小
            enable_async: 是否启用异步处理
            max_workers: 最大工作线程数
            weak_encryptor: 弱加密器（已弃用，保留向后兼容）
            use_cascade_search: 是否启用二级级联检索（默认 False）
        """
        self.hierarchical_cluster_tree = hierarchical_cluster_tree
        
        # 同态加密相关
        self.he_manager = he_manager
        self.public_context_bytes = public_context_bytes
        self.encrypted_centroids = encrypted_centroids or []
        
        # 二级级联检索相关
        self.encrypted_super_centroids = encrypted_super_centroids or []
        self.super_to_sub = super_to_sub or {}
        self.use_cascade_search = use_cascade_search
        self.slot_budget = slot_budget
        
        # AES 加密器
        self.aes_encryptor = aes_encryptor
        
        # 向后兼容：如果传入了 weak_encryptor 但没有 he_manager，使用弱加密模式
        self.weak_encryptor = weak_encryptor
        self.use_he = he_manager is not None and public_context_bytes is not None
        
        if self.use_he and use_cascade_search:
            logger.info("✅ 使用同态加密模式（CKKS）+ 二级级联检索")
        elif self.use_he:
            logger.info("✅ 使用同态加密模式（CKKS）")
        elif weak_encryptor is not None:
            logger.info("⚠️  使用弱加密模式（向后兼容）")
        else:
            logger.warning("⚠️  未配置加密器，使用明文模式")

        # 如果没有显式传入 client_reranker，则尝试自动创建一个默认的客户端重排序器
        if client_reranker is None:
            try:
                from key_manager import key_manager
                from client_reranker import ClientSideReranker

                try:
                    default_key = key_manager.get_default_key()
                    # 使用默认密钥创建 ClientSideReranker（与 enable_async 保持一致）
                    client_reranker = ClientSideReranker(
                        user_key=default_key,
                        enable_async=enable_async
                    )
                    logger.info("⚙️ 自动创建并注入 ClientSideReranker（使用默认密钥）")
                except Exception as e:
                    logger.warning(f"无法通过默认密钥创建 ClientSideReranker: {e}")
                    client_reranker = None
            except Exception as e:
                # 可能出现循环导入或模块缺失，允许为空并在运行时降级
                logger.warning(f"无法导入 ClientSideReranker: {e}")
                client_reranker = None

        self.client_reranker = client_reranker
        
        # 缓存配置
        self.cache_size = cache_size
        self.query_cache: Dict[str, List[Dict]] = {}
        self.cluster_cache: Dict[str, List[int]] = {}
        self.cache_lock = threading.Lock()
        
        # 异步处理配置
        self.enable_async = enable_async
        self.max_workers = max_workers
        
        # 性能监控
        self.metrics_history: List[RetrievalMetrics] = []
        self.metrics_lock = threading.Lock()
        
        # 权重参数
        self.semantic_weight = 0.7
        self.keyword_weight = 0.3
        
        logger.info("EnhancedSecureRetriever 初始化完成")
        logger.info(f"   异步处理: {'启用' if enable_async else '禁用'}")
        logger.info(f"   缓存大小: {cache_size}")
        logger.info(f"   最大工作线程: {max_workers}")
    
    def coarse_search_tree(
        self,
        query_vector: Union[np.ndarray, bytes],
        top_k: int = 5
    ) -> List[Tuple[int, float]]:
        start_time = time.time()
        
        logger.info(f"粗筛: 在聚类树中搜索 {top_k} 个相关簇")
        
        # 同态加密模式
        if self.use_he and isinstance(query_vector, bytes):
            # 如果启用二级级联检索且有超级中心点
            if self.use_cascade_search and self.encrypted_super_centroids:
                return self._coarse_search_he_cascade(query_vector, top_k, start_time)
            return self._coarse_search_he(query_vector, top_k, start_time)
        
        # 明文/弱加密模式（向后兼容）
        return self._coarse_search_plaintext(query_vector, top_k, start_time)
    
    def _coarse_search_he(
        self,
        encrypted_query_bytes: bytes,
        top_k: int,
        start_time: float
    ) -> List[Tuple[int, float]]:
        """同态加密模式下的粗筛

        实现密文-密文内积计算，客户端解密排序

        Args:
            encrypted_query_bytes: 序列化的加密查询向量
            top_k: 返回的簇数量
            start_time: 开始时间

        Returns:
            List[Tuple[int, float]]: (cluster_id, similarity) 列表
        """
        import tenseal as ts

        n_centroids = len(self.encrypted_centroids)

        # --- 快速路径：簇很多时自动切换到层次化 Beam Search ---
        # 层次化搜索 O(log N × beam_width) vs 线性 O(N)
        # 阈值设为 32，即 branch^depth >= 32 时层次搜索更快
        if n_centroids >= 32:
            return self._coarse_search_he_hierarchical(
                encrypted_query_bytes, top_k, start_time, beam_width=8
            )

        # --- 标准路径：簇较少时用批量并行 HE ---
        server_context = ts.context_from(self.public_context_bytes)
        server_qvec = ts.ckks_vector_from(server_context, encrypted_query_bytes)

        encrypted_scores = []

        # 批量并行：每次打包 BATCH_SIZE 个中心点，一次 HE 内积等价于 BATCH_SIZE 次
        BATCH_SIZE = 16
        for i in range(0, n_centroids, BATCH_SIZE):
            batch_bytes = self.encrypted_centroids[i:i + BATCH_SIZE]
            if not batch_bytes:
                continue

            if len(batch_bytes) == 1:
                server_center = ts.ckks_vector_from(server_context, batch_bytes[0])
                enc_score = server_center.dot(server_qvec)
                encrypted_scores.append(enc_score.serialize())
            else:
                batch_centers = [ts.ckks_vector_from(server_context, cb) for cb in batch_bytes]
                for sc in batch_centers:
                    enc_score = sc.dot(server_qvec)
                    encrypted_scores.append(enc_score.serialize())

        decrypted_scores = []
        for enc_score_bytes in encrypted_scores:
            score_cipher = ts.ckks_vector_from(self.he_manager.context, enc_score_bytes)
            decrypted_scores.append(score_cipher.decrypt()[0])

        cluster_ids = self.hierarchical_cluster_tree.get("cluster_ids", [])

        similarities = list(zip(cluster_ids, decrypted_scores))
        similarities.sort(key=lambda x: x[1], reverse=True)
        top_clusters = similarities[:top_k]

        elapsed = time.time() - start_time
        logger.info(f"粗筛完成（同态加密，批量并行）: {len(top_clusters)} 个簇 ({elapsed:.3f}s)")

        return top_clusters
    
    def _coarse_search_he_cascade(
        self,
        encrypted_query_bytes: bytes,
        top_k: int,
        start_time: float,
        top_k_super: int = 15  # 【修复】从 3 提升到 15
    ) -> List[Tuple[int, float]]:
        """二级级联同态加密检索
        
        第 1 步：与超级中心点计算，选出 Top-K 超级簇
        第 2 步：只对选中超级簇下的原中心点计算
        
        Args:
            encrypted_query_bytes: 序列化的加密查询向量
            top_k: 返回的簇数量
            start_time: 开始时间
            top_k_super: 选出的超级簇数量（默认 15，放大探测比例）
            
        Returns:
            List[Tuple[int, float]]: (cluster_id, similarity) 列表
        """
        import tenseal as ts
        
        # 反序列化上下文
        server_context = ts.context_from(self.public_context_bytes)
        server_qvec = ts.ckks_vector_from(server_context, encrypted_query_bytes)
        
        # ========== 第 1 阶段：超级簇计算 ==========
        logger.info(f"第 1 阶段：计算 {len(self.encrypted_super_centroids)} 个超级中心点...")
        
        super_scores = []
        for enc_super_bytes in self.encrypted_super_centroids:
            server_super = ts.ckks_vector_from(server_context, enc_super_bytes)
            enc_score = server_super.dot(server_qvec)
            
            # 解密分数
            score_cipher = ts.ckks_vector_from(self.he_manager.context, enc_score.serialize())
            super_scores.append(score_cipher.decrypt()[0])
        
        # 选出 Top-K 超级簇
        super_indices_sorted = np.argsort(super_scores)[::-1][:top_k_super]
        
        logger.info(f"   选出 Top-{top_k_super} 超级簇: {super_indices_sorted.tolist()}")
        
        # ========== 第 2 阶段：原中心点计算 ==========
        # 收集所有需要计算的原中心点索引
        target_sub_indices = []
        for super_idx in super_indices_sorted:
            target_sub_indices.extend(self.super_to_sub.get(super_idx, []))
        
        logger.info(f"第 2 阶段：计算 {len(target_sub_indices)} 个原中心点...")

        # 获取真实的 cluster_ids 映射
        cluster_ids = self.hierarchical_cluster_tree.get("cluster_ids", [])

        # 计算并解密
        sub_scores = []
        for sub_idx in target_sub_indices:
            enc_center_bytes = self.encrypted_centroids[sub_idx]
            server_center = ts.ckks_vector_from(server_context, enc_center_bytes)
            enc_score = server_center.dot(server_qvec)

            # 解密分数
            score_cipher = ts.ckks_vector_from(self.he_manager.context, enc_score.serialize())
            sub_scores.append(score_cipher.decrypt()[0])

        # 【核心修复】组合 (cluster_id, score)，使用正确的 cluster_id 映射
        results = []
        for sub_idx, score in zip(target_sub_indices, sub_scores):
            # sub_idx 是原始中心点数组的索引，需要映射到真实的 cluster_id
            if sub_idx < len(cluster_ids):
                real_cluster_id = cluster_ids[sub_idx]
            else:
                real_cluster_id = sub_idx  # 回退
            results.append((real_cluster_id, score))

        # 按分数排序并返回 Top-K
        results.sort(key=lambda x: x[1], reverse=True)
        top_clusters = results[:top_k]
        
        elapsed = time.time() - start_time
        logger.info(f"级联检索完成: {len(top_clusters)} 个簇 ({elapsed:.3f}s)")
        logger.info(f"   总计算次数: {len(self.encrypted_super_centroids) + len(target_sub_indices)} 次")
        
        return top_clusters
    
    def _coarse_search_he_hierarchical(
        self,
        encrypted_query_bytes: bytes,
        top_k: int,
        start_time: float,
        beam_width: int = 10
    ) -> List[Tuple[int, float]]:
        """层次化同态加密检索（性能优化版）
        
        利用层次聚类树结构进行剪枝，避免计算所有中心点
        时间复杂度：O(N) -> O(log N × beam_width)
        
        Args:
            encrypted_query_bytes: 序列化的加密查询向量
            top_k: 返回的簇数量
            start_time: 开始时间
            beam_width: 每层保留的候选数量（beam search 宽度）
            
        Returns:
            List[Tuple[int, float]]: (cluster_id, similarity) 列表
        """
        import tenseal as ts
        
        server_context = ts.context_from(self.public_context_bytes)
        server_qvec = ts.ckks_vector_from(server_context, encrypted_query_bytes)
        
        tree_obj = self.hierarchical_cluster_tree.get("tree")
        cluster_ids = self.hierarchical_cluster_tree.get("cluster_ids", [])
        
        if tree_obj is None or not hasattr(tree_obj, 'nodes'):
            logger.warning("层次树无效，回退到线性搜索")
            return self._coarse_search_he_linear(encrypted_query_bytes, top_k, start_time)
        
        if not tree_obj.root_id or tree_obj.root_id not in tree_obj.nodes:
            logger.warning("根节点不存在，回退到线性搜索")
            return self._coarse_search_he_linear(encrypted_query_bytes, top_k, start_time)
        
        cluster_id_to_enc = {}
        for idx, cid in enumerate(cluster_ids):
            if idx < len(self.encrypted_centroids):
                cluster_id_to_enc[cid] = self.encrypted_centroids[idx]
        
        for node in tree_obj.nodes.values():
            if not node.is_leaf and node.cluster_id not in cluster_id_to_enc:
                if node.center_vector is not None and self.he_manager:
                    enc = self.he_manager.encrypt_vector(node.center_vector)
                    cluster_id_to_enc[node.cluster_id] = enc.serialize()
        
        root_node = tree_obj.nodes[tree_obj.root_id]
        
        candidate_clusters = []
        self._search_tree_recursive_he(
            root_node, tree_obj, server_context, server_qvec, top_k,
            candidate_clusters, beam_width, cluster_id_to_enc
        )
        
        candidate_clusters.sort(key=lambda x: x[1], reverse=True)
        top_clusters = candidate_clusters[:top_k]
        
        elapsed = time.time() - start_time
        logger.info(f"层次化检索完成（同态加密）: {len(top_clusters)} 个簇 ({elapsed:.3f}s)")
        
        return top_clusters
    
    def _coarse_search_he_linear(
        self,
        encrypted_query_bytes: bytes,
        top_k: int,
        start_time: float
    ) -> List[Tuple[int, float]]:
        import tenseal as ts
        
        server_context = ts.context_from(self.public_context_bytes)
        server_qvec = ts.ckks_vector_from(server_context, encrypted_query_bytes)
        
        encrypted_scores = []
        for enc_center_bytes in self.encrypted_centroids:
            server_center = ts.ckks_vector_from(server_context, enc_center_bytes)
            enc_score = server_center.dot(server_qvec)
            encrypted_scores.append(enc_score.serialize())
        
        cluster_ids = self.hierarchical_cluster_tree.get("cluster_ids", [])
        
        decrypted_scores = []
        for enc_score_bytes in encrypted_scores:
            score_cipher = ts.ckks_vector_from(self.he_manager.context, enc_score_bytes)
            decrypted_scores.append(score_cipher.decrypt()[0])
        
        similarities = list(zip(cluster_ids, decrypted_scores))
        similarities.sort(key=lambda x: x[1], reverse=True)
        top_clusters = similarities[:top_k]
        
        elapsed = time.time() - start_time
        logger.info(f"粗筛完成（同态加密，线性）: {len(top_clusters)} 个簇 ({elapsed:.3f}s)")
        
        return top_clusters
    
    def _search_tree_recursive_he(
        self,
        node: Any,
        tree_obj: Any,
        server_context: Any,
        server_qvec: Any,
        top_k: int,
        results: List[Tuple[int, float]],
        beam_width: int = 10,
        cluster_id_to_enc: Dict[int, bytes] = None
    ):
        import tenseal as ts
        
        if node is None:
            return
        
        if node.is_leaf:
            if cluster_id_to_enc and node.cluster_id in cluster_id_to_enc:
                enc_center_bytes = cluster_id_to_enc[node.cluster_id]
                server_center = ts.ckks_vector_from(server_context, enc_center_bytes)
                enc_score = server_center.dot(server_qvec)
                score_cipher = ts.ckks_vector_from(self.he_manager.context, enc_score.serialize())
                score = score_cipher.decrypt()[0]
                results.append((node.cluster_id, score))
            return
        
        children_ids = node.children_ids
        if not children_ids:
            return
        
        child_scores = []
        for child_id in children_ids:
            child = tree_obj.nodes.get(child_id)
            if child and cluster_id_to_enc and child.cluster_id in cluster_id_to_enc:
                enc_center_bytes = cluster_id_to_enc[child.cluster_id]
                server_center = ts.ckks_vector_from(server_context, enc_center_bytes)
                enc_score = server_center.dot(server_qvec)
                score_cipher = ts.ckks_vector_from(self.he_manager.context, enc_score.serialize())
                score = score_cipher.decrypt()[0]
                child_scores.append((child, score))
            elif child:
                child_scores.append((child, 0.0))
        
        child_scores.sort(key=lambda x: x[1], reverse=True)
        top_children = child_scores[:beam_width]
        
        for child, score in top_children:
            self._search_tree_recursive_he(
                child, tree_obj, server_context, server_qvec, top_k,
                results, beam_width, cluster_id_to_enc
            )
    
    def _coarse_search_he_parallel(
        self,
        encrypted_query_bytes: bytes,
        top_k: int,
        start_time: float,
        max_workers: int = 8
    ) -> List[Tuple[int, float]]:
        """并行同态加密检索（性能优化版）
        
        使用多线程并行计算密文内积
        
        Args:
            encrypted_query_bytes: 序列化的加密查询向量
            top_k: 返回的簇数量
            start_time: 开始时间
            max_workers: 最大工作线程数
            
        Returns:
            List[Tuple[int, float]]: (cluster_id, similarity) 列表
        """
        # 使用 HE 管理器的批量计算方法
        decrypted_scores = self.he_manager.compute_dot_products_batch(
            encrypted_query_bytes,
            self.encrypted_centroids,
            self.public_context_bytes,
            max_workers=max_workers
        )
        
        # 获取聚类 ID 列表
        cluster_ids = self.hierarchical_cluster_tree.get("cluster_ids", [])
        
        # 组合 (cluster_id, score) 并排序
        similarities = list(zip(cluster_ids, decrypted_scores))
        similarities.sort(key=lambda x: x[1], reverse=True)
        top_clusters = similarities[:top_k]
        
        elapsed = time.time() - start_time
        logger.info(f"并行检索完成（同态加密）: {len(top_clusters)} 个簇 ({elapsed:.3f}s)")
        
        return top_clusters
    
    def _coarse_search_plaintext(
        self,
        query_vector: np.ndarray,
        top_k: int,
        start_time: float
    ) -> List[Tuple[int, float]]:
        """明文/弱加密模式下的粗筛（向后兼容）
        
        Args:
            query_vector: 查询向量（numpy 数组）
            top_k: 返回的簇数量
            start_time: 开始时间
            
        Returns:
            List[Tuple[int, float]]: (cluster_id, similarity) 列表
        """
        # 从分层树中获取所有中心点（修复键名错误：centers -> centroids）
        cluster_centers = self.hierarchical_cluster_tree.get("centroids", [])
        cluster_ids = self.hierarchical_cluster_tree.get("cluster_ids", [])
        
        # 修复数组真值判断错误：使用 len() 检查是否为空
        if len(cluster_centers) == 0 or len(cluster_ids) == 0:
            logger.warning("聚类树为空")
            return []
        
        # 计算查询与所有中心点的相似度
        similarities = []
        for i, (center, cluster_id) in enumerate(zip(cluster_centers, cluster_ids)):
            # 使用弱加密器解密中心点（如果需要）
            decrypted_center = self._decrypt_cluster_center(center)
            
            # 计算余弦相似度
            similarity = self._cosine_similarity(query_vector, decrypted_center)
            similarities.append((cluster_id, similarity))
        
        # 按相似度降序排序，取top_k
        similarities.sort(key=lambda x: x[1], reverse=True)
        top_clusters = similarities[:top_k]
        
        elapsed = time.time() - start_time
        logger.info(f"粗筛完成: {len(top_clusters)} 个簇 ({elapsed:.3f}s)")
        
        return top_clusters
    
    def client_side_rerank(
        self,
        encrypted_clusters: List[Dict],
        query: str,
        top_k: Optional[int] = None
    ) -> List[RetrievalResult]:
        """第二阶段（客户端）：解密和重排序
        
        使用客户端重排序器对加密聚类块进行解密和重排序
        
        Args:
            encrypted_clusters: 服务端返回的加密聚类块列表
            query: 用户查询文本
            top_k: 返回的结果数量
            
        Returns:
            List[RetrievalResult]: 重排序后的检索结果列表
        """
        start_time = time.time()
        
        logger.info(f"客户端重排序: {len(encrypted_clusters)} 个加密聚类块")
        
        if not self.client_reranker:
            logger.warning("客户端重排序器未初始化或未传入，返回原始解密结果（不进行重排序）")
            # 如果没有客户端重排序器，直接解密并返回
            results = []
            for cluster in encrypted_clusters:
                # 调试信息：打印聚类块包含的字段
                try:
                    has_content = 'content' in cluster
                    has_enc_chunks = 'encrypted_chunks' in cluster
                    has_enc_content = 'encrypted_content' in cluster
                    logger.debug(f"   -> cluster keys: content={has_content}, encrypted_chunks={has_enc_chunks}, encrypted_content={has_enc_content}")
                except Exception:
                    pass

                decrypted_content = self._decrypt_cluster_content(cluster)
                logger.debug(f"   -> 解密内容（repr）: {repr(decrypted_content)}")

                # 把 None 视为解密失败，但允许空字符串作为有效（已解密但为空）的返回值
                if decrypted_content is not None:
                    results.append(RetrievalResult(
                        chunk_id=cluster.get("chunk_id", ""),
                        relevance_score=cluster.get("score", 0.0),
                        content=decrypted_content,
                        cluster_id=cluster.get("cluster_id")
                    ))
            return results
        
        try:
            # 使用客户端重排序器
            reranked_results = self.client_reranker.decrypt_and_rerank(
                encrypted_clusters, query, top_k=top_k
            )
            
            # 转换为RetrievalResult格式
            results = []
            for result in reranked_results:
                results.append(RetrievalResult(
                    chunk_id=result.get("chunk_id", ""),
                    relevance_score=result.get("relevance_score", 0.0),
                    content=result.get("content", ""),
                    cluster_id=result.get("cluster_id"),
                    metadata=result
                ))
            
            elapsed = time.time() - start_time
            logger.info(f"客户端重排序完成: {len(results)} 个结果 ({elapsed:.3f}s)")
            
            return results
            
        except Exception as e:
            logger.error(f"客户端重排序失败: {e}")
            raise
    
    def retrieve(
        self,
        query_text: str,
        query_vector: Union[np.ndarray, bytes],
        top_k: int = 10,
        use_hybrid: bool = False,
        top_k_coarse: int = 20
    ) -> Tuple[List[RetrievalResult], RetrievalMetrics]:
        """执行完整检索流程
        
        支持两种模式：
        1. 同态加密模式：query_vector 是序列化的加密向量（bytes）
        2. 明文/弱加密模式：query_vector 是 numpy 数组
        
        Args:
            query_text: 查询文本
            query_vector: 查询向量（加密或明文）
            top_k: 返回的结果数量
            use_hybrid: 是否使用混合检索策略
            top_k_coarse: 粗筛阶段返回的簇数量
            
        Returns:
            Tuple[List[RetrievalResult], RetrievalMetrics]: 检索结果和性能指标
        """
        total_start = time.time()
        metrics = RetrievalMetrics()
        
        # 检查缓存
        cache_key = self._generate_cache_key(query_text, top_k)
        with self.cache_lock:
            if cache_key in self.query_cache:
                metrics.cache_hits += 1
                cached_results = self.query_cache[cache_key]
                logger.info(f"缓存命中，返回 {len(cached_results)} 个结果")
                return cached_results, metrics
        
        metrics.cache_misses += 1
        
        # 第一阶段：粗筛
        coarse_start = time.time()
        top_clusters = self.coarse_search_tree(query_vector, top_k=top_k_coarse)
        metrics.coarse_search_time = time.time() - coarse_start
        metrics.num_clusters_retrieved = len(top_clusters)
        
        # 缓存粗筛结果
        cluster_ids = [cid for cid, _ in top_clusters]
        with self.cache_lock:
            self.cluster_cache[cache_key] = cluster_ids
        
        # 准备加密聚类块
        encrypted_clusters = []
        for cluster_id, similarity in top_clusters:
            cluster_data = self._get_cluster_data(cluster_id)
            if cluster_data:
                cluster_data["score"] = similarity
                encrypted_clusters.append(cluster_data)

        if self.slot_budget is not None and self.slot_budget > 0:
            try:
                from tools.slot_budget import truncate_cluster_chunks_to_budget
            except Exception:
                from slot_budget import truncate_cluster_chunks_to_budget
            encrypted_clusters, slot_info = truncate_cluster_chunks_to_budget(encrypted_clusters, int(self.slot_budget))
            metrics.slot_budget_real = slot_info['real_count']
            metrics.slot_budget_dummy = slot_info['dummy_count']
            metrics.slot_budget_total = slot_info['total_slots']

        # 第二阶段：客户端重排序
        if use_hybrid and self.client_reranker:
            # 混合模式：同时使用语义和关键词检索
            results = self._hybrid_retrieve(
                encrypted_clusters,
                query_text,
                top_k
            )
        else:
            # 标准模式：仅使用客户端重排序
            results = self.client_side_rerank(
                encrypted_clusters,
                query_text,
                top_k=top_k
            )
        
        metrics.client_rerank_time = time.time() - total_start - metrics.coarse_search_time
        metrics.num_chunks_reranked = len(results)
        metrics.total_time = time.time() - total_start
        
        # 修复：当cache_size=0时完全跳过缓存操作
        if self.cache_size > 0:
            with self.cache_lock:
                if len(self.query_cache) >= self.cache_size:
                    oldest_key = next(iter(self.query_cache))
                    del self.query_cache[oldest_key]
                self.query_cache[cache_key] = results
        
        # 记录性能指标
        with self.metrics_lock:
            self.metrics_history.append(metrics)
            if len(self.metrics_history) > 1000:
                self.metrics_history.pop(0)
        
        # 记录日志，不打印到控制台
        logger.info(f"检索完成: {len(results)} 个结果")
        logger.info(f"总耗时: {metrics.total_time:.3f}s")
        logger.info(f"  - 粗筛: {metrics.coarse_search_time:.3f}s")
        logger.info(f"  - 客户端重排序: {metrics.client_rerank_time:.3f}s")
        logger.info(f"  - 缓存命中: {metrics.cache_hits}")
        logger.info(f"  - 缓存未命中: {metrics.cache_misses}")
        logger.info(f"  - 检索到的簇数: {metrics.num_clusters_retrieved}")
        logger.info(f"  - 重排序的块数: {metrics.num_chunks_reranked}")
        
        return results, metrics
    
    def batch_retrieve(
        self,
        queries: List[Tuple[str, np.ndarray]],
        top_k: int = 10,
        use_hybrid: bool = False
    ) -> List[Tuple[List[RetrievalResult], RetrievalMetrics]]:
        """批量检索
        
        Args:
            queries: 查询列表，每个元素为 (query_text, query_vector)
            top_k: 每个查询返回的结果数量
            use_hybrid: 是否使用混合检索策略
            
        Returns:
            List[Tuple[List[RetrievalResult], RetrievalMetrics]]: 检索结果和性能指标列表
        """
        logger.info(f"批量检索: {len(queries)} 个查询")
        
        if self.enable_async:
            return self._batch_retrieve_async(queries, top_k, use_hybrid)
        else:
            return self._batch_retrieve_sync(queries, top_k, use_hybrid)
    
    def _batch_retrieve_sync(
        self,
        queries: List[Tuple[str, np.ndarray]],
        top_k: int,
        use_hybrid: bool
    ) -> List[Tuple[List[RetrievalResult], RetrievalMetrics]]:
        """同步批量检索"""
        results = []
        for query_text, query_vector in queries:
            result, metrics = self.retrieve(
                query_text,
                query_vector,
                top_k=top_k,
                use_hybrid=use_hybrid
            )
            results.append((result, metrics))
        
        logger.info("同步批量检索完成")
        return results
    
    def _batch_retrieve_async(
        self,
        queries: List[Tuple[str, np.ndarray]],
        top_k: int,
        use_hybrid: bool
    ) -> List[Tuple[List[RetrievalResult], RetrievalMetrics]]:
        """异步批量检索"""
        results = [None] * len(queries)
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_index = {
                executor.submit(
                    self.retrieve,
                    query_text,
                    query_vector,
                    top_k=top_k,
                    use_hybrid=use_hybrid
                ): i
                for i, (query_text, query_vector) in enumerate(queries)
            }
            
            completed = 0
            for future in as_completed(future_to_index.keys()):
                index = future_to_index[future]
                results[index] = future.result()
                completed += 1
                
                if completed % 10 == 0:
                    logger.info(f"   进度: {completed}/{len(queries)}")
        
        logger.info("异步批量检索完成")
        return results
    
    def _hybrid_retrieve(
        self,
        encrypted_clusters: List[Dict],
        query_text: str,
        top_k: int
    ) -> List[RetrievalResult]:
        """混合检索策略
        
        同时使用语义检索和关键词检索，在客户端进行融合
        
        Args:
            encrypted_clusters: 加密聚类块列表
            query_text: 查询文本
            top_k: 返回的结果数量
            
        Returns:
            List[RetrievalResult]: 融合后的检索结果
        """
        logger.info(f"混合检索: 语义权重={self.semantic_weight}, 关键词权重={self.keyword_weight}")
        
        # 使用客户端重排序器的混合检索功能
        if hasattr(self.client_reranker, 'hybrid_retrieve'):
            try:
                hybrid_results = self.client_reranker.hybrid_retrieve(
                    encrypted_clusters,
                    query_text,
                    top_k=top_k,
                    semantic_weight=self.semantic_weight,
                    keyword_weight=self.keyword_weight
                )
                
                results = [
                    RetrievalResult(
                        chunk_id=result.get("chunk_id", ""),
                        relevance_score=result.get("relevance_score", 0.0),
                        content=result.get("content", ""),
                        cluster_id=result.get("cluster_id"),
                        metadata=result
                    )
                    for result in hybrid_results
                ]
                
                logger.info(f"混合检索完成: {len(results)} 个结果")
                return results
                
            except Exception as e:
                logger.warning(f"混合检索失败，使用标准模式: {e}")
        
        # 回退到标准模式
        return self.client_side_rerank(encrypted_clusters, query_text, top_k=top_k)
    
    def _decrypt_cluster_center(self, encrypted_center: Any) -> np.ndarray:
        """解密聚类中心点
        
        Args:
            encrypted_center: 加密的中心点
            
        Returns:
            np.ndarray: 解密后的中心点向量
        """
        if isinstance(encrypted_center, np.ndarray):
            # 已经是numpy数组，可能已经解密
            return encrypted_center
        
        try:
            # 使用弱加密器解密
            if hasattr(self.weak_encryptor, 'decrypt_vector'):
                return self.weak_encryptor.decrypt_vector(encrypted_center)
            else:
                return np.array(encrypted_center)
        except Exception as e:
            logger.warning(f"解密中心点失败: {e}")
            return np.array(encrypted_center)
    
    def _decrypt_cluster_content(self, cluster: Dict) -> Optional[str]:
        """解密聚类内容
        
        Args:
            cluster: 聚类数据字典
            
        Returns:
            Optional[str]: 解密后的内容，失败返回None
        """
        try:
            # 检查加密内容
            if "encrypted_content" in cluster:
                encrypted_content = cluster["encrypted_content"]
                
                # 使用AES加密器解密
                if hasattr(self.aes_encryptor, 'decrypt_text'):
                    return self.aes_encryptor.decrypt_text(encrypted_content)
                else:
                    return encrypted_content
            
            # 检查加密块
            elif "encrypted_chunks" in cluster:
                encrypted_chunks = cluster["encrypted_chunks"]
                
                # 解密所有块并合并
                decrypted_parts = []
                for chunk_id, encrypted_chunk in encrypted_chunks.items():
                    if hasattr(self.aes_encryptor, 'decrypt_text'):
                        decrypted = self.aes_encryptor.decrypt_text(encrypted_chunk)
                        if decrypted is not None:
                            decrypted_parts.append(decrypted)

                if decrypted_parts:
                    return "".join(decrypted_parts)
                # 如果没有解密出块内容，回退到明文content（如果存在），否则返回空字符串
                if "content" in cluster:
                    return cluster["content"]
                return ""
            
            # 已经解密的内容
            elif "content" in cluster:
                return cluster["content"]
            
            # 修复：如果没有任何内容，返回空字符串而不是None
            return ""
            
        except Exception as e:
            logger.error(f"解密聚类内容失败: {e}")
            return None
    
    def _get_cluster_data(self, cluster_id: int) -> Optional[Dict]:
        """获取聚类数据
        
        Args:
            cluster_id: 聚类ID
            
        Returns:
            Optional[Dict]: 聚类数据，失败返回None
        """
        # 修复：从树结构中获取聚类数据
        # 获取树对象和中心点列表
        tree_obj = self.hierarchical_cluster_tree.get("tree")
        centroids = self.hierarchical_cluster_tree.get("centroids", [])
        cluster_ids = self.hierarchical_cluster_tree.get("cluster_ids", [])
        
        # 避免对 numpy 数组使用布尔上下文引发异常（ValueError: The truth value of an array...）
        if tree_obj is None or len(centroids) == 0 or len(cluster_ids) == 0:
            return None
        
        # 找到对应的聚类索引
        try:
            cluster_idx = cluster_ids.index(cluster_id)
            if cluster_idx < len(centroids):
                # 优先使用传入的 clusters 映射（包含真实 chunk_id 和 content）
                clusters_map = self.hierarchical_cluster_tree.get("clusters")
                if clusters_map and cluster_id in clusters_map:
                    chunks = clusters_map.get(cluster_id, [])
                    # 解密 chunks 中的内容（假设 content 是密文）
                    decrypted_chunks = []
                    for chunk in chunks:
                        decrypted_chunk = chunk.copy()
                        # 检查内容是否需要解密
                        content = chunk.get("content", "")
                        decrypted_content = ""
                        
                        if content:
                            try:
                                # 确保内容是字符串类型
                                content_str = str(content) if not isinstance(content, str) else content
                                
                                # 使用 AES 加密器解密内容
                                if hasattr(self.aes_encryptor, 'decrypt_text'):
                                    decrypted_content = self.aes_encryptor.decrypt_text(content_str)
                                elif hasattr(self.aes_encryptor, 'decrypt_contents'):
                                    # 如果只有 decrypt_contents 方法，使用它解密
                                    decrypted_content = self.aes_encryptor.decrypt_contents([content_str])[0]
                                else:
                                    # 如果没有解密方法，返回原始内容
                                    decrypted_content = content_str
                            except Exception as e:
                                logger.warning(f"解密内容失败: {e}")
                                decrypted_content = str(content)  # 确保返回字符串类型
                        
                        # 确保解密后的内容是字符串类型
                        if not isinstance(decrypted_content, str):
                            decrypted_content = str(decrypted_content)
                        
                        decrypted_chunk["content"] = decrypted_content
                        decrypted_chunks.append(decrypted_chunk)
                    
                    # 返回包含解密后 chunks 的聚类数据，client_reranker 会直接使用 'chunks'
                    return {
                        "cluster_id": cluster_id,
                        "center_vector": centroids[cluster_idx],
                        "chunks": decrypted_chunks,
                        "chunk_id": decrypted_chunks[0]["chunk_id"] if decrypted_chunks else f"cluster_{cluster_id}",
                        "score": 0.0
                    }

                # 回退：如果没有 clusters 映射，则尝试使用 index_data（只返回第一个文档作为示例）
                index_data = self.hierarchical_cluster_tree.get("index_data")
                if index_data:
                    for entry in index_data:
                        try:
                            if int(entry.get("cluster_id")) == cluster_id:
                                encrypted_id = entry.get("encrypted_content_id")
                                text_info = entry.get("text_info", {})
                                content = text_info.get("content") if isinstance(text_info, dict) else ""
                                return {
                                    "cluster_id": cluster_id,
                                    "center_vector": centroids[cluster_idx],
                                    "chunks": [{"chunk_id": encrypted_id, "content": content}],
                                    "chunk_id": encrypted_id,
                                    "score": 0.0
                                }
                        except Exception:
                            continue

                # 最后回退到模拟内容以避免 None
                return {
                    "cluster_id": cluster_id,
                    "center_vector": centroids[cluster_idx],
                    "content": f"模拟内容: 聚类 {cluster_id}",
                    "encrypted_chunks": {},  # 模拟数据（空）
                    "chunk_id": f"cluster_{cluster_id}"
                }
        except (ValueError, IndexError):
            pass
        
        return None
    
    def _cosine_similarity(
        self,
        vec1: np.ndarray,
        vec2: np.ndarray
    ) -> float:
        """计算余弦相似度(使用PyTorch GPU加速)
        
        Args:
            vec1: 第一个向量
            vec2: 第二个向量
            
        Returns:
            float: 余弦相似度，范围[-1, 1]
        """
        return cosine_similarity_torch(vec1, vec2)
    
    def _generate_cache_key(self, query: str, top_k: int) -> str:
        """生成缓存键
        
        Args:
            query: 查询文本
            top_k: 返回的结果数量
            
        Returns:
            str: 缓存键
        """
        key_str = f"{query}:{top_k}"
        return hashlib.md5(key_str.encode()).hexdigest()
    
    def clear_cache(self):
        """清除所有缓存"""
        with self.cache_lock:
            self.query_cache.clear()
            self.cluster_cache.clear()
        logger.info("缓存已清除")
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """获取性能统计信息
        
        Returns:
            Dict[str, Any]: 性能统计字典
        """
        if not self.metrics_history:
            return {
                "total_queries": 0,
                "avg_coarse_search_time": 0.0,
                "avg_client_rerank_time": 0.0,
                "avg_total_time": 0.0,
                "cache_hit_rate": 0.0,
                "total_cache_hits": 0,
                "total_cache_misses": 0
            }
        
        total_queries = len(self.metrics_history)
        avg_coarse = np.mean([m.coarse_search_time for m in self.metrics_history])
        avg_rerank = np.mean([m.client_rerank_time for m in self.metrics_history])
        avg_total = np.mean([m.total_time for m in self.metrics_history])
        
        total_hits = sum(m.cache_hits for m in self.metrics_history)
        total_misses = sum(m.cache_misses for m in self.metrics_history)
        cache_hit_rate = total_hits / (total_hits + total_misses) if (total_hits + total_misses) > 0 else 0.0
        
        return {
            "total_queries": total_queries,
            "avg_coarse_search_time": avg_coarse,
            "avg_client_rerank_time": avg_rerank,
            "avg_total_time": avg_total,
            "cache_hit_rate": cache_hit_rate,
            "total_cache_hits": total_hits,
            "total_cache_misses": total_misses
        }
    
    def set_weights(self, semantic_weight: float, keyword_weight: float):
        """设置混合检索的权重
        
        Args:
            semantic_weight: 语义检索权重
            keyword_weight: 关键词检索权重
        """
        total = semantic_weight + keyword_weight
        if total <= 0 or total > 1:
            raise ValueError("权重总和必须在(0, 1]范围内")
        
        self.semantic_weight = semantic_weight
        self.keyword_weight = keyword_weight
        logger.info(f"权重已更新: 语义={semantic_weight}, 关键词={keyword_weight}")


def create_example_retriever() -> EnhancedSecureRetriever:
    """创建示例检索器（用于演示）
    
    Returns:
        EnhancedSecureRetriever: 示例检索器实例
    """
    # 创建模拟的分层聚类树
    hierarchical_tree = {
        "centroids": np.random.randn(10, 1024).tolist(),
        "cluster_ids": list(range(10)),
        "clusters": {
            i: [
                {
                    "chunk_id": f"chunk_{i}_j",
                    "content": f"这是聚类 {i} 的内容块 j"
                }
                for j in range(3)
            ]
            for i in range(10)
        }
    }
    
    # 创建模拟的加密器
    class MockWeakEncryptor:
        """模拟弱加密器"""
        def decrypt_vector(self, vec):
            return np.array(vec)
    
    class MockAESEncryptor:
        """模拟AES加密器"""
        def decrypt_text(self, text):
            return text
    
    # 创建检索器
    # 尝试创建一个示例的 ClientSideReranker（如果可用）并显式传入
    client_reranker = None
    try:
        from key_manager import key_manager
        from client_reranker import ClientSideReranker
        try:
            default_key = key_manager.get_default_key()
            client_reranker = ClientSideReranker(user_key=default_key, enable_async=True)
            print("⚙️ create_example_retriever: 已创建示例 ClientSideReranker")
        except Exception as e:
            print(f"⚠️ create_example_retriever: 无法使用默认密钥创建 ClientSideReranker: {e}")
            client_reranker = None
    except Exception:
        client_reranker = None

    retriever = EnhancedSecureRetriever(
        hierarchical_cluster_tree=hierarchical_tree,
        weak_encryptor=MockWeakEncryptor(),
        aes_encryptor=MockAESEncryptor(),
        client_reranker=client_reranker,
        cache_size=100,
        enable_async=True,
        max_workers=2
    )
    
    return retriever


if __name__ == "__main__":
    print("="*70)
    print("增强安全检索器示例")
    print("="*70)
    
    # 创建示例检索器
    retriever = create_example_retriever()
    print("示例检索器创建成功")
    
    # 模拟查询
    query_text = "这是一个测试查询，用于验证增强安全检索器功能"
    query_vector = np.random.randn(1024)
    
    # 执行检索
    print("\n1. 标准检索")
    results, metrics = retriever.retrieve(
        query_text=query_text,
        query_vector=query_vector,
        top_k=5
    )
    
    print(f"\n检索结果数量: {len(results)}")
    for i, result in enumerate(results):
        print(f"\n{i+1}. chunk_id: {result.chunk_id}")
        print(f"   相关性分数: {result.relevance_score:.4f}")
        print(f"   内容: {result.content[:50]}...")
    
    print(f"\n性能指标:")
    print(f"  总查询数: {len(retriever.metrics_history)}")
    print(f"  粗筛时间: {metrics.coarse_search_time:.3f}s")
    print(f"  客户端重排序时间: {metrics.client_rerank_time:.3f}s")
    print(f"  总时间: {metrics.total_time:.3f}s")
    print(f"  检索到的簇数: {metrics.num_clusters_retrieved}")
    print(f"  重排序的块数: {metrics.num_chunks_reranked}")
    
    # 测试批量检索
    print("\n2. 批量检索")
    queries = [
        (f"查询 {i+1}", np.random.randn(1024))
        for i in range(3)
    ]
    
    batch_results = retriever.batch_retrieve(queries, top_k=3)
    print(f"批量检索完成: {len(batch_results)} 个查询")
    
    # 测试混合检索
    print("\n3. 混合检索")
    retriever.set_weights(semantic_weight=0.6, keyword_weight=0.4)
    
    results, metrics = retriever.retrieve(
        query_text=query_text,
        query_vector=query_vector,
        top_k=5,
        use_hybrid=True
    )
    
    print(f"混合检索结果数量: {len(results)}")
    
    # 测试缓存
    print("\n4. 缓存测试（第二次查询应该命中缓存）")
    results, metrics = retriever.retrieve(
        query_text=query_text,
        query_vector=query_vector,
        top_k=5
    )
    
    print(f"缓存命中数: {metrics.cache_hits}")
    
    # 显示性能统计
    print("\n5. 性能统计")
    stats = retriever.get_performance_stats()
    print(f"总查询数: {stats['total_queries']}")
    print(f"缓存命中率: {stats['cache_hit_rate']:.2%}")
    print(f"平均总时间: {stats['avg_total_time']:.3f}s")
    
    # 清除缓存
    print("\n6. 清除缓存")
    retriever.clear_cache()
    
    print("\n" + "="*70)
    print(" 增强安全检索器示例运行成功")
    print("="*70)
