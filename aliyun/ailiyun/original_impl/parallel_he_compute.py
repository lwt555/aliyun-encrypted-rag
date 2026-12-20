"""
并行同态加密计算模块

实现多进程并发的密文内积计算，充分利用多核 CPU
"""
import concurrent.futures
import time
import numpy as np
from typing import List, Tuple, Dict, Any
from tqdm import tqdm


def compute_he_dot_single(args: Tuple) -> Tuple[int, bytes]:
    """独立的进程级计算函数（用于多进程）
    
    每个进程独立反序列化上下文和对象，避免 GIL 限制
    
    Args:
        args: (public_context_bytes, enc_query_bytes, enc_center_bytes, center_idx)
        
    Returns:
        Tuple[int, bytes]: (center_idx, encrypted_score_bytes)
    """
    import tenseal as ts
    
    public_context_bytes, enc_query_bytes, enc_center_bytes, center_idx = args
    
    # 每个进程反序列化自己的上下文和对象
    # TenSEAL 对象不能直接跨进程传递，必须传 bytes
    ctx = ts.context_from(public_context_bytes)
    q_vec = ts.ckks_vector_from(ctx, enc_query_bytes)
    c_vec = ts.ckks_vector_from(ctx, enc_center_bytes)
    
    # 计算内积并序列化返回
    score = c_vec.dot(q_vec)
    return center_idx, score.serialize()


def compute_he_dot_batch(
    public_context_bytes: bytes,
    enc_query_bytes: bytes,
    enc_centers: List[bytes],
    max_workers: int = 16,
    show_progress: bool = False
) -> Dict[int, bytes]:
    """批量并行计算密文内积（多进程版本）
    
    Args:
        public_context_bytes: 公钥上下文
        enc_query_bytes: 加密查询向量
        enc_centers: 加密中心点列表
        max_workers: 最大工作进程数
        show_progress: 是否显示进度
        
    Returns:
        Dict[int, bytes]: {center_idx: encrypted_score_bytes}
    """
    # 准备多进程任务参数
    tasks = [
        (public_context_bytes, enc_query_bytes, enc_center, idx)
        for idx, enc_center in enumerate(enc_centers)
    ]
    
    scores_bytes = {}
    
    # 启动多进程并发计算
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        if show_progress:
            results = list(tqdm(
                executor.map(compute_he_dot_single, tasks),
                total=len(tasks),
                desc="多进程计算密文内积"
            ))
        else:
            results = list(executor.map(compute_he_dot_single, tasks))
        
        for idx, score_bytes in results:
            scores_bytes[idx] = score_bytes
    
    return scores_bytes


def decrypt_scores_batch(
    he_context: Any,
    scores_bytes: Dict[int, bytes]
) -> Dict[int, float]:
    """批量解密分数
    
    Args:
        he_context: 包含私钥的上下文
        scores_bytes: {idx: encrypted_score_bytes}
        
    Returns:
        Dict[int, float]: {idx: decrypted_score}
    """
    import tenseal as ts
    
    decrypted_scores = {}
    
    for idx, score_bytes in scores_bytes.items():
        score_cipher = ts.ckks_vector_from(he_context, score_bytes)
        decrypted_scores[idx] = score_cipher.decrypt()[0]
    
    return decrypted_scores


class ParallelHEComputer:
    """并行同态加密计算器
    
    封装多进程计算逻辑，提供简洁的 API
    """
    
    def __init__(
        self,
        public_context_bytes: bytes,
        he_context: Any,
        max_workers: int = 16
    ):
        """初始化并行计算器
        
        Args:
            public_context_bytes: 公钥上下文
            he_context: 包含私钥的上下文（用于解密）
            max_workers: 最大工作进程数
        """
        self.public_context_bytes = public_context_bytes
        self.he_context = he_context
        self.max_workers = max_workers
    
    def compute_and_decrypt(
        self,
        enc_query_bytes: bytes,
        enc_centers: List[bytes],
        show_progress: bool = False
    ) -> List[Tuple[int, float]]:
        """计算并解密分数
        
        Args:
            enc_query_bytes: 加密查询向量
            enc_centers: 加密中心点列表
            show_progress: 是否显示进度
            
        Returns:
            List[Tuple[int, float]]: [(center_idx, score), ...] 按分数降序
        """
        # 多进程计算密文内积
        scores_bytes = compute_he_dot_batch(
            self.public_context_bytes,
            enc_query_bytes,
            enc_centers,
            max_workers=self.max_workers,
            show_progress=show_progress
        )
        
        # 批量解密
        decrypted_scores = decrypt_scores_batch(self.he_context, scores_bytes)
        
        # 转换为列表并排序
        results = list(decrypted_scores.items())
        results.sort(key=lambda x: x[1], reverse=True)
        
        return results
    
    def two_level_cascade_search(
        self,
        enc_query_bytes: bytes,
        enc_super_centers: List[bytes],
        enc_sub_centers: List[bytes],
        super_to_sub: Dict[int, List[int]],
        top_k_super: int = 3,
        top_k_final: int = 30,
        show_progress: bool = False
    ) -> List[Tuple[int, float]]:
        """二级级联检索
        
        第 1 步：与超级中心点计算，选出 Top-K 超级簇
        第 2 步：只对选中超级簇下的原中心点计算
        
        Args:
            enc_query_bytes: 加密查询向量
            enc_super_centers: 加密超级中心点列表
            enc_sub_centers: 加密原中心点列表
            super_to_sub: 超级簇到原中心点的映射
            top_k_super: 选出的超级簇数量
            top_k_final: 最终返回的中心点数量
            show_progress: 是否显示进度
            
        Returns:
            List[Tuple[int, float]]: [(center_idx, score), ...] 按分数降序
        """
        start_time = time.time()
        
        # ========== 第 1 阶段：超级簇计算 ==========
        if show_progress:
            print(f"第 1 阶段：计算 {len(enc_super_centers)} 个超级中心点...")
        
        super_results = self.compute_and_decrypt(
            enc_query_bytes,
            enc_super_centers,
            show_progress=False
        )
        
        # 选出 Top-K 超级簇
        top_super_indices = [idx for idx, _ in super_results[:top_k_super]]
        
        if show_progress:
            print(f"   选出 Top-{top_k_super} 超级簇: {top_super_indices}")
        
        # ========== 第 2 阶段：原中心点计算 ==========
        # 收集所有需要计算的原中心点索引
        target_sub_indices = []
        for super_idx in top_super_indices:
            target_sub_indices.extend(super_to_sub.get(super_idx, []))
        
        if show_progress:
            print(f"第 2 阶段：计算 {len(target_sub_indices)} 个原中心点...")
        
        # 提取对应的加密中心点
        target_enc_centers = [enc_sub_centers[idx] for idx in target_sub_indices]
        
        # 计算并解密
        sub_results = self.compute_and_decrypt(
            enc_query_bytes,
            target_enc_centers,
            show_progress=False
        )
        
        # 将局部索引映射回全局索引
        final_results = [
            (target_sub_indices[local_idx], score)
            for local_idx, score in sub_results
        ]
        
        # 按分数排序并返回 Top-K
        final_results.sort(key=lambda x: x[1], reverse=True)
        top_results = final_results[:top_k_final]
        
        elapsed = time.time() - start_time
        
        if show_progress:
            print(f"✅ 二级级联检索完成")
            print(f"   总耗时: {elapsed:.3f} 秒")
            print(f"   计算次数: {len(enc_super_centers) + len(target_sub_indices)} 次")
            print(f"   返回结果: {len(top_results)} 个中心点")
        
        return top_results
