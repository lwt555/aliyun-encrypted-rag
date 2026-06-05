"""
同态加密管理器 - 使用 CKKS 方案实现聚类中心点和查询向量的加密
"""
import tenseal as ts
import numpy as np
from typing import Optional, Union, List, Tuple
from concurrent.futures import ThreadPoolExecutor
import time


class HEEncryptionManager:
    """同态加密管理器，基于 TenSEAL 的 CKKS 方案
    
    核心特性：
    1. 使用 L2 归一化将余弦相似度转换为内积
    2. 支持 CKKS 方案的密文-密文内积计算
    3. 客户端-服务器分离架构
    """
    
    def __init__(self, context=None, poly_modulus_degree: int = 8192):
        """初始化同态加密管理器
        
        Args:
            context: 可选的 TenSEAL 上下文对象，如果提供则直接使用
            poly_modulus_degree: 多项式模数阶数，默认 8192（支持 4096 维向量）
        """
        if context is not None:
            self.context = context
        else:
            self.context = ts.context(
                ts.SCHEME_TYPE.CKKS,
                poly_modulus_degree=poly_modulus_degree,
                coeff_mod_bit_sizes=[60, 40, 40, 60]
            )
            self.context.global_scale = 2**40
            self.context.generate_galois_keys()
    
    def _normalize(self, vector: np.ndarray) -> np.ndarray:
        """L2 归一化向量，将余弦相似度转换为内积
        
        Args:
            vector: 输入向量
            
        Returns:
            归一化后的向量
        """
        norm = np.linalg.norm(vector)
        if norm == 0:
            return vector
        return vector / norm
    
    def encrypt_vector(self, vector: np.ndarray, normalize: bool = True) -> ts.CKKSVector:
        """加密向量（聚类中心点或查询向量）
        
        Args:
            vector: 输入向量（numpy 数组）
            normalize: 是否进行 L2 归一化，默认 True
            
        Returns:
            CKKS 加密向量对象
        """
        if isinstance(vector, list):
            vector = np.array(vector, dtype=np.float32)
        
        if normalize:
            vector = self._normalize(vector)
        
        return ts.ckks_vector(self.context, vector)
    
    def decrypt_vector(self, encrypted_vector: ts.CKKSVector) -> np.ndarray:
        """解密向量
        
        Args:
            encrypted_vector: CKKS 加密向量对象
            
        Returns:
            解密后的 numpy 数组
        """
        return np.array(encrypted_vector.decrypt(), dtype=np.float32)
    
    def get_public_context(self) -> bytes:
        """提取仅包含公钥的上下文，发给服务器端
        
        服务器端只能使用此上下文进行计算，无法解密
        
        Returns:
            序列化的公钥上下文（bytes）
        """
        server_context = self.context.copy()
        server_context.make_context_public()
        return server_context.serialize()
    
    @staticmethod
    def load_public_context(context_bytes: bytes) -> ts.Context:
        """从序列化数据加载公钥上下文
        
        Args:
            context_bytes: 序列化的上下文数据
            
        Returns:
            TenSEAL Context 对象
        """
        return ts.context_from(context_bytes)
    
    @staticmethod
    def load_encrypted_vector(context: ts.Context, vector_bytes: bytes) -> ts.CKKSVector:
        """从序列化数据加载加密向量
        
        Args:
            context: TenSEAL 上下文
            vector_bytes: 序列化的加密向量数据
            
        Returns:
            CKKS 加密向量对象
        """
        return ts.ckks_vector_from(context, vector_bytes)
    
    def compute_encrypted_dot_product(
        self, 
        enc_vec1: ts.CKKSVector, 
        enc_vec2: ts.CKKSVector
    ) -> ts.CKKSVector:
        """计算两个加密向量的内积（密文-密文内积）
        
        Args:
            enc_vec1: 第一个加密向量
            enc_vec2: 第二个加密向量
            
        Returns:
            加密的内积结果（单个元素的加密向量）
        """
        return enc_vec1.dot(enc_vec2)
    
    def decrypt_score(self, encrypted_score: ts.CKKSVector) -> float:
        """解密分数（单个元素的加密向量）
        
        Args:
            encrypted_score: 加密的分数
            
        Returns:
            解密后的分数值
        """
        decrypted = encrypted_score.decrypt()
        return float(decrypted[0]) if isinstance(decrypted, list) else float(decrypted)
    
    def encrypt_vectors_batch(
        self, 
        vectors: List[np.ndarray],
        normalize: bool = True,
        show_progress: bool = False
    ) -> List[bytes]:
        """批量加密向量（并行优化）
        
        Args:
            vectors: 向量列表
            normalize: 是否进行 L2 归一化
            show_progress: 是否显示进度
            
        Returns:
            序列化的加密向量列表
        """
        if show_progress:
            from tqdm import tqdm
            vectors = tqdm(vectors, desc="批量加密向量")
        
        encrypted_vectors = []
        for vec in vectors:
            enc_vec = self.encrypt_vector(vec, normalize=normalize)
            encrypted_vectors.append(enc_vec.serialize())
        
        return encrypted_vectors
    
    def compute_dot_products_batch(
        self,
        encrypted_query_bytes: bytes,
        encrypted_centroids: List[bytes],
        public_context_bytes: bytes,
        max_workers: int = 8,
        show_progress: bool = False
    ) -> List[float]:
        """批量计算内积（并行优化）
        
        使用多线程并行计算多个密文内积
        
        Args:
            encrypted_query_bytes: 序列化的加密查询向量
            encrypted_centroids: 序列化的加密中心点列表
            public_context_bytes: 公钥上下文
            max_workers: 最大工作线程数
            show_progress: 是否显示进度
            
        Returns:
            解密后的分数列表
        """
        server_context = ts.context_from(public_context_bytes)
        server_qvec = ts.ckks_vector_from(server_context, encrypted_query_bytes)
        
        def compute_single_dot(enc_center_bytes: bytes) -> float:
            """计算单个内积"""
            server_center = ts.ckks_vector_from(server_context, enc_center_bytes)
            enc_score = server_center.dot(server_qvec)
            score_cipher = ts.ckks_vector_from(self.context, enc_score.serialize())
            return score_cipher.decrypt()[0]
        
        # 使用多线程并行计算
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            if show_progress:
                from tqdm import tqdm
                results = list(tqdm(
                    executor.map(compute_single_dot, encrypted_centroids),
                    total=len(encrypted_centroids),
                    desc="并行计算内积"
                ))
            else:
                results = list(executor.map(compute_single_dot, encrypted_centroids))
        
        return results
    
    def compute_dot_products_batch_fast(
        self,
        encrypted_query_bytes: bytes,
        encrypted_centroids: List[bytes],
        public_context_bytes: bytes,
        batch_size: int = 100
    ) -> List[float]:
        """批量计算内积（批处理优化，减少序列化开销）
        
        通过批处理减少序列化/反序列化次数
        
        Args:
            encrypted_query_bytes: 序列化的加密查询向量
            encrypted_centroids: 序列化的加密中心点列表
            public_context_bytes: 公钥上下文
            batch_size: 批处理大小
            
        Returns:
            解密后的分数列表
        """
        server_context = ts.context_from(public_context_bytes)
        server_qvec = ts.ckks_vector_from(server_context, encrypted_query_bytes)
        
        encrypted_scores = []
        
        # 批量计算内积
        for i in range(0, len(encrypted_centroids), batch_size):
            batch = encrypted_centroids[i:i+batch_size]
            
            for enc_center_bytes in batch:
                server_center = ts.ckks_vector_from(server_context, enc_center_bytes)
                enc_score = server_center.dot(server_qvec)
                encrypted_scores.append(enc_score.serialize())
        
        # 批量解密
        decrypted_scores = []
        for enc_score_bytes in encrypted_scores:
            score_cipher = ts.ckks_vector_from(self.context, enc_score_bytes)
            decrypted_scores.append(score_cipher.decrypt()[0])
        
        return decrypted_scores


class HESearchEngine:
    """同态加密搜索引擎
    
    实现服务器端的密文检索逻辑
    """
    
    def __init__(self, public_context_bytes: bytes, encrypted_centroids: List[bytes]):
        """初始化搜索引擎
        
        Args:
            public_context_bytes: 公钥上下文（序列化）
            encrypted_centroids: 加密的聚类中心点列表（序列化）
        """
        self.public_context = HEEncryptionManager.load_public_context(public_context_bytes)
        self.encrypted_centroids = encrypted_centroids
    
    def search_top_k_clusters(
        self, 
        encrypted_query_bytes: bytes, 
        top_k: int = 30
    ) -> List[int]:
        """搜索 Top-K 最相似的聚类簇
        
        Args:
            encrypted_query_bytes: 加密的查询向量（序列化）
            top_k: 返回的簇数量
            
        Returns:
            Top-K 簇的索引列表
        """
        encrypted_query = HEEncryptionManager.load_encrypted_vector(
            self.public_context, 
            encrypted_query_bytes
        )
        
        encrypted_scores = []
        for enc_center_bytes in self.encrypted_centroids:
            enc_center = HEEncryptionManager.load_encrypted_vector(
                self.public_context, 
                enc_center_bytes
            )
            enc_score = enc_center.dot(encrypted_query)
            encrypted_scores.append(enc_score.serialize())
        
        return encrypted_scores, top_k


def create_he_manager_from_context(context_bytes: bytes) -> HEEncryptionManager:
    """从序列化的上下文创建 HE 管理器
    
    Args:
        context_bytes: 序列化的上下文数据
        
    Returns:
        HEEncryptionManager 实例
    """
    context = ts.context_from(context_bytes)
    return HEEncryptionManager(context=context)
