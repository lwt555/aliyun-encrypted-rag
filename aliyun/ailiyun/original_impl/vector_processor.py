#!/usr/bin/env python3
"""
向量生成与加密模块
实现向量生成，使用正交矩阵加密
"""

from typing import List, Dict, Optional
import numpy as np
import sys
import os
import logging
import hashlib

# 添加项目路径（使用当前文件所在目录）
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 导入设备管理工具
from device_utils import get_device, cosine_similarity_torch, batch_cosine_similarity

# 尝试导入OpenAI库
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

# 从配置文件导入API密钥
try:
    from config import DASHSCOPE_API_KEY, ALIYUN_BAILIAN_MODEL, DASHSCOPE_BASE_URL
    CONFIG_AVAILABLE = True
except ImportError:
    CONFIG_AVAILABLE = False
    logger = logging.getLogger(__name__)
    logger.warning("无法导入配置文件，将从环境变量获取API密钥")


def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """计算两个向量的余弦相似度(使用PyTorch GPU加速)
    
    Args:
        vec1: 第一个向量
        vec2: 第二个向量
        
    Returns:
        float: 余弦相似度值，范围[-1, 1]
    """
    return cosine_similarity_torch(vec1, vec2)


def _generate_orthogonal_matrix(dim):
    """生成随机正交矩阵
    
    Args:
        dim: 矩阵维度
        
    Returns:
        正交矩阵
    """
    # 使用QR分解生成随机正交矩阵（不推荐直接调用此方法；请使用 VectorProcessor._generate_orthogonal_matrix）
    A = np.random.randn(dim, dim)
    Q, _ = np.linalg.qr(A)
    return Q


class VectorProcessor:
    """
    向量处理器
    负责生成向量，使用正交矩阵加密
    """
    
    def __init__(self):
        """初始化向量处理器"""
        # 阿里云百炼API配置
        # 优先从配置文件导入，否则从环境变量获取
        self.logger = logging.getLogger(__name__)
        if CONFIG_AVAILABLE:
            self.api_key = DASHSCOPE_API_KEY
            self.base_url = DASHSCOPE_BASE_URL
            self.model_name = ALIYUN_BAILIAN_MODEL
            self.logger.debug("从配置文件导入API密钥，长度: %d", len(self.api_key))
        else:
            self.api_key = os.environ.get('DASHSCOPE_API_KEY', '')
            self.base_url = os.environ.get('DASHSCOPE_BASE_URL', 'https://dashscope.aliyuncs.com/compatible-mode/v1')
            self.model_name = os.environ.get('ALIYUN_BAILIAN_MODEL', 'text-embedding-v4')
            self.logger.debug("从环境变量获取API密钥，长度: %d", len(self.api_key))
        
        # 初始化OpenAI客户端
        self.client = self._init_openai_client()
        
        # 向量维度
        self.embedding_dim = 1024
        
        # 获取设备
        self.device = get_device()
        
        # 生成正交矩阵，不再依赖encryption_manager
        # 优先使用环境密钥派生一个确定性的正交矩阵，以保证索引与查询一致性
        self.orthogonal_matrix = None
        matrix_file = os.environ.get('VECTOR_TRANSFORM_FILE', os.path.join(os.getcwd(), 'vector_transform.npy'))
        seed_key = os.environ.get('VECTOR_TRANSFORM_KEY')

        def _gen_Q_with_rng(dim, rng):
            A = rng.standard_normal((dim, dim))
            Q, _ = np.linalg.qr(A)
            return Q.astype(np.float32)

        try:
            if seed_key:
                # 使用 KEY 派生一个确定性 seed
                digest = hashlib.sha256(seed_key.encode()).digest()
                seed = int.from_bytes(digest[:8], 'big')
                rng = np.random.default_rng(seed)
                self.orthogonal_matrix = _gen_Q_with_rng(self.embedding_dim, rng)
                self.logger.info("使用 VECTOR_TRANSFORM_KEY 派生的确定性正交矩阵")
            else:
                # 尝试从文件加载，否则生成并持久化到文件（仅在没有 KEY 时）
                if os.path.exists(matrix_file):
                    try:
                        self.orthogonal_matrix = np.load(matrix_file)
                        self.logger.info("从文件加载正交矩阵: %s", matrix_file)
                    except Exception as e:
                        self.logger.warning("加载正交矩阵文件失败: %s; 将重新生成", e)
                        rng = np.random.default_rng()
                        self.orthogonal_matrix = _gen_Q_with_rng(self.embedding_dim, rng)
                        try:
                            np.save(matrix_file, self.orthogonal_matrix)
                            self.logger.info("已将正交矩阵保存到 %s", matrix_file)
                        except Exception as e2:
                            self.logger.warning("保存正交矩阵到文件失败: %s", e2)
                else:
                    rng = np.random.default_rng()
                    self.orthogonal_matrix = _gen_Q_with_rng(self.embedding_dim, rng)
                    try:
                        np.save(matrix_file, self.orthogonal_matrix)
                        self.logger.info("已将正交矩阵保存到 %s", matrix_file)
                    except Exception as e:
                        self.logger.warning("保存正交矩阵到文件失败: %s", e)
        except Exception as e:
            # 兜底：如果一切失败，生成一个临时矩阵（仅用于测试）
            self.logger.exception("生成正交矩阵失败，使用临时随机矩阵: %s", e)
            rng = np.random.default_rng()
            self.orthogonal_matrix = _gen_Q_with_rng(self.embedding_dim, rng)

        # 校验正交矩阵形状，若不匹配则重新生成并覆盖
        try:
            if not isinstance(self.orthogonal_matrix, np.ndarray) or self.orthogonal_matrix.shape != (self.embedding_dim, self.embedding_dim):
                self.logger.warning("正交矩阵形状不匹配或无效，将重新生成。期望形状: (%d,%d), 实际: %s", self.embedding_dim, self.embedding_dim, getattr(self.orthogonal_matrix, 'shape', None))
                rng = np.random.default_rng()
                self.orthogonal_matrix = _gen_Q_with_rng(self.embedding_dim, rng)
                try:
                    np.save(matrix_file, self.orthogonal_matrix)
                    self.logger.info("已将重新生成的正交矩阵保存到 %s", matrix_file)
                except Exception:
                    # 保存失败不影响运行
                    pass
        except Exception:
            # 最后兜底，确保有一个矩阵
            rng = np.random.default_rng()
            self.orthogonal_matrix = _gen_Q_with_rng(self.embedding_dim, rng)
        
        # 将正交矩阵转换为torch tensor并移动到GPU
        import torch
        self.orthogonal_matrix_tensor = torch.from_numpy(self.orthogonal_matrix).float().to(self.device)
        self.logger.info(f"正交矩阵已移动到设备: {self.device}")
    
    def _init_openai_client(self):
        """
        初始化OpenAI客户端
        
        Returns:
            OpenAI: 初始化后的OpenAI客户端，如果无法初始化则返回None
        """
        if not OPENAI_AVAILABLE:
            self.logger = logging.getLogger(__name__)
            self.logger.warning("OpenAI库未安装，将使用随机向量替代")
            return None
        
        if not self.api_key:
            self.logger = logging.getLogger(__name__)
            self.logger.warning("未设置API密钥，请设置环境变量DASHSCOPE_API_KEY")
            return None
        
        # 初始化OpenAI客户端
        try:
            self.logger.debug("正在初始化OpenAI客户端，API密钥长度: %d, base_url: %s", len(self.api_key), self.base_url)
            client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url
            )
            self.logger.debug("OpenAI客户端初始化成功")
            return client
        except Exception as e:
            print(f"警告：OpenAI客户端初始化失败: {str(e)}")
            return None
    
    def generate_and_encrypt_vectors(self, doc_chunks: List[Dict]) -> Dict[str, List[float]]:
        """
        生成向量并加密
        
        Args:
            doc_chunks: 文档块列表
            
        Returns:
            Dict[str, List[float]]: 文档块ID到加密向量的映射
        """
        encrypted_vectors = {}
        
        for chunk in doc_chunks:
            chunk_id = chunk["chunk_id"]
            content = chunk["content"]
            
            # 生成向量
            vector = self._generate_vector(content)
            
            # 加密向量
            encrypted_vector = self._encrypt_vector(vector)
            
            # 保存加密向量
            encrypted_vectors[chunk_id] = encrypted_vector.tolist()
        
        return encrypted_vectors
    
    def _generate_vector(self, text: str) -> np.ndarray:
        """
        生成文本向量
        
        Args:
            text: 文本内容
            
        Returns:
            np.ndarray: 文本向量
        """
        if not self.client:
            # 如果客户端未初始化，使用随机向量作为替代（注意：生产环境不应回退到随机向量）
            self.logger.warning("OpenAI 客户端未初始化，返回随机向量（仅测试/离线模式）")
            return np.random.randn(self.embedding_dim).astype(np.float32)
        
        try:
            # 调用OpenAI兼容的embeddings API
            completion = self.client.embeddings.create(
                model=self.model_name,
                input=text
            )
            
            # 获取向量
            vector = np.array(completion.data[0].embedding)
            
            # 归一化向量
            vector = vector / np.linalg.norm(vector)
            
            return vector
        except Exception as e:
            self.logger.warning("调用向量生成API失败: %s", e)
            # 失败时返回随机向量
            return np.random.randn(self.embedding_dim).astype(np.float32)
    
    def _encrypt_vector(self, vector: np.ndarray) -> np.ndarray:
        """
        使用正交矩阵加密向量(使用GPU加速)
        
        Args:
            vector: 原始向量
            
        Returns:
            np.ndarray: 加密后的向量
        """
        # 转换为torch tensor并移动到GPU
        import torch
        vector_tensor = torch.from_numpy(vector).float().to(self.device)
        
        # 使用GPU进行矩阵乘法
        encrypted_tensor = torch.matmul(vector_tensor, self.orthogonal_matrix_tensor)
        
        # 转换回numpy
        encrypted_vector = encrypted_tensor.cpu().numpy()
        
        return encrypted_vector
    
    def generate_encrypted_query_vector(self, query: str) -> np.ndarray:
        """
        生成加密查询向量
        
        Args:
            query: 查询文本
            
        Returns:
            np.ndarray: 加密后的查询向量
        """
        # 生成向量
        vector = self._generate_vector(query)
        
        # 加密向量
        encrypted_vector = self._encrypt_vector(vector)
        
        return encrypted_vector
    
    def calculate_secure_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """
        计算两个向量的余弦相似度
        
        注意：由于AES加密后向量完全失去语义相似性，此方法现在直接计算未加密向量的相似度。
        如果传入的是加密向量，需要先解密。
        
        Args:
            vec1: 第一个向量（可以是加密或未加密）
            vec2: 第二个向量（可以是加密或未加密）
            
        Returns:
            float: 余弦相似度值
        """
        return cosine_similarity(vec1, vec2)
    
    def batch_calculate_similarity(self, query_vector: np.ndarray, doc_vectors: Dict[str, List[float]]) -> Dict[str, float]:
        """
        批量计算查询向量与文档向量的相似度(使用GPU加速)
        
        Args:
            query_vector: 查询向量
            doc_vectors: 文档向量映射
            
        Returns:
            Dict[str, float]: 文档ID到相似度的映射
        """
        # 将字典转换为数组
        doc_ids = list(doc_vectors.keys())
        doc_vecs = np.array([doc_vectors[doc_id] for doc_id in doc_ids])
        
        # 使用GPU批量计算相似度
        similarities = batch_cosine_similarity(query_vector, doc_vecs)
        
        # 构建结果字典
        result = {doc_id: float(sim) for doc_id, sim in zip(doc_ids, similarities)}
        
        return result


# 创建全局向量处理器实例
vector_processor = VectorProcessor()
