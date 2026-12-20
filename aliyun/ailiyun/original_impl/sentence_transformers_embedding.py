#!/usr/bin/env python3
"""
Sentence-Transformers embedding模型实现
从HF镜像站下载1024维英文优化的embedding模型
"""

import os
# 首先设置HF镜像站，确保在导入任何huggingface库之前生效
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
# 设置离线模式，避免尝试连接HuggingFace
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from typing import Dict, Any, List
import logging

# 尝试导入sentence-transformers库
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    print("❌ 未安装sentence-transformers库，请运行: pip install sentence-transformers")

# 导入设备管理工具
from device_utils import get_device, to_device, optimize_batch_size
from config import BATCH_SIZE_GPU, MIXED_PRECISION

logger = logging.getLogger(__name__)


from config import EMBEDDING_MODEL_NAME as CONFIG_EMBEDDING_MODEL_NAME
from config import EMBEDDING_DIMENSION as CONFIG_EMBEDDING_DIMENSION


LOCAL_MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'bge-m3')

EMBEDDING_MODEL_NAME = LOCAL_MODEL_PATH
EMBEDDING_DIMENSIONS = CONFIG_EMBEDDING_DIMENSION

# 初始化模型实例
model = None


def load_model(model_name: str = None) -> Any:
    """
    加载sentence-transformers模型
    
    Args:
        model_name: 模型名称
        
    Returns:
        SentenceTransformer模型实例
    """
    global model
    
    if not SENTENCE_TRANSFORMERS_AVAILABLE:
        raise RuntimeError("sentence-transformers库未安装")
    
    if model is None:
        actual_model_name = model_name or EMBEDDING_MODEL_NAME
        
        # 检测可用设备（优先使用GPU）
        device = get_device()
        
        # 优化批处理大小
        batch_size = optimize_batch_size(BATCH_SIZE_GPU, EMBEDDING_DIMENSIONS, device)
        
        # 提前导入并定义缓存目录，确保在except块中也能使用
        from config import EMBEDDING_CACHE_DIR
        
        try:
            # 强制使用本地模型路径
            if os.path.exists(LOCAL_MODEL_PATH) and len(os.listdir(LOCAL_MODEL_PATH)) > 0:
                logger.info(f"从本地加载模型: {LOCAL_MODEL_PATH}")
                model = SentenceTransformer(
                    LOCAL_MODEL_PATH,
                    device=device,
                    cache_folder=EMBEDDING_CACHE_DIR
                )
            else:
                # 本地模型不存在，抛出错误
                raise FileNotFoundError(f"本地模型路径不存在: {LOCAL_MODEL_PATH}")
            
            logger.info(f"✅ 模型加载成功")
            logger.info(f"   设备: {device}")
            logger.info(f"   批处理大小: {batch_size}")
            logger.info(f"   混合精度: {MIXED_PRECISION}")
        except Exception as e:
            # 如果完整模型加载失败，尝试手动构建模型
            logger.warning(f"⚠️ 完整模型加载失败: {e}")
            logger.info("🔄 尝试手动构建SentenceTransformer模型...")
            
            from transformers import AutoModel, AutoTokenizer
            from sentence_transformers.models import Transformer, Pooling
            
            # 使用本地模型路径
            model_path = LOCAL_MODEL_PATH if os.path.exists(LOCAL_MODEL_PATH) else actual_model_name
            
            # 加载基础模型和分词器
            transformer = Transformer(
                model_path, 
                max_seq_length=512
            )
            
            # 添加Pooling层
            pooling = Pooling(
                transformer.get_word_embedding_dimension(),
                pooling_mode_mean_tokens=True,
                pooling_mode_cls_token=False,
                pooling_mode_max_tokens=False
            )
            
            # 构建完整模型
            model = SentenceTransformer(modules=[transformer, pooling])
            model = model.to(device)
            logger.info(f"✅ 手动构建模型成功")
    
    return model


def generate_embeddings(texts: List[str], return_dense: bool = True, return_sparse: bool = False, api_key: str = None, batch_size: int = None) -> List[Dict[str, Any]]:
    """
    使用sentence-transformers模型生成向量
    
    Args:
        texts: 文本列表
        return_dense: 是否返回稠密向量
        return_sparse: 是否返回稀疏向量
        api_key: 未使用，保持接口兼容性
        batch_size: 批次大小，默认使用模型优化后的批次大小
        
    Returns:
        List[Dict]: 每个文本对应的向量列表
    """
    if not texts:
        return []
    
    # 加载模型
    embedding_model = load_model()
    
    # 处理None批次大小，使用默认值1000
    if batch_size is None:
        batch_size = 1000
    
    # 生成向量，优化GPU利用率
    try:
        embeddings = embedding_model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False,
            batch_size=batch_size,
            normalize_embeddings=True,
        )
    except (ValueError, TypeError):
        # 兼容新版本sentence-transformers（5.x不支持use_fp16等参数）
        embeddings = embedding_model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False,
            batch_size=batch_size,
            normalize_embeddings=True,
        )
    
    # 处理响应
    vectors_list = []
    for embedding in embeddings:
        vector_data = {}
        
        if return_dense:
            vector_data['dense'] = embedding.tolist()
        
        vectors_list.append(vector_data)
    
    return vectors_list


if __name__ == "__main__":
    # 测试模型
    if SENTENCE_TRANSFORMERS_AVAILABLE:
        test_texts = ["what is non controlling interest on balance sheet", "how many episodes are in chicago fire season 4"]
        try:
            vectors = generate_embeddings(test_texts)
            print(f"\n测试结果:")
            for i, vec in enumerate(vectors):
                print(f"\n文本 {i+1}:")
                print(f"向量维度: {len(vec['dense'])}")
                print(f"期望维度: {EMBEDDING_DIMENSIONS}")
                print(f"维度匹配: {len(vec['dense']) == EMBEDDING_DIMENSIONS}")
                print(f"向量前5个值: {vec['dense'][:5]}")
        except Exception as e:
            print(f"测试失败: {e}")
    else:
        print("请先安装sentence-transformers库: pip install sentence-transformers")
