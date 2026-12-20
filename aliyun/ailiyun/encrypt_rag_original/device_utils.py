#!/usr/bin/env python3
"""
设备管理工具
统一管理CPU/GPU设备,提供设备检测、数据转换等功能
"""

import torch
import numpy as np
from typing import Union, List, Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


def get_device() -> torch.device:
    """
    获取最佳可用设备
    
    Returns:
        torch.device: 可用的设备(cuda或cpu)
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info(f"使用GPU设备: {torch.cuda.get_device_name(0)}")
        logger.info(f"GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    else:
        device = torch.device("cpu")
        logger.info("GPU不可用,使用CPU设备")
    
    return device


def to_device(data: Any, device: Optional[torch.device] = None) -> Any:
    """
    将数据移动到指定设备
    
    Args:
        data: 输入数据(可以是tensor、list、dict等)
        device: 目标设备,如果为None则使用get_device()
        
    Returns:
        Any: 移动到目标设备后的数据
    """
    if device is None:
        device = get_device()
    
    if isinstance(data, torch.Tensor):
        return data.to(device)
    elif isinstance(data, (list, tuple)):
        return type(data)(to_device(item, device) for item in data)
    elif isinstance(data, dict):
        return {key: to_device(value, device) for key, value in data.items()}
    elif isinstance(data, np.ndarray):
        return torch.from_numpy(data).to(device)
    else:
        return data


def to_numpy(data: Any) -> np.ndarray:
    """
    将PyTorch张量转换为numpy数组
    
    Args:
        data: 输入数据
        
    Returns:
        np.ndarray: numpy数组
    """
    if isinstance(data, torch.Tensor):
        return data.cpu().numpy()
    elif isinstance(data, np.ndarray):
        return data
    else:
        return np.array(data)


def get_gpu_memory_info() -> Dict[str, float]:
    """
    获取GPU内存信息
    
    Returns:
        Dict[str, float]: 包含GPU内存信息的字典
    """
    if not torch.cuda.is_available():
        return {
            "total": 0.0,
            "allocated": 0.0,
            "free": 0.0,
            "percent_used": 0.0
        }
    
    total = torch.cuda.get_device_properties(0).total_memory / 1024**3
    allocated = torch.cuda.memory_allocated(0) / 1024**3
    free = total - allocated
    percent_used = (allocated / total) * 100
    
    return {
        "total": total,
        "allocated": allocated,
        "free": free,
        "percent_used": percent_used
    }


def clear_gpu_cache():
    """清理GPU缓存"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        logger.info("GPU缓存已清理")


def cosine_similarity_torch(vec1: Union[torch.Tensor, np.ndarray], 
                         vec2: Union[torch.Tensor, np.ndarray],
                         device: Optional[torch.device] = None) -> float:
    """
    使用PyTorch计算余弦相似度
    
    Args:
        vec1: 第一个向量
        vec2: 第二个向量
        device: 计算设备,如果为None则使用get_device()
        
    Returns:
        float: 余弦相似度,范围[-1, 1]
    """
    if device is None:
        device = get_device()
    
    # 转换为tensor并移动到设备
    if not isinstance(vec1, torch.Tensor):
        vec1 = torch.from_numpy(np.array(vec1)).to(device)
    if not isinstance(vec2, torch.Tensor):
        vec2 = torch.from_numpy(np.array(vec2)).to(device)
    
    # 确保是float32
    vec1 = vec1.float()
    vec2 = vec2.float()
    
    # 计算点积
    dot_product = torch.dot(vec1, vec2)
    
    # 计算范数
    norm1 = torch.norm(vec1)
    norm2 = torch.norm(vec2)
    
    # 防止除零
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    # 计算余弦相似度
    similarity = dot_product / (norm1 * norm2)
    
    return float(similarity.cpu().item())


def batch_cosine_similarity(query_vector: Union[torch.Tensor, np.ndarray],
                         doc_vectors: Union[torch.Tensor, np.ndarray, List],
                         device: Optional[torch.device] = None) -> np.ndarray:
    """
    批量计算查询向量与文档向量的余弦相似度
    
    Args:
        query_vector: 查询向量
        doc_vectors: 文档向量列表或数组
        device: 计算设备,如果为None则使用get_device()
        
    Returns:
        np.ndarray: 相似度数组
    """
    if device is None:
        device = get_device()
    
    # 转换为tensor并移动到设备
    if not isinstance(query_vector, torch.Tensor):
        query_vector = torch.from_numpy(np.array(query_vector)).to(device)
    if not isinstance(doc_vectors, torch.Tensor):
        doc_vectors = torch.from_numpy(np.array(doc_vectors)).to(device)
    
    # 确保是float32
    query_vector = query_vector.float()
    doc_vectors = doc_vectors.float()
    
    # 计算相似度
    query_norm = torch.norm(query_vector)
    doc_norms = torch.norm(doc_vectors, dim=1)
    
    dot_products = torch.matmul(doc_vectors, query_vector)
    
    # 防止除零
    similarities = torch.zeros_like(dot_products)
    valid_mask = (query_norm > 0) & (doc_norms > 0)
    similarities[valid_mask] = dot_products[valid_mask] / (query_norm * doc_norms[valid_mask])
    
    return similarities.cpu().numpy()


def optimize_batch_size(base_batch_size: int = 32, 
                      input_size: int = 1024,
                      device: Optional[torch.device] = None) -> int:
    """
    根据GPU内存和输入大小优化批处理大小
    
    Args:
        base_batch_size: 基础批处理大小
        input_size: 输入向量维度
        device: 计算设备
        
    Returns:
        int: 优化后的批处理大小
    """
    if device is None:
        device = get_device()
    
    # 如果使用CPU,使用较小的批处理大小
    if device.type == "cpu":
        return min(base_batch_size, 16)
    
    # 获取GPU内存信息
    mem_info = get_gpu_memory_info()
    free_memory_gb = mem_info["free"]
    
    # 估算每个样本需要的内存(粗略估计)
    # 假设每个float32占4字节,加上一些开销
    memory_per_sample = (input_size * 4 * 3) / (1024**3)  # GB
    
    # 计算最大批处理大小(使用80%的可用内存，提高利用率)
    max_batch_size = int((free_memory_gb * 0.8) / memory_per_sample)
    
    # 限制在合理范围内，提高最大限制到1000
    optimized_batch_size = min(base_batch_size, max_batch_size, 1000)
    optimized_batch_size = max(optimized_batch_size, 1)
    
    logger.info(f"优化批处理大小: {base_batch_size} -> {optimized_batch_size}")
    
    return optimized_batch_size


# 全局设备实例
_global_device = None


def get_global_device() -> torch.device:
    """
    获取全局设备实例(避免重复检测)
    
    Returns:
        torch.device: 全局设备实例
    """
    global _global_device
    if _global_device is None:
        _global_device = get_device()
    return _global_device


def set_global_device(device: torch.device):
    """
    设置全局设备
    
    Args:
        device: 要设置的设备
    """
    global _global_device
    _global_device = device
    logger.info(f"全局设备已设置为: {device}")


if __name__ == "__main__":
    print("="*70)
    print("设备管理工具测试")
    print("="*70)
    
    # 测试设备检测
    device = get_device()
    print(f"\n当前设备: {device}")
    
    # 测试GPU内存信息
    mem_info = get_gpu_memory_info()
    print(f"\nGPU内存信息:")
    print(f"  总内存: {mem_info['total']:.2f} GB")
    print(f"  已分配: {mem_info['allocated']:.2f} GB")
    print(f"  可用: {mem_info['free']:.2f} GB")
    print(f"  使用率: {mem_info['percent_used']:.1f}%")
    
    # 测试余弦相似度
    vec1 = np.random.randn(1024)
    vec2 = np.random.randn(1024)
    similarity = cosine_similarity_torch(vec1, vec2)
    print(f"\n余弦相似度测试: {similarity:.4f}")
    
    # 测试批量相似度
    query_vec = np.random.randn(1024)
    doc_vecs = np.random.randn(10, 1024)
    similarities = batch_cosine_similarity(query_vec, doc_vecs)
    print(f"\n批量相似度测试:")
    print(f"  查询向量维度: {query_vec.shape}")
    print(f"  文档向量维度: {doc_vecs.shape}")
    print(f"  相似度结果: {similarities}")
    
    # 测试批处理大小优化
    batch_size = optimize_batch_size(base_batch_size=32, input_size=1024)
    print(f"\n优化批处理大小: {batch_size}")
    
    print("\n" + "="*70)
    print("设备管理工具测试完成")
    print("="*70)
