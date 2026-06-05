#!/usr/bin/env python3
"""安全索引类，封装加密簇中心、文档块元数据和反向映射"""

import numpy as np
import pickle
import os
from typing import List, Dict, Any

class SecureIndex:
    """安全索引类，封装安全数据的高效访问和序列化"""
    
    def __init__(self, encrypted_centers: np.ndarray, chunk_metadata: List[Dict]):
        """初始化SecureIndex
        
        Args:
            encrypted_centers: 形状为[n_clusters, dim]的加密簇中心向量
            chunk_metadata: 文档块元数据列表，每个元素包含chunk_id、encrypted_vector、encrypted_keywords、cluster_id、text_ref
        """
        # 验证输入数据类型和形状
        if not isinstance(encrypted_centers, np.ndarray):
            raise TypeError("encrypted_centers must be a numpy array")
        
        if len(encrypted_centers.shape) != 2:
            raise ValueError("encrypted_centers must be 2D array with shape [n_clusters, dim]")
        
        if not isinstance(chunk_metadata, list):
            raise TypeError("chunk_metadata must be a list")
        
        # 验证chunk_metadata的结构
        required_fields = ['chunk_id', 'encrypted_vector', 'encrypted_keywords', 'cluster_id', 'text_ref']
        for i, metadata in enumerate(chunk_metadata):
            if not isinstance(metadata, dict):
                raise TypeError(f"chunk_metadata[{i}] must be a dictionary")
            for field in required_fields:
                if field not in metadata:
                    raise ValueError(f"chunk_metadata[{i}] missing required field: {field}")
        
        # 初始化核心属性
        self._encrypted_centers = encrypted_centers
        self._chunk_metadata = chunk_metadata
        self._cluster_to_chunk_ids = self._build_cluster_to_chunk_map()
    
    def _build_cluster_to_chunk_map(self) -> Dict[int, List[str]]:
        """构建簇到文档块ID的反向映射
        
        Returns:
            Dict[int, List[str]]: 簇ID到文档块ID列表的映射
        """
        cluster_map = {}
        for metadata in self._chunk_metadata:
            cluster_id = metadata['cluster_id']
            chunk_id = metadata['chunk_id']
            if cluster_id not in cluster_map:
                cluster_map[cluster_id] = []
            cluster_map[cluster_id].append(chunk_id)
        return cluster_map
    
    # 属性访问方法
    def get_encrypted_centers(self) -> np.ndarray:
        """获取所有加密簇中心
        
        Returns:
            np.ndarray: 形状为[n_clusters, dim]的加密簇中心向量
        """
        return self._encrypted_centers.copy()
    
    def get_chunk_metadata(self) -> List[Dict]:
        """获取所有文档块元数据
        
        Returns:
            List[Dict]: 文档块元数据列表
        """
        # 返回副本，避免外部修改
        return [meta.copy() for meta in self._chunk_metadata]
    
    def get_cluster_to_chunk_ids(self) -> Dict[int, List[str]]:
        """获取簇到文档块ID的反向映射
        
        Returns:
            Dict[int, List[str]]: 簇ID到文档块ID列表的映射
        """
        return {cluster_id: chunk_ids.copy() for cluster_id, chunk_ids in self._cluster_to_chunk_ids.items()}
    
    def get_chunk_metadata_by_id(self, chunk_id: str) -> Dict:
        """根据文档块ID获取元数据
        
        Args:
            chunk_id: 文档块ID
            
        Returns:
            Dict: 文档块元数据，若未找到返回None
        """
        for metadata in self._chunk_metadata:
            if metadata['chunk_id'] == chunk_id:
                return metadata.copy()
        return None
    
    def get_chunk_ids_by_cluster(self, cluster_id: int) -> List[str]:
        """根据簇ID获取所有文档块ID
        
        Args:
            cluster_id: 簇ID
            
        Returns:
            List[str]: 属于该簇的文档块ID列表
        """
        return self._cluster_to_chunk_ids.get(cluster_id, []).copy()
    
    def get_cluster_centers(self, cluster_ids: List[int] = None) -> np.ndarray:
        """获取指定簇ID的加密簇中心
        
        Args:
            cluster_ids: 簇ID列表，若为None则返回所有簇中心
            
        Returns:
            np.ndarray: 指定簇ID的加密簇中心
        """
        if cluster_ids is None:
            return self._encrypted_centers.copy()
        return self._encrypted_centers[cluster_ids].copy()
    
    def get_chunk_count(self) -> int:
        """获取文档块数量
        
        Returns:
            int: 文档块数量
        """
        return len(self._chunk_metadata)
    
    def get_cluster_count(self) -> int:
        """获取簇数量
        
        Returns:
            int: 簇数量
        """
        return self._encrypted_centers.shape[0]
    
    def get_vector_dimension(self) -> int:
        """获取向量维度
        
        Returns:
            int: 向量维度
        """
        return self._encrypted_centers.shape[1]
    
    # 序列化方法
    @staticmethod
    def save_index(index: 'SecureIndex', filepath: str) -> None:
        """保存SecureIndex到文件
        
        Args:
            index: SecureIndex实例
            filepath: 保存路径
        """
        if not isinstance(index, SecureIndex):
            raise TypeError("index must be a SecureIndex instance")
        
        # 创建目录（如果不存在）
        dir_path = os.path.dirname(filepath)
        if dir_path:
            os.makedirs(dir_path, exist_ok=True)
        
        # 使用pickle保存
        with open(filepath, 'wb') as f:
            pickle.dump(index, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    @staticmethod
    def load_index(filepath: str) -> 'SecureIndex':
        """从文件加载SecureIndex
        
        Args:
            filepath: 加载路径
            
        Returns:
            SecureIndex: 加载的SecureIndex实例
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File not found: {filepath}")
        
        with open(filepath, 'rb') as f:
            return pickle.load(f)
    
    # 魔术方法
    def __len__(self) -> int:
        """返回文档块数量
        
        Returns:
            int: 文档块数量
        """
        return len(self._chunk_metadata)
    
    def __str__(self) -> str:
        """返回字符串表示
        
        Returns:
            str: SecureIndex的字符串表示
        """
        return f"SecureIndex(n_clusters={self.get_cluster_count()}, n_chunks={self.get_chunk_count()}, vector_dim={self.get_vector_dimension()})"
    
    def __repr__(self) -> str:
        """返回详细字符串表示
        
        Returns:
            str: SecureIndex的详细字符串表示
        """
        return self.__str__()
    
    # 只读属性
    @property
    def encrypted_centers(self) -> np.ndarray:
        """只读属性：加密簇中心
        
        Returns:
            np.ndarray: 加密簇中心
        """
        return self._encrypted_centers.copy()
    
    @property
    def chunk_metadata(self) -> List[Dict]:
        """只读属性：文档块元数据
        
        Returns:
            List[Dict]: 文档块元数据列表
        """
        return [meta.copy() for meta in self._chunk_metadata]
    
    @property
    def cluster_to_chunk_ids(self) -> Dict[int, List[str]]:
        """只读属性：簇到文档块ID的反向映射
        
        Returns:
            Dict[int, List[str]]: 簇到文档块ID的映射
        """
        return {cluster_id: chunk_ids.copy() for cluster_id, chunk_ids in self._cluster_to_chunk_ids.items()}
