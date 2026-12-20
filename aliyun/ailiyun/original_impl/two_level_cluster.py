"""
二级级联聚类构建模块

实现超级中心点（Super Clusters）的构建和管理
"""
import numpy as np
from typing import List, Dict, Tuple, Optional
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
import pickle
import os


class TwoLevelClusterBuilder:
    """二级级联聚类构建器
    
    将大量聚类中心点再聚类为少量"超级中心点"，实现快速粗筛
    
    Example:
        原始中心点：3000 个
        超级中心点：100 个
        每个超级簇包含约 30 个原中心点
    """
    
    def __init__(
        self,
        n_super_clusters: int = 100,
        random_state: int = 42
    ):
        """初始化二级聚类构建器
        
        Args:
            n_super_clusters: 超级簇数量
            random_state: 随机种子
        """
        self.n_super_clusters = n_super_clusters
        self.random_state = random_state
        self.super_kmeans = None
        self.super_centers = None
        self.super_to_sub = {}  # 超级簇 ID -> 原中心点索引列表
        self.sub_to_super = {}  # 原中心点索引 -> 超级簇 ID
        
    def build(
        self,
        original_centers: np.ndarray,
        show_progress: bool = True
    ) -> Tuple[np.ndarray, Dict[int, List[int]]]:
        """构建二级聚类结构
        
        Args:
            original_centers: 原始中心点数组 (N, D)
            show_progress: 是否显示进度
            
        Returns:
            Tuple[np.ndarray, Dict]: (超级中心点, 超级簇到原中心点的映射)
        """
        if show_progress:
            print(f"开始构建二级聚类结构...")
            print(f"   原始中心点数量: {len(original_centers)}")
            print(f"   超级簇数量: {self.n_super_clusters}")
        
        # 【核心修复1】确保原始中心点也是 L2 归一化的
        normalized_original_centers = normalize(original_centers, axis=1)
        
        # 训练超级聚类
        self.super_kmeans = KMeans(
            n_clusters=self.n_super_clusters,
            random_state=self.random_state,
            n_init=10
        )
        
        super_labels = self.super_kmeans.fit_predict(normalized_original_centers)
        
        # 【核心修复2】必须对生成的超级中心点再次进行 L2 归一化！
        self.super_centers = self.super_kmeans.cluster_centers_
        self.super_centers = normalize(self.super_centers, axis=1)
        
        # 建立映射关系
        self.super_to_sub = {i: [] for i in range(self.n_super_clusters)}
        for sub_idx, super_idx in enumerate(super_labels):
            self.super_to_sub[super_idx].append(sub_idx)
            self.sub_to_super[sub_idx] = super_idx
        
        if show_progress:
            # 统计每个超级簇的大小
            sizes = [len(self.super_to_sub[i]) for i in range(self.n_super_clusters)]
            
            # 验证超级中心点的归一化
            norms = np.linalg.norm(self.super_centers, axis=1)
            print(f"✅ 二级聚类构建完成")
            print(f"   超级中心点数量: {len(self.super_centers)}")
            print(f"   超级中心点 L2 范数: min={norms.min():.6f}, max={norms.max():.6f}, mean={norms.mean():.6f}")
            print(f"   平均每个超级簇包含: {np.mean(sizes):.1f} 个原中心点")
            print(f"   最小超级簇大小: {np.min(sizes)}")
            print(f"   最大超级簇大小: {np.max(sizes)}")
        
        return self.super_centers, self.super_to_sub
    
    def get_super_cluster_members(self, super_idx: int) -> List[int]:
        """获取超级簇包含的原中心点索引
        
        Args:
            super_idx: 超级簇索引
            
        Returns:
            List[int]: 原中心点索引列表
        """
        return self.super_to_sub.get(super_idx, [])
    
    def get_sub_cluster_super(self, sub_idx: int) -> Optional[int]:
        """获取原中心点所属的超级簇
        
        Args:
            sub_idx: 原中心点索引
            
        Returns:
            Optional[int]: 超级簇索引
        """
        return self.sub_to_super.get(sub_idx)
    
    def save(self, filepath: str):
        """保存二级聚类结构
        
        Args:
            filepath: 保存路径
        """
        data = {
            'n_super_clusters': self.n_super_clusters,
            'random_state': self.random_state,
            'super_centers': self.super_centers,
            'super_to_sub': self.super_to_sub,
            'sub_to_super': self.sub_to_super
        }
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        
        print(f"✅ 二级聚类结构已保存到: {filepath}")
    
    @staticmethod
    def load(filepath: str) -> 'TwoLevelClusterBuilder':
        """加载二级聚类结构
        
        Args:
            filepath: 文件路径
            
        Returns:
            TwoLevelClusterBuilder: 构建器实例
        """
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        builder = TwoLevelClusterBuilder(
            n_super_clusters=data['n_super_clusters'],
            random_state=data['random_state']
        )
        builder.super_centers = data['super_centers']
        builder.super_to_sub = data['super_to_sub']
        builder.sub_to_super = data['sub_to_super']
        
        return builder


def build_two_level_hierarchy(
    original_centers: np.ndarray,
    n_super_clusters: int = 100,
    save_path: Optional[str] = None
) -> Tuple[np.ndarray, Dict[int, List[int]], TwoLevelClusterBuilder]:
    """构建二级层次结构的便捷函数
    
    Args:
        original_centers: 原始中心点数组
        n_super_clusters: 超级簇数量
        save_path: 保存路径（可选）
        
    Returns:
        Tuple: (超级中心点, 超级簇映射, 构建器实例)
    """
    builder = TwoLevelClusterBuilder(n_super_clusters=n_super_clusters)
    super_centers, super_to_sub = builder.build(original_centers)
    
    if save_path:
        builder.save(save_path)
    
    return super_centers, super_to_sub, builder
