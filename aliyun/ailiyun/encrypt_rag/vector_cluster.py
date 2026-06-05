#!/usr/bin/env python3
"""向量聚类与索引构建模块（层次聚类版本）"""

import numpy as np
import json
import os
import sys
from typing import List, Dict, Any, Optional, Tuple
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
import logging

# 添加项目路径
sys.path.insert(0, os.path.abspath(r'd:\f_RAG'))

# 导入设备管理工具
from device_utils import get_device, to_numpy

from hierarchical_cluster import HierarchicalClusterTree

logger = logging.getLogger(__name__)


class VectorClusterManager:
    """
    向量聚类管理器（层次聚类版本），负责加密向量的层次聚类和索引构建
    使用HierarchicalClusterTree替代原有的平面KMeans聚类方案
    """
    
    def __init__(self, max_cluster_size=100, tree_depth=3, 
                 branching_factor=5, auto_detect_params=False):
        """
        初始化向量聚类管理器
        
        Args:
            max_cluster_size: 每个簇的最大向量数
            tree_depth: 树的最大深度
            branching_factor: 每个节点的最大分支数
            auto_detect_params: 是否自动检测最佳参数
        """
        self.max_cluster_size = max_cluster_size
        self.tree_depth = tree_depth
        self.branching_factor = branching_factor
        self.auto_detect_params = auto_detect_params
        
        # 层次聚类树
        self.hierarchical_tree = None
        
        # 兼容旧接口的属性
        self.n_clusters = None
        self.encrypted_dense_vectors = None
        self.cluster_labels = None
        self.cluster_centers = None
        self.index_data = None
    
    def cluster_vectors(self, encrypted_vectors, metadata=None):
        """
        对加密向量进行层次聚类
        
        Args:
            encrypted_vectors: 加密后的向量列表
            metadata: 可选的元数据列表
            
        Returns:
            tuple: (cluster_labels, cluster_centers)
        """
        # 将加密向量转换为NumPy数组
        self.encrypted_dense_vectors = np.array(encrypted_vectors)
        
        # 检查向量数量
        n_samples = len(self.encrypted_dense_vectors)
        if n_samples == 0:
            self.cluster_labels = np.array([])
            self.cluster_centers = np.array([])
            return self.cluster_labels, self.cluster_centers
        
        # 自动检测最佳参数
        if self.auto_detect_params:
            self._auto_detect_parameters(encrypted_vectors)
        
        # 创建层次聚类树
        self.hierarchical_tree = HierarchicalClusterTree(
            max_cluster_size=self.max_cluster_size,
            tree_depth=self.tree_depth,
            branching_factor=self.branching_factor
        )
        
        # 构建层次聚类树
        self.hierarchical_tree.build_tree(self.encrypted_dense_vectors, metadata=metadata)
        
        # 提取兼容旧接口的数据
        self._extract_compatible_data()
        
        print(f"✅ 层次聚类完成")
        print(f"   树深度: {self.get_tree_depth()}")
        print(f"   叶子簇数量: {len(self.get_leaf_clusters())}")
        print(f"   向量数量: {len(self.encrypted_dense_vectors)}")
        
        return self.cluster_labels, self.cluster_centers
    
    def _auto_detect_parameters(self, encrypted_vectors):
        """
        自动检测最佳聚类参数
        
        Args:
            encrypted_vectors: 加密后的向量列表
        """
        n_samples = len(encrypted_vectors)
        
        # 根据数据量自动调整参数
        if n_samples < 100:
            self.max_cluster_size = 20
            self.tree_depth = 3
            self.branching_factor = 3
        elif n_samples < 500:
            self.max_cluster_size = 50
            self.tree_depth = 4
            self.branching_factor = 4
        elif n_samples < 1000:
            self.max_cluster_size = 100
            self.tree_depth = 5
            self.branching_factor = 5
        else:
            self.max_cluster_size = 200
            self.tree_depth = 6
            self.branching_factor = 6
        
        print(f"✅ 自动检测参数完成")
        print(f"   max_cluster_size: {self.max_cluster_size}")
        print(f"   tree_depth: {self.tree_depth}")
        print(f"   branching_factor: {self.branching_factor}")
    
    def _extract_compatible_data(self):
        """
        从层次聚类树中提取兼容旧接口的数据
        """
        if self.hierarchical_tree is None:
            return
        
        # 获取所有叶子节点
        leaf_nodes = self.get_leaf_clusters()
        
        # 初始化标签数组
        self.cluster_labels = np.zeros(len(self.encrypted_dense_vectors), dtype=int)
        self.n_clusters = len(leaf_nodes)

        # 更可靠地根据节点 metadata 中记录的原始索引来分配簇ID，避免依赖字典/遍历顺序
        vector_idx = 0
        for node in leaf_nodes.values():
            if node.vectors is None:
                continue

            # 如果节点保存了 metadata 且包含原始索引字段（如 {'index': i}），则使用该索引映射
            if node.metadata:
                for meta in node.metadata:
                    orig_index = None
                    if isinstance(meta, dict):
                        # 常见情况下 metadata 包含原始索引键 'index' 或 'idx'
                        if 'index' in meta:
                            orig_index = meta['index']
                        elif 'idx' in meta:
                            orig_index = meta['idx']
                        elif '_id' in meta and isinstance(meta['_id'], int):
                            orig_index = meta['_id']
                    elif isinstance(meta, int):
                        orig_index = int(meta)

                    if orig_index is not None and 0 <= int(orig_index) < len(self.cluster_labels):
                        self.cluster_labels[int(orig_index)] = int(node.cluster_id)
                    else:
                        # 回退：按顺序分配（在极少数 metadata 缺失情况下）
                        if vector_idx < len(self.cluster_labels):
                            self.cluster_labels[vector_idx] = int(node.cluster_id)
                            vector_idx += 1
            else:
                # 没有 metadata 时回退到顺序分配
                n_vectors = len(node.vectors)
                if vector_idx + n_vectors <= len(self.cluster_labels):
                    self.cluster_labels[vector_idx:vector_idx + n_vectors] = int(node.cluster_id)
                    vector_idx += n_vectors
                else:
                    # 防守性赋值
                    for _ in range(n_vectors):
                        if vector_idx < len(self.cluster_labels):
                            self.cluster_labels[vector_idx] = int(node.cluster_id)
                            vector_idx += 1
        
        # 构建cluster_centers（每个簇的中心向量）并记录与之对应的原始 cluster_id 列表
        centers = [node.center_vector for node in leaf_nodes.values() if node.center_vector is not None]
        self.cluster_centers = np.array(centers)

        # 记录与 center 顺序一致的原始 cluster_id 列表，供检索器构建 hierarchical_tree 时使用
        try:
            self.cluster_id_list = [int(node.cluster_id) for node in leaf_nodes.values()]
        except Exception:
            self.cluster_id_list = list(range(len(centers)))
    
    def build_index(self, encrypted_content_ids, text_info_list):
        """
        构建索引，关联层次聚类结果与文本块信息
        
        Args:
            encrypted_content_ids: 加密内容ID列表
            text_info_list: 文本块原始信息列表
            
        Returns:
            list: 索引数据
        """
        if self.hierarchical_tree is None:
            raise ValueError("请先执行cluster_vectors方法进行聚类")
        
        if len(encrypted_content_ids) != len(self.encrypted_dense_vectors):
            raise ValueError("加密内容ID数量与向量数量不匹配")
        
        if len(text_info_list) != len(self.encrypted_dense_vectors):
            raise ValueError("文本信息数量与向量数量不匹配")
        
        # 构建索引数据
        self.index_data = []
        for i in range(len(self.encrypted_dense_vectors)):
            # 优先使用 text_info 中的原始语料 _id 作为 encrypted_content_id（保证与 qrels 对齐）
            supplied_id = encrypted_content_ids[i] if encrypted_content_ids is not None and i < len(encrypted_content_ids) else None
            text_info = text_info_list[i] if i < len(text_info_list) else {}
            original_id = None
            if isinstance(text_info, dict):
                original_id = text_info.get("_id") or text_info.get("id")
            encrypted_id = original_id or supplied_id or f"chunk_{i}"
            index_entry = {
                "cluster_id": int(self.cluster_labels[i]),
                "encrypted_content_id": encrypted_id,
                "text_info": text_info,
                "vector_index": i
            }
            self.index_data.append(index_entry)
        
        print(f"✅ 索引构建完成")
        print(f"   索引条目数量: {len(self.index_data)}")
        
        return self.index_data
    
    def validate_clustering(self, sample_clusters=5):
        """
        验证层次聚类有效性
        
        Args:
            sample_clusters: 随机抽样的簇数量
            
        Returns:
            dict: 聚类验证结果
        """
        if self.hierarchical_tree is None:
            raise ValueError("请先执行cluster_vectors方法进行聚类")
        
        # 使用层次聚类树的质量评估
        quality_metrics = self.hierarchical_tree.evaluate_cluster_quality()
        
        # 获取所有叶子节点
        leaf_nodes = self.get_leaf_clusters()
        
        # 随机抽样簇
        leaf_ids = list(leaf_nodes.keys())
        if len(leaf_ids) > sample_clusters:
            sample_ids = np.random.choice(leaf_ids, sample_clusters, replace=False)
        else:
            sample_ids = leaf_ids
        
        intra_similarities = []
        inter_similarities = []
        
        # 计算簇内平均余弦相似度
        for node_id in sample_ids:
            node = leaf_nodes[node_id]
            if node.vectors is not None and len(node.vectors) > 1:
                sim_matrix = cosine_similarity(node.vectors)
                upper_triangle = np.triu(sim_matrix, k=1)
                avg_sim = np.mean(upper_triangle[upper_triangle != 0])
                intra_similarities.append(avg_sim)
        
        # 计算簇间平均余弦相似度
        leaf_list = list(leaf_nodes.values())
        for i in range(len(sample_ids)):
            for j in range(i + 1, len(sample_ids)):
                node1 = leaf_nodes[sample_ids[i]]
                node2 = leaf_nodes[sample_ids[j]]
                if node1.center_vector is not None and node2.center_vector is not None:
                    sim = cosine_similarity([node1.center_vector], [node2.center_vector])[0][0]
                    inter_similarities.append(sim)
        
        # 计算平均相似度
        avg_intra = np.mean(intra_similarities) if intra_similarities else 0
        avg_inter = np.mean(inter_similarities) if inter_similarities else 0
        
        # 验证聚类有效性：簇内相似度应大于簇间相似度
        is_valid = avg_intra > avg_inter
        
        print(f"\n✅ 层次聚类有效性验证完成")
        print(f"   平均簇内相似度: {avg_intra:.4f}")
        print(f"   平均簇间相似度: {avg_inter:.4f}")
        print(f"   聚类有效: {is_valid}")
        print(f"   轮廓系数: {quality_metrics.get('silhouette_score', 0):.4f}")
        print(f"   聚类分离度: {quality_metrics.get('cluster_separation', 0):.4f}")
        
        return {
            "avg_intra_similarity": avg_intra,
            "avg_inter_similarity": avg_inter,
            "is_valid": is_valid,
            "sample_clusters": sample_clusters,
            "total_clusters": len(leaf_nodes),
            "silhouette_score": quality_metrics.get('silhouette_score', 0),
            "cluster_separation": quality_metrics.get('cluster_separation', 0),
            "cluster_compactness": quality_metrics.get('cluster_compactness', 0)
        }
    
    def get_cluster_vectors(self, cluster_id):
        """
        获取指定簇的所有向量
        
        Args:
            cluster_id: 簇ID
            
        Returns:
            np.ndarray: 指定簇的向量
        """
        if self.hierarchical_tree is None:
            raise ValueError("请先执行cluster_vectors方法进行聚类")
        
        # 在层次聚类树中查找指定簇ID的叶子节点
        for node in self.hierarchical_tree.nodes.values():
            if node.is_leaf and node.cluster_id == cluster_id and node.vectors is not None:
                return node.vectors
        
        raise ValueError(f"未找到簇ID: {cluster_id}")
    
    def get_cluster_index_data(self, cluster_id):
        """
        获取指定簇的索引数据
        
        Args:
            cluster_id: 簇ID
            
        Returns:
            list: 指定簇的索引数据
        """
        if self.index_data is None:
            raise ValueError("请先执行build_index方法构建索引")
        
        return [entry for entry in self.index_data if entry["cluster_id"] == cluster_id]
    
    def get_tree_depth(self):
        """
        获取树深度
        
        Returns:
            int: 树的深度
        """
        if self.hierarchical_tree is None:
            return 0
        
        stats = self.hierarchical_tree.get_tree_statistics()
        return stats['max_depth']
    
    def get_leaf_clusters(self):
        """
        获取所有叶子簇
        
        Returns:
            Dict[str, TreeNode]: 叶子节点字典，键为节点ID
        """
        if self.hierarchical_tree is None:
            return {}
        
        return {
            node_id: node
            for node_id, node in self.hierarchical_tree.nodes.items()
            if node.is_leaf
        }
    
    def prune_tree(self, min_size):
        """
        修剪过小的簇
        
        Args:
            min_size: 最小簇大小，小于此大小的簇将被合并到父节点
            
        Returns:
            int: 被修剪的簇数量
        """
        if self.hierarchical_tree is None:
            raise ValueError("请先执行cluster_vectors方法进行聚类")
        
        pruned_count = 0
        
        # 找出所有需要修剪的叶子节点
        nodes_to_prune = []
        for node_id, node in self.hierarchical_tree.nodes.items():
            if node.is_leaf and node.vectors is not None and len(node.vectors) < min_size:
                nodes_to_prune.append(node_id)
        
        # 修剪这些节点
        for node_id in nodes_to_prune:
            node = self.hierarchical_tree.nodes[node_id]
            parent_id = node.parent_id
            
            if parent_id is not None:
                parent_node = self.hierarchical_tree.nodes[parent_id]
                
                # 将叶子节点的向量合并到父节点
                if parent_node.vectors is None:
                    parent_node.vectors = node.vectors.copy()
                else:
                    parent_node.vectors = np.vstack([parent_node.vectors, node.vectors])
                
                # 合并元数据
                if parent_node.metadata is None:
                    parent_node.metadata = node.metadata.copy() if node.metadata else []
                else:
                    parent_node.metadata.extend(node.metadata or [])
                
                # 重新计算父节点中心向量
                parent_node.center_vector = np.mean(parent_node.vectors, axis=0)
                
                # 从父节点的子节点列表中移除
                if node_id in parent_node.children_ids:
                    parent_node.children_ids.remove(node_id)
                
                # 删除叶子节点
                del self.hierarchical_tree.nodes[node_id]
                
                # 标记父节点为叶子节点
                if len(parent_node.children_ids) == 0:
                    parent_node.is_leaf = True
                
                pruned_count += 1
        
        # 更新统计信息
        self.hierarchical_tree._calculate_statistics()
        
        print(f"✅ 树修剪完成")
        print(f"   修剪的簇数量: {pruned_count}")
        print(f"   最小簇大小: {min_size}")
        
        return pruned_count
    
    def balance_tree(self):
        """
        平衡树结构以提高搜索效率
        
        Returns:
            dict: 平衡操作的结果统计
        """
        if self.hierarchical_tree is None:
            raise ValueError("请先执行cluster_vectors方法进行聚类")
        
        # 获取树统计信息
        stats_before = self.hierarchical_tree.get_tree_statistics()
        
        # 重新构建平衡的树
        old_root_id = self.hierarchical_tree.root_id
        old_nodes = self.hierarchical_tree.nodes.copy()
        
        # 收集所有叶子节点的向量
        all_vectors = []
        all_metadata = []
        
        for node in old_nodes.values():
            if node.is_leaf and node.vectors is not None:
                all_vectors.append(node.vectors)
                if node.metadata:
                    all_metadata.extend(node.metadata)
        
        if all_vectors:
            all_vectors = np.vstack(all_vectors)
            
            # 重新初始化树
            self.hierarchical_tree.initialize_tree()
            
            # 重新构建树
            self.hierarchical_tree.build_tree(all_vectors, metadata=all_metadata if all_metadata else None)
            
            # 提取兼容数据
            self._extract_compatible_data()
        
        # 获取新的树统计信息
        stats_after = self.hierarchical_tree.get_tree_statistics()
        
        print(f"✅ 树平衡完成")
        print(f"   平衡前节点数: {stats_before['total_nodes']}")
        print(f"   平衡后节点数: {stats_after['total_nodes']}")
        print(f"   平衡前深度: {stats_before['max_depth']}")
        print(f"   平衡后深度: {stats_after['max_depth']}")
        
        return {
            "nodes_before": stats_before['total_nodes'],
            "nodes_after": stats_after['total_nodes'],
            "depth_before": stats_before['max_depth'],
            "depth_after": stats_after['max_depth']
        }
    
    def save_cluster_result(self, save_path):
        """
        保存层次聚类结果
        
        Args:
            save_path: 保存路径
        """
        if self.hierarchical_tree is None:
            raise ValueError("请先执行cluster_vectors方法进行聚类")
        
        # 保存层次聚类树
        self.hierarchical_tree.save_tree(save_path)
        
        # 保存兼容旧接口的额外信息
        extra_info_path = save_path.replace('.json', '_extra.json')
        extra_info = {
            "n_clusters": self.n_clusters,
            "cluster_labels": self.cluster_labels.tolist() if self.cluster_labels is not None else None,
            "cluster_centers": self.cluster_centers.tolist() if self.cluster_centers is not None else None,
            "vector_shape": self.encrypted_dense_vectors.shape if self.encrypted_dense_vectors is not None else None,
            "index_data": self.index_data
        }
        
        with open(extra_info_path, 'w', encoding='utf-8') as f:
            json.dump(extra_info, f, ensure_ascii=False, indent=2)
        
        print(f"✅ 层次聚类结果保存完成")
        print(f"   树结构路径: {save_path}")
        print(f"   额外信息路径: {extra_info_path}")
    
    def load_cluster_result(self, load_path):
        """
        加载层次聚类结果
        
        Args:
            load_path: 加载路径
        """
        # 加载层次聚类树
        self.hierarchical_tree = HierarchicalClusterTree()
        self.hierarchical_tree.load_tree(load_path)
        
        # 加载兼容旧接口的额外信息
        extra_info_path = load_path.replace('.json', '_extra.json')
        if os.path.exists(extra_info_path):
            with open(extra_info_path, 'r', encoding='utf-8') as f:
                extra_info = json.load(f)
            
            self.n_clusters = extra_info.get("n_clusters")
            self.cluster_labels = np.array(extra_info.get("cluster_labels", []))
            self.cluster_centers = np.array(extra_info.get("cluster_centers", []))
            self.encrypted_dense_vectors = np.zeros(extra_info.get("vector_shape", (0, 0)))
            self.index_data = extra_info.get("index_data")
        else:
            # 如果没有额外信息文件，从树中提取
            self._extract_compatible_data()
            self.index_data = None
        
        print(f"✅ 层次聚类结果加载完成")
        print(f"   加载路径: {load_path}")
        print(f"   树深度: {self.get_tree_depth()}")
        print(f"   叶子簇数量: {len(self.get_leaf_clusters())}")
    
    def add_incremental_data(self, new_vectors, new_metadata=None):
        """
        增量添加新数据到现有树
        
        Args:
            new_vectors: 新的加密向量列表
            new_metadata: 新的元数据列表
            
        Returns:
            bool: 是否成功添加
        """
        if self.hierarchical_tree is None:
            raise ValueError("请先执行cluster_vectors方法进行聚类")
        
        # 将新向量转换为NumPy数组
        new_vectors_array = np.array(new_vectors)
        
        # 合并现有向量和新向量
        all_vectors = np.vstack([self.encrypted_dense_vectors, new_vectors_array])
        
        # 合并元数据
        all_metadata = None
        if new_metadata is not None:
            all_metadata = []
            
            # 收集现有元数据
            for node in self.hierarchical_tree.nodes.values():
                if node.is_leaf and node.metadata is not None:
                    all_metadata.extend(node.metadata)
            
            # 添加新元数据
            all_metadata.extend(new_metadata)
        
        # 重新构建树
        self.hierarchical_tree.initialize_tree()
        self.hierarchical_tree.build_tree(all_vectors, metadata=all_metadata)
        
        # 更新兼容数据
        self.encrypted_dense_vectors = all_vectors
        self._extract_compatible_data()
        
        print(f"✅ 增量数据添加完成")
        print(f"   原有向量数: {len(self.encrypted_dense_vectors) - len(new_vectors)}")
        print(f"   新增向量数: {len(new_vectors)}")
        print(f"   总向量数: {len(self.encrypted_dense_vectors)}")
        
        return True
    
    def search_similar_clusters(self, query_vector, top_k=3):
        """
        搜索相似的簇
        
        Args:
            query_vector: 查询向量
            top_k: 返回的最相似簇数量
            
        Returns:
            list: 相似簇的列表，每个元素包含node_id和similarity_score
        """
        if self.hierarchical_tree is None:
            raise ValueError("请先执行cluster_vectors方法进行聚类")
        
        # 使用层次聚类树的搜索功能
        results = self.hierarchical_tree.search_tree(query_vector, top_k=top_k)
        
        # 转换为元组列表格式 (cluster_id, similarity_score)
        # 限制返回数量不超过 top_k
        tuple_results = []
        for result in results[:top_k]:
            tuple_results.append((result["node_id"], result["similarity_score"]))
        
        return tuple_results
    
    def get_tree_statistics(self):
        """
        获取树的统计信息
        
        Returns:
            dict: 树统计信息
        """
        if self.hierarchical_tree is None:
            return {}
        
        return self.hierarchical_tree.get_tree_statistics()
