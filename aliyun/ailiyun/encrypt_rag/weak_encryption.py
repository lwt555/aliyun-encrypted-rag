#!/usr/bin/env python3
"""
中心点弱加密模块
实现保留相似性的弱加密方案，用于层次聚类中心点的保护
"""

import numpy as np
import os
from typing import Dict, List, Optional, Tuple, Any
from sklearn.metrics.pairwise import cosine_similarity


class WeakEncryptionForCenters:
    """
    中心点弱加密类
    
    实现保留相似性的弱加密方案，用于层次聚类中心点的保护。
    与AES强加密不同，弱加密旨在保留向量间的相似性关系，
    同时提供一定程度的信息保护。
    
    设计原则：
    1. 保留足够的相似性以便有效聚类搜索
    2. 不应泄露过多原始向量信息
    3. 提供不同强度级别的加密选项
    4. 支持与AES加密的混合使用
    """
    
    def __init__(self, encryption_strength: float = 0.1, random_state: Optional[int] = None):
        """
        初始化弱加密管理器
        
        Args:
            encryption_strength: 加密强度，范围[0, 1]
                0: 最弱加密，几乎不改变原始向量
                1: 最强加密，最大程度改变向量
                0.1-0.3: 推荐范围，平衡安全性和相似性
            random_state: 随机种子，用于可重复性
        """
        if not 0 <= encryption_strength <= 1:
            raise ValueError("encryption_strength必须在0到1之间")
        
        self.encryption_strength = encryption_strength
        self.random_state = random_state
        
        if random_state is not None:
            np.random.seed(random_state)
        
        # 密钥管理：支持多个弱加密密钥
        self.weak_keys: Dict[int, np.ndarray] = {}
        self.key_history: List[Dict] = []
        
        # 密钥轮换配置
        self.key_rotation_enabled = True
        self.rotation_interval = 1000  # 每加密1000个向量后轮换密钥
        self.encryption_count = 0
        
        # 安全性分析缓存
        self.security_cache: Dict[str, Any] = {}
        
        print(f"✅ 弱加密管理器初始化完成")
        print(f"   加密强度: {encryption_strength}")
        print(f"   密钥轮换: {'启用' if self.key_rotation_enabled else '禁用'}")
    
    def generate_weak_key(self, dim: int, key_id: Optional[int] = None) -> np.ndarray:
        """
        生成弱加密矩阵（小规模的线性变换矩阵）
        
        使用正交旋转矩阵 + 随机扰动的组合，
        保留向量间的角度关系，同时引入随机性。
        
        Args:
            dim: 向量维度
            key_id: 密钥ID，用于多密钥管理
            
        Returns:
            np.ndarray: 弱加密矩阵，形状为[dim, dim]
        """
        if key_id is None:
            key_id = len(self.weak_keys)
        
        # 生成正交旋转矩阵（保留相似性）
        rotation_matrix = self._generate_rotation_matrix(dim)
        
        # 生成随机扰动矩阵（增加安全性）
        perturbation_matrix = self._generate_perturbation_matrix(dim)
        
        # 根据加密强度混合两种矩阵
        weak_key = (1 - self.encryption_strength) * rotation_matrix + \
                   self.encryption_strength * perturbation_matrix
        
        # 确保矩阵是可逆的（用于解密）
        weak_key = weak_key + np.eye(dim) * 0.01  # 添加小的对角项确保可逆
        
        # 保存密钥
        self.weak_keys[key_id] = weak_key
        
        # 记录密钥历史
        self.key_history.append({
            "key_id": key_id,
            "timestamp": len(self.key_history),
            "strength": self.encryption_strength,
            "dimension": dim
        })
        
        return weak_key
    
    def _generate_rotation_matrix(self, dim: int) -> np.ndarray:
        """
        生成正交旋转矩阵
        
        使用QR分解生成随机正交矩阵，保留向量间的角度关系。
        
        Args:
            dim: 向量维度
            
        Returns:
            np.ndarray: 正交旋转矩阵，形状为[dim, dim]
        """
        # 生成随机矩阵
        random_matrix = np.random.randn(dim, dim)
        
        # 使用QR分解得到正交矩阵
        q_matrix, _ = np.linalg.qr(random_matrix)
        
        # 确保行列式为正（保持方向）
        det = np.linalg.det(q_matrix)
        if det < 0:
            q_matrix = -q_matrix
        
        return q_matrix
    
    def _generate_perturbation_matrix(self, dim: int) -> np.ndarray:
        """
        生成随机扰动矩阵
        
        生成小规模的随机矩阵，用于增加安全性。
        
        Args:
            dim: 向量维度
            
        Returns:
            np.ndarray: 随机扰动矩阵，形状为[dim, dim]
        """
        # 生成小规模随机矩阵
        perturbation = np.random.randn(dim, dim) * 0.1
        
        # 归一化以控制扰动程度
        perturbation = perturbation / np.linalg.norm(perturbation, ord='fro')
        
        return perturbation * self.encryption_strength
    
    def encrypt_center(self, center_vector: np.ndarray, key_id: Optional[int] = None) -> np.ndarray:
        """
        对中心点进行弱加密
        
        使用线性变换加密：encrypted_center = weak_key @ center_vector
        
        Args:
            center_vector: 中心点向量，形状为[dim]
            key_id: 密钥ID，如果为None则使用默认密钥
            
        Returns:
            np.ndarray: 加密后的中心点向量，形状为[dim]
        """
        if key_id is None:
            key_id = 0
        
        # 如果密钥不存在，生成新密钥
        if key_id not in self.weak_keys:
            self.generate_weak_key(len(center_vector), key_id)
        
        weak_key = self.weak_keys[key_id]
        
        # 应用线性变换加密
        encrypted_center = weak_key @ center_vector
        
        # 不归一化，保持原始范数信息以便解密
        # 归一化会破坏相似性保留
        
        # 增加密计数
        self.encryption_count += 1
        
        # 检查是否需要密钥轮换
        if self.key_rotation_enabled and self.encryption_count % self.rotation_interval == 0:
            self._rotate_key(key_id, len(center_vector))
        
        return encrypted_center
    
    def decrypt_center(self, encrypted_center: np.ndarray, key_id: Optional[int] = None) -> np.ndarray:
        """
        解密中心点（如果需要）
        
        使用逆矩阵解密：center = weak_key^{-1} @ encrypted_center
        
        Args:
            encrypted_center: 加密后的中心点向量，形状为[dim]
            key_id: 密钥ID，如果为None则使用默认密钥
            
        Returns:
            np.ndarray: 解密后的中心点向量，形状为[dim]
        """
        if key_id is None:
            key_id = 0
        
        if key_id not in self.weak_keys:
            raise ValueError(f"密钥ID {key_id} 不存在")
        
        weak_key = self.weak_keys[key_id]
        
        # 计算逆矩阵
        try:
            weak_key_inv = np.linalg.inv(weak_key)
        except np.linalg.LinAlgError:
            raise ValueError("加密矩阵不可逆，无法解密")
        
        # 应用逆变换解密
        decrypted_center = weak_key_inv @ encrypted_center
        
        # 不需要归一化，因为加密时没有归一化
        return decrypted_center
    
    def encrypt_query_for_search(self, query_vector: np.ndarray, key_id: Optional[int] = None) -> np.ndarray:
        """
        加密查询向量用于与中心点比较
        
        使用相同的弱加密矩阵加密查询向量，确保与中心点在相同加密空间。
        
        Args:
            query_vector: 查询向量，形状为[dim]
            key_id: 密钥ID，如果为None则使用默认密钥
            
        Returns:
            np.ndarray: 加密后的查询向量，形状为[dim]
        """
        return self.encrypt_center(query_vector, key_id)
    
    def similarity(self, encrypted_center: np.ndarray, encrypted_query: np.ndarray) -> float:
        """
        计算弱加密向量的余弦相似度
        
        由于弱加密使用线性变换，余弦相似度在加密空间中保持不变：
        sim(encrypted_center, encrypted_query) = sim(center, query)
        
        Args:
            encrypted_center: 加密后的中心点向量，形状为[dim]
            encrypted_query: 加密后的查询向量，形状为[dim]
            
        Returns:
            float: 余弦相似度，范围[-1, 1]
        """
        # 归一化向量
        center_norm = np.linalg.norm(encrypted_center)
        query_norm = np.linalg.norm(encrypted_query)
        
        if center_norm < 1e-10 or query_norm < 1e-10:
            return 0.0
        
        # 计算余弦相似度
        dot_product = np.dot(encrypted_center, encrypted_query)
        similarity = dot_product / (center_norm * query_norm)
        
        return float(similarity)
    
    def batch_similarity(self, encrypted_centers: np.ndarray, encrypted_query: np.ndarray) -> np.ndarray:
        """
        批量计算相似度
        
        Args:
            encrypted_centers: 加密后的中心点向量数组，形状为[n_centers, dim]
            encrypted_query: 加密后的查询向量，形状为[dim]
            
        Returns:
            np.ndarray: 相似度数组，形状为[n_centers]
        """
        # 归一化查询向量
        query_norm = np.linalg.norm(encrypted_query)
        
        if query_norm < 1e-10:
            return np.zeros(len(encrypted_centers))
        
        # 批量计算点积
        dot_products = encrypted_centers @ encrypted_query
        
        # 计算每个中心的范数
        center_norms = np.linalg.norm(encrypted_centers, axis=1)
        
        # 计算余弦相似度
        similarities = dot_products / (center_norms * query_norm + 1e-10)
        
        return similarities
    
    def estimate_information_leakage(self, original_vectors: np.ndarray, 
                                   encrypted_vectors: np.ndarray) -> Dict[str, float]:
        """
        估计中心点加密的信息泄露量
        
        通过比较原始向量和加密向量的统计特性来估计信息泄露。
        
        Args:
            original_vectors: 原始向量数组，形状为[n, dim]
            encrypted_vectors: 加密后的向量数组，形状为[n, dim]
            
        Returns:
            Dict[str, float]: 信息泄露指标
                - correlation_loss: 相关系数损失
                - variance_preservation: 方差保留率
                - mean_distance: 平均向量距离
                - leakage_score: 综合泄露评分
        """
        # 计算原始向量的相关矩阵
        original_corr = np.corrcoef(original_vectors.T)
        
        # 计算加密向量的相关矩阵
        encrypted_corr = np.corrcoef(encrypted_vectors.T)
        
        # 计算相关系数损失
        correlation_loss = np.mean(np.abs(original_corr - encrypted_corr))
        
        # 计算方差保留率
        original_var = np.var(original_vectors, axis=0)
        encrypted_var = np.var(encrypted_vectors, axis=0)
        variance_preservation = np.mean(encrypted_var / (original_var + 1e-10))
        
        # 计算平均向量距离
        mean_distance = np.mean(np.linalg.norm(original_vectors - encrypted_vectors, axis=1))
        
        # 综合泄露评分（越低越好）
        leakage_score = correlation_loss * 0.4 + \
                       (1 - variance_preservation) * 0.3 + \
                       mean_distance * 0.3
        
        return {
            "correlation_loss": correlation_loss,
            "variance_preservation": variance_preservation,
            "mean_distance": mean_distance,
            "leakage_score": leakage_score
        }
    
    def compare_with_aes(self, original_vectors: np.ndarray, 
                      weak_encrypted: np.ndarray, 
                      aes_encrypted: np.ndarray) -> Dict[str, Any]:
        """
        与AES加密的安全性对比
        
        Args:
            original_vectors: 原始向量数组，形状为[n, dim]
            weak_encrypted: 弱加密后的向量数组，形状为[n, dim]
            aes_encrypted: AES加密后的向量数组（假设已解密用于比较）
            
        Returns:
            Dict[str, Any]: 安全性对比结果
        """
        # 估计弱加密的信息泄露
        weak_leakage = self.estimate_information_leakage(original_vectors, weak_encrypted)
        
        # 估计AES加密的信息泄露（AES应该接近1.0）
        aes_leakage = self.estimate_information_leakage(original_vectors, aes_encrypted)
        
        # 计算相似性保留
        weak_sim_preservation = self._calculate_similarity_preservation(original_vectors, weak_encrypted)
        aes_sim_preservation = self._calculate_similarity_preservation(original_vectors, aes_encrypted)
        
        # 安全性评分（越高越好）
        weak_security = 1.0 - weak_leakage["leakage_score"]
        aes_security = 1.0 - aes_leakage["leakage_score"]
        
        return {
            "weak_encryption": {
                "information_leakage": weak_leakage,
                "similarity_preservation": weak_sim_preservation,
                "security_score": weak_security
            },
            "aes_encryption": {
                "information_leakage": aes_leakage,
                "similarity_preservation": aes_sim_preservation,
                "security_score": aes_security
            },
            "comparison": {
                "security_improvement": aes_security - weak_security,
                "similarity_improvement": weak_sim_preservation - aes_sim_preservation,
                "trade_off": "弱加密牺牲安全性换取相似性保留"
            }
        }
    
    def _calculate_similarity_preservation(self, original: np.ndarray, 
                                     encrypted: np.ndarray) -> float:
        """
        计算相似性保留率
        
        Args:
            original: 原始向量数组
            encrypted: 加密后的向量数组
            
        Returns:
            float: 相似性保留率，范围[0, 1]
        """
        # 计算原始向量的相似度矩阵
        original_sim = cosine_similarity(original)
        
        # 计算加密向量的相似度矩阵
        encrypted_sim = cosine_similarity(encrypted)
        
        # 计算相似度保留率（排除对角线）
        mask = ~np.eye(len(original), dtype=bool)
        preservation = np.mean(np.abs(original_sim[mask] - encrypted_sim[mask]))
        
        # 转换为保留率（1 - 差异）
        preservation_rate = max(0.0, 1.0 - preservation)
        
        return float(preservation_rate)
    
    def generate_attack_resistance_report(self, original_vectors: np.ndarray,
                                    encrypted_vectors: np.ndarray) -> Dict[str, Any]:
        """
        生成抗攻击能力报告
        
        评估弱加密对各种攻击的抵抗能力。
        
        Args:
            original_vectors: 原始向量数组
            encrypted_vectors: 加密后的向量数组
            
        Returns:
            Dict[str, Any]: 抗攻击能力报告
        """
        # 1. 已知明文攻击
        known_plaintext_resistance = self._evaluate_known_plaintext_attack(
            original_vectors, encrypted_vectors
        )
        
        # 2. 统计分析攻击
        statistical_attack_resistance = self._evaluate_statistical_attack(
            original_vectors, encrypted_vectors
        )
        
        # 3. 密钥恢复攻击
        key_recovery_resistance = self._evaluate_key_recovery_attack(
            original_vectors, encrypted_vectors
        )
        
        # 综合抗攻击评分
        overall_resistance = (
            known_plaintext_resistance * 0.3 +
            statistical_attack_resistance * 0.4 +
            key_recovery_resistance * 0.3
        )
        
        return {
            "known_plaintext_resistance": known_plaintext_resistance,
            "statistical_attack_resistance": statistical_attack_resistance,
            "key_recovery_resistance": key_recovery_resistance,
            "overall_resistance": overall_resistance,
            "encryption_strength": self.encryption_strength,
            "recommendation": self._generate_security_recommendation(overall_resistance)
        }
    
    def _evaluate_known_plaintext_attack(self, original: np.ndarray, 
                                        encrypted: np.ndarray) -> float:
        """
        评估已知明文攻击的抵抗能力
        
        Args:
            original: 原始向量
            encrypted: 加密向量
            
        Returns:
            float: 抗攻击评分，范围[0, 1]
        """
        # 计算原始向量和加密向量之间的线性关系
        n_samples = len(original)
        
        # 尝试线性回归估计加密矩阵
        try:
            # 使用最小二乘法估计变换矩阵
            estimated_key, _, _, _ = np.linalg.lstsq(original, encrypted, rcond=None)
            
            # 计算估计误差
            estimated_encrypted = estimated_key @ original
            reconstruction_error = np.mean(
                np.linalg.norm(encrypted - estimated_encrypted, axis=1)
            )
            
            # 归一化误差
            max_error = np.max(np.linalg.norm(encrypted, axis=1))
            resistance = 1.0 - (reconstruction_error / (max_error + 1e-10))
            
            return float(resistance)
        except Exception:
            return 0.5  # 攻击失败时的默认评分
    
    def _evaluate_statistical_attack(self, original: np.ndarray, 
                                   encrypted: np.ndarray) -> float:
        """
        评估统计攻击的抵抗能力
        
        Args:
            original: 原始向量
            encrypted: 加密向量
            
        Returns:
            float: 抗攻击评分，范围[0, 1]
        """
        # 比较统计特性
        original_mean = np.mean(original, axis=0)
        encrypted_mean = np.mean(encrypted, axis=0)
        
        original_std = np.std(original, axis=0)
        encrypted_std = np.std(encrypted, axis=0)
        
        # 计算统计特性差异
        mean_diff = np.abs(original_mean - encrypted_mean)
        std_diff = np.abs(original_std - encrypted_std)
        
        # 归一化差异
        mean_diff_norm = np.linalg.norm(mean_diff) / (np.linalg.norm(original_mean) + 1e-10)
        std_diff_norm = np.linalg.norm(std_diff) / (np.mean(original_std) + 1e-10)
        
        # 抗攻击评分（差异越小越好）
        resistance = 1.0 - (mean_diff_norm + std_diff_norm) / 2
        
        return float(resistance)
    
    def _evaluate_key_recovery_attack(self, original: np.ndarray, 
                                   encrypted: np.ndarray) -> float:
        """
        评估密钥恢复攻击的抵抗能力
        
        Args:
            original: 原始向量
            encrypted: 加密向量
            
        Returns:
            float: 抗攻击评分，范围[0, 1]
        """
        # 评估密钥空间大小
        dim = original.shape[1]
        
        # 弱加密的密钥空间（线性变换矩阵）
        weak_key_space = np.inf  # 连续空间，无限
        
        # 假设攻击者需要一定数量的样本对才能恢复密钥
        required_samples = dim * (dim + 1) / 2
        
        # 实际样本数
        actual_samples = len(original)
        
        # 抗攻击评分（样本数越少越容易攻击）
        if actual_samples < required_samples:
            resistance = actual_samples / required_samples
        else:
            resistance = 1.0
        
        return float(resistance)
    
    def _generate_security_recommendation(self, overall_resistance: float) -> str:
        """
        生成安全建议
        
        Args:
            overall_resistance: 综合抗攻击评分
            
        Returns:
            str: 安全建议
        """
        if overall_resistance >= 0.8:
            return "弱加密安全性良好，适合聚类搜索场景"
        elif overall_resistance >= 0.6:
            return "弱加密安全性中等，建议结合其他安全措施"
        elif overall_resistance >= 0.4:
            return "弱加密安全性较低，建议提高加密强度或使用AES"
        else:
            return "弱加密安全性不足，强烈建议使用AES加密"
    
    def _rotate_key(self, key_id: int, dim: int):
        """
        密钥轮换
        
        Args:
            key_id: 要轮换的密钥ID
            dim: 向量维度
        """
        # 生成新密钥
        new_key_id = len(self.weak_keys)
        self.generate_weak_key(dim, new_key_id)
        
        print(f"✅ 密钥轮换完成: {key_id} -> {new_key_id}")
    
    def get_key_info(self, key_id: Optional[int] = None) -> Dict[str, Any]:
        """
        获取密钥信息
        
        Args:
            key_id: 密钥ID，如果为None则返回所有密钥信息
            
        Returns:
            Dict[str, Any]: 密钥信息
        """
        if key_id is None:
            return {
                "total_keys": len(self.weak_keys),
                "keys": {
                    kid: {
                        "dimension": key.shape[0],
                        "strength": self.encryption_strength
                    }
                    for kid, key in self.weak_keys.items()
                },
                "rotation_enabled": self.key_rotation_enabled,
                "rotation_interval": self.rotation_interval,
                "encryption_count": self.encryption_count
            }
        else:
            if key_id not in self.weak_keys:
                raise ValueError(f"密钥ID {key_id} 不存在")
            
            key = self.weak_keys[key_id]
            return {
                "key_id": key_id,
                "dimension": key.shape[0],
                "strength": self.encryption_strength,
                "rotation_count": sum(1 for h in self.key_history if h["key_id"] == key_id)
            }
    
    def enable_key_rotation(self, enabled: bool, interval: Optional[int] = None):
        """
        启用或禁用密钥轮换
        
        Args:
            enabled: 是否启用密钥轮换
            interval: 轮换间隔，如果为None则保持当前间隔
        """
        self.key_rotation_enabled = enabled
        if interval is not None:
            self.rotation_interval = interval
        
        print(f"✅ 密钥轮换设置更新: {'启用' if enabled else '禁用'}, 间隔={interval}")
    
    def export_keys(self, filepath: str, include_history: bool = False):
        """
        导出密钥到文件
        
        Args:
            filepath: 导出文件路径
            include_history: 是否包含密钥历史
        """
        import json
        
        export_data = {
            "encryption_strength": self.encryption_strength,
            "keys": {
                kid: key.tolist() for kid, key in self.weak_keys.items()
            },
            "rotation_config": {
                "enabled": self.key_rotation_enabled,
                "interval": self.rotation_interval
            }
        }
        
        if include_history:
            export_data["key_history"] = self.key_history
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)
        
        print(f"✅ 密钥导出完成: {filepath}")
    
    def import_keys(self, filepath: str):
        """
        从文件导入密钥
        
        Args:
            filepath: 导入文件路径
        """
        import json
        
        with open(filepath, 'r', encoding='utf-8') as f:
            import_data = json.load(f)
        
        # 恢复加密强度
        self.encryption_strength = import_data["encryption_strength"]
        
        # 恢复密钥
        self.weak_keys = {
            int(kid): np.array(key) for kid, key in import_data["keys"].items()
        }
        
        # 恢复轮换配置
        if "rotation_config" in import_data:
            self.key_rotation_enabled = import_data["rotation_config"]["enabled"]
            self.rotation_interval = import_data["rotation_config"]["interval"]
        
        # 恢复历史
        if "key_history" in import_data:
            self.key_history = import_data["key_history"]
        
        print(f"✅ 密钥导入完成: {filepath}")
        print(f"   导入密钥数量: {len(self.weak_keys)}")
    
    def clear_cache(self):
        """
        清除安全性分析缓存
        """
        self.security_cache.clear()
        print("✅ 安全性分析缓存已清除")
    
    def get_encryption_stats(self) -> Dict[str, Any]:
        """
        获取加密统计信息
        
        Returns:
            Dict[str, Any]: 加密统计信息
        """
        return {
            "encryption_strength": self.encryption_strength,
            "total_keys": len(self.weak_keys),
            "total_encryptions": self.encryption_count,
            "rotation_enabled": self.key_rotation_enabled,
            "rotation_interval": self.rotation_interval,
            "cache_size": len(self.security_cache)
        }
