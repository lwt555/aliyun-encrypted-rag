#!/usr/bin/env python3
"""
客户端解密和重排序模块
实现用户端的解密、重排序和个性化功能
"""

import os
import sys
import json
import pickle
import hashlib
import time
import logging
from typing import List, Dict, Optional, Any, Tuple
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import traceback

# 添加项目路径（使用相对路径，兼容 Unix/Windows）
current_dir = os.path.abspath(os.path.dirname(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, '..'))
sys.path.insert(0, current_dir)
sys.path.insert(0, parent_dir)

from encryption import AESEncryptionManager
from key_manager import key_manager
from reranker import Reranker
from english_reranker import EnglishReranker
from device_utils import get_device, to_device, to_numpy
from config import USE_GPU, MIXED_PRECISION


class ClientSideReranker:
    """
    客户端重排序器
    
    实现用户端的解密、重排序和个性化功能。
    所有数据完全在本地处理，不上传服务器。
    
    功能：
    1. AES解密服务端返回的加密数据
    2. 使用Cross Encoder重排序结果
    3. 记录用户选择和反馈
    4. 更新个性化模型
    5. 批量处理优化
    """
    
    def __init__(self, user_key: str, custom_model_path: Optional[str] = None,
                 cache_size: int = 1000, enable_async: bool = True,
                 rerank_api_key: Optional[str] = None, rerank_model_name: str = "qwen3-rerank",
                 enable_keyword_matching: bool = False):
        """
        初始化客户端重排序器
        
        Args:
            user_key: 用户私有AES密钥
            custom_model_path: 可选的自定义Cross Encoder模型路径
            cache_size: 缓存大小
            enable_async: 是否启用异步处理
            rerank_api_key: 重排API密钥（用于Reranker）
            rerank_model_name: 重排模型名称
            enable_keyword_matching: 是否启用关键词匹配
        """
        # 验证密钥
        if not key_manager.validate_key(user_key):
            raise ValueError("提供的密钥无效，密钥长度至少为8个字符")
        
        self.user_key = user_key
        self.aes_manager = AESEncryptionManager(user_key)
        self.custom_model_path = custom_model_path
        
        # 缓存配置
        self.cache_size = cache_size
        self.query_cache: Dict[str, Any] = {}
        self.model_cache: Dict[str, Any] = {}
        
        # 异步处理配置
        self.enable_async = enable_async
        self.max_workers = 4
        
        # 用户历史记录
        self.user_history: List[Dict] = []
        self.history_file = "user_reranker_history.json"
        
        # Cross Encoder模型
        self.cross_encoder = None
        self.model_type = None
        self.model_loaded = None
        
        # 设备配置
        self.device = get_device()
        
        # Reranker实例（优先使用本地英文模型）
        self.reranker = None
        self.rerank_enabled = False

        # 创建日志记录器
        self.logger = logging.getLogger('client_reranker')

        try:
            # 优先使用本地英文重排序模型（不需要API key）
            self.logger.info("🔄 开始初始化英文重排序模型: cross-encoder/ms-marco-MiniLM-L-6-v2")
            self.reranker = EnglishReranker()
            self.rerank_enabled = True
            # 设置正确的模型类型和加载状态
            self.model_type = "english"
            self.model_loaded = True
            self.logger.info("✅ 英文重排序模型初始化成功")
        except Exception as e:
            self.logger.warning(f"❌ 英文重排序模型初始化失败: {type(e).__name__}: {e}")
            # 如果本地模型初始化失败，尝试使用API模型
            self.logger.info("🔄 尝试使用API模型...")
            
            # 如果没有显式传入API key，则从环境变量中读取（按优先级）
            if not rerank_api_key:
                env_candidates = ['RERANKER_API_KEY', 'DASHSCOPE_API_KEY', 'DASH_SCOPE_API_KEY']
                found = None
                for name in env_candidates:
                    val = os.environ.get(name)
                    if val:
                        found = (name, val)
                        break
                if found:
                    used_name, used_val = found
                    # 打印已使用的环境变量（掩码除前4和后4字符）
                    masked = used_val if len(used_val) <= 12 else f"{used_val[:4]}...{used_val[-4:]}"
                    self.logger.info(f"ℹ️ 使用环境变量 {used_name} 作为 rerank_api_key: {masked}")
                    rerank_api_key = used_val
                else:
                    self.logger.warning("⚠️ 未找到 rerank_api_key 环境变量（尝试: RERANKER_API_KEY, DASHSCOPE_API_KEY, DASH_SCOPE_API_KEY）")

            if rerank_api_key:
                try:
                    self.logger.info(f"🔄 开始初始化Reranker: {rerank_model_name}")
                    try:
                        import dashscope
                        ds_ver = getattr(dashscope, '__version__', '未知')
                        self.logger.debug(f"   DashScope版本: {ds_ver}")
                    except Exception as imp_exc:
                        self.logger.debug(f"   ⚠️ 无法导入 dashscope: {imp_exc}")

                    # 初始化Reranker
                    self.reranker = Reranker(api_key=rerank_api_key, model_name=rerank_model_name)
                    self.rerank_enabled = True
                    self.logger.info(f"✅ Reranker初始化成功: {rerank_model_name}")
                except Exception as e:
                    self.logger.error(f"❌ Reranker初始化失败: {type(e).__name__}: {e}")
                    import traceback
                    traceback.print_exc()
                    # 明确标记为未启用
                    self.rerank_enabled = False
            else:
                self.logger.warning("⚠️ 未配置可用的重排序模型")
        
        # 性能统计
        self.performance_stats = {
            "total_queries": 0,
            "total_decryptions": 0,
            "total_rerankings": 0,
            "avg_decryption_time": 0.0,
            "avg_reranking_time": 0.0,
            "cache_hits": 0,
            "cache_misses": 0
        }
        
        # 关键词匹配器
        self.enable_keyword_matching = enable_keyword_matching
        self.keyword_matcher = None
        
        if self.enable_keyword_matching:
            try:
                from client_keyword_matcher import ClientKeywordMatcher
                self.keyword_matcher = ClientKeywordMatcher(
                    enable_fuzzy_match=True,
                    enable_synonym_expansion=True,
                    similarity_threshold=0.7
                )
                self.logger.info(f"✅ 关键词匹配器初始化成功")
            except Exception as e:
                self.logger.warning(f"⚠️ 关键词匹配器初始化失败: {e}")
                self.enable_keyword_matching = False
        
        # 加载Cross Encoder模型
        self._load_cross_encoder()
        
        # 加载历史记录
        self._load_history()
        
        self.logger.info(f"✅ 客户端重排序器初始化完成")
        self.logger.info(f"   异步处理: {'启用' if self.enable_async else '禁用'}")
        self.logger.info(f"   缓存大小: {self.cache_size}")
        self.logger.info(f"   历史记录数: {len(self.user_history)}")
        self.logger.info(f"   Reranker: {'启用' if self.rerank_enabled else '禁用'}")
    
    def _load_cross_encoder(self):
        """
        加载Cross Encoder模型
        
        只支持：
        - qwen3-rerank 模型（通过 rerank_api_key）
        - 用户自定义模型路径
        """
        try:
            # 优先使用自定义模型
            if self.custom_model_path:
                model_name = self.custom_model_path
                self.logger.info(f"使用自定义模型: {model_name}")
                
                try:
                    from sentence_transformers import CrossEncoder
                    self.model_type = "custom"
                    self.cross_encoder = CrossEncoder(model_name, device=self.device)
                    self.model_loaded = True
                    self.logger.info(f"✅ 自定义Cross Encoder加载成功")
                    self.logger.info(f"   设备: {self.device}")
                    return
                except ImportError:
                    raise ImportError("sentence-transformers未安装，无法加载自定义模型")
                except Exception as e:
                    raise RuntimeError(f"自定义模型加载失败: {e}")
            
            # 使用 qwen3-rerank 模型
            if self.rerank_enabled and self.reranker:
                self.logger.info(f"使用 qwen3-rerank 模型")
                self.cross_encoder = "qwen3_rerank"
                self.model_type = "qwen3"
                self.model_loaded = True
                self.logger.info(f"✅ qwen3-rerank 模型已配置")
                return
            
            # 如果没有配置任何模型，则仅记录警告并禁用重排序功能（更宽容）
            error_msg = "未配置可用的重排序模型。请提供 rerank_api_key 或 custom_model_path 来启用重排序。"
            self.logger.warning(f"⚠️ {error_msg}")
            # 保持 model_loaded=False, rerank_enabled 如实反映当前状态，函数正常返回
            return
        except Exception as e:
            error_msg = f"Cross Encoder加载失败: {e}\n"
            error_msg += "请检查：\n"
            error_msg += "  1. rerank_api_key 是否正确配置\n"
            error_msg += "  2. custom_model_path 路径是否正确\n"
            error_msg += "  3. 网络连接是否正常（对于在线模型）"
            self.logger.error(f"❌ {error_msg}")
            # 不再抛出异常，降级为不可用重排序器
            self.model_loaded = False
            self.rerank_enabled = False
            return
    
    def _load_history(self):
        """
        加载用户历史记录
        """
        if os.path.exists(self.history_file):
            try:
                with open(self.history_file, 'r', encoding='utf-8') as f:
                    content = f.read()

                try:
                    # 先尝试完整解析
                    self.user_history = json.loads(content)
                except Exception:
                    # 如果文件中包含多段 JSON 或被截断，尝试解析第一段有效 JSON
                    try:
                        decoder = json.JSONDecoder()
                        obj, idx = decoder.raw_decode(content)
                        self.user_history = obj
                        # 将修复后的干净 JSON 覆写回文件，清理残留数据
                        try:
                            with open(self.history_file, 'w', encoding='utf-8') as wf:
                                json.dump(self.user_history, wf, indent=2, ensure_ascii=False)
                        except Exception:
                            pass
                    except Exception as e2:
                        self.logger.warning(f"⚠️ 历史记录解析失败: {e2}")
                        self.user_history = []

                self.logger.info(f"✅ 历史记录加载完成: {len(self.user_history)} 条记录")
            except Exception as e:
                self.logger.warning(f"⚠️ 历史记录加载失败: {e}")
                self.user_history = []

    def test_reranker(self, query: str = "测试 查询", top_k: int = 5) -> Optional[List[Dict]]:
        """
        简单测试Reranker能否正常工作（用于独立检查API/模型联通性）
        返回重排结果或None并打印详细信息。
        """
        if not self.rerank_enabled or not self.reranker:
            self.logger.warning("⚠️ Reranker 未启用或未正确初始化")
            return None

        # 构造示例文档
        sample_docs = [
            {"content": "这是有关自然语言处理的示例段落，包含模型、检索和重排序测试内容。"},
            {"content": "这是另一个示例文档，讨论Python编程与数据处理。"},
            {"content": "本段落用于测试重排API的响应和分数排序效果。"}
        ]

        try:
            self.logger.info(f"🔬 运行Reranker测试: query='{query}' top_k={top_k}")
            reranked = self.reranker.rerank_documents(query, sample_docs, top_k=top_k)
            self.logger.info(f"✅ Reranker测试成功，返回 {len(reranked)} 条结果")
            for i, doc in enumerate(reranked[:top_k]):
                score = doc.get('score_rerank', doc.get('final_score', None))
                self.logger.info(f"  {i+1}. score={score} content={doc.get('content','')[:60]}...")
            return reranked
        except Exception as e:
            self.logger.error(f"❌ Reranker测试调用失败: {type(e).__name__}: {e}")
            return None
    
    def _save_history(self):
        """
        保存用户历史记录
        """
        try:
            with open(self.history_file, 'w', encoding='utf-8') as f:
                json.dump(self.user_history, f, indent=2, ensure_ascii=False)
        except Exception as e:
            self.logger.error(f"❌ 历史记录保存失败: {e}")
    
    def decrypt_and_rerank(self, encrypted_clusters: List[Dict], 
                        query: str, top_k: Optional[int] = None) -> List[Dict]:
        """
        解密并重排序聚类结果
        
        Args:
            encrypted_clusters: 服务端返回的加密聚类块列表
            query: 用户查询文本
            top_k: 返回的top_k结果，如果为None则返回所有结果
            
        Returns:
            List[Dict]: 重排序后的结果列表，按相关性分数排序
        """
        start_time = time.time()
        
        # 检查缓存
        cache_key = self._generate_cache_key(encrypted_clusters, query)
        if cache_key in self.query_cache:
            self.performance_stats["cache_hits"] += 1
            self.logger.info(f"✅ 缓存命中，返回缓存结果")
            return self.query_cache[cache_key]
        
        self.performance_stats["cache_misses"] += 1
        self.logger.info(f"🔍 开始解密和重排序: {len(encrypted_clusters)} 个聚类块")
        
        # 步骤1: 解密聚类块
        decrypted_clusters = self._decrypt_clusters(encrypted_clusters)
        decryption_time = time.time() - start_time
        self.logger.info(f"✅ 解密完成: {len(decrypted_clusters)} 个聚类块 ({decryption_time:.2f}s)")
        
        # 步骤2: 重排序
        reranked_results = self._rerank_results(decrypted_clusters, query)
        reranking_time = time.time() - start_time - decryption_time
        self.logger.info(f"✅ 重排序完成: {len(reranked_results)} 个结果 ({reranking_time:.2f}s)")
        
        # 步骤3: 应用top_k限制
        if top_k is not None and len(reranked_results) > top_k:
            reranked_results = reranked_results[:top_k]
        
        # 更新缓存
        self._update_cache(cache_key, reranked_results)
        
        # 更新性能统计
        self.performance_stats["total_queries"] += 1
        self.performance_stats["total_decryptions"] += len(encrypted_clusters)
        self.performance_stats["total_rerankings"] += len(reranked_results)
        
        # 更新平均解密时间
        old_avg = self.performance_stats["avg_decryption_time"]
        old_count = self.performance_stats["total_decryptions"] - len(encrypted_clusters)
        if self.performance_stats["total_decryptions"] > 0:
            self.performance_stats["avg_decryption_time"] = (
                (old_avg * old_count + decryption_time * len(encrypted_clusters)) /
                self.performance_stats["total_decryptions"]
            )
        
        # 更新平均重排序时间
        old_avg = self.performance_stats["avg_reranking_time"]
        old_count = self.performance_stats["total_rerankings"] - len(reranked_results)
        if self.performance_stats["total_rerankings"] > 0:
            self.performance_stats["avg_reranking_time"] = (
                (old_avg * old_count + reranking_time * len(reranked_results)) /
                self.performance_stats["total_rerankings"]
            )
        
        total_time = time.time() - start_time
        self.logger.info(f"✅ 总耗时: {total_time:.2f}s")
        
        return reranked_results
    
    def _decrypt_clusters(self, encrypted_clusters: List[Dict]) -> List[Dict]:
        """
        解密聚类块
        
        Args:
            encrypted_clusters: 加密的聚类块列表
            
        Returns:
            List[Dict]: 解密后的聚类块列表
        """
        if not self.enable_async:
            return self._decrypt_clusters_sync(encrypted_clusters)
        else:
            return self._decrypt_clusters_async(encrypted_clusters)
    
    def _decrypt_clusters_sync(self, encrypted_clusters: List[Dict]) -> List[Dict]:
        """
        同步解密聚类块
        
        Args:
            encrypted_clusters: 加密的聚类块列表
            
        Returns:
            List[Dict]: 解密后的聚类块列表
        """
        decrypted_clusters = []
        
        for i, cluster in enumerate(encrypted_clusters):
            try:
                decrypted_cluster = self._decrypt_single_cluster(cluster)
                decrypted_clusters.append(decrypted_cluster)
                
                if (i + 1) % 10 == 0:
                    self.logger.info(f"   解密进度: {i + 1}/{len(encrypted_clusters)}")
                    
            except Exception as e:
                self.logger.error(f"❌ 解密聚类块 {i} 失败: {e}")
                continue
        
        return decrypted_clusters
    
    def _decrypt_clusters_async(self, encrypted_clusters: List[Dict]) -> List[Dict]:
        """
        异步解密聚类块
        
        Args:
            encrypted_clusters: 加密的聚类块列表
            
        Returns:
            List[Dict]: 解密后的聚类块列表
        """
        decrypted_clusters = [None] * len(encrypted_clusters)
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_index = {
                executor.submit(self._decrypt_single_cluster, cluster): i
                for i, cluster in enumerate(encrypted_clusters)
            }
            
            completed = 0
            for future in as_completed(future_to_index):
                index = future_to_index[future]
                try:
                    decrypted_clusters[index] = future.result()
                    completed += 1
                    
                    if completed % 10 == 0:
                        self.logger.info(f"   解密进度: {completed}/{len(encrypted_clusters)}")
                        
                except Exception as e:
                    self.logger.error(f"❌ 解密聚类块 {index} 失败: {e}")
                    decrypted_clusters[index] = None
        
        return [c for c in decrypted_clusters if c is not None]
    
    def _decrypt_single_cluster(self, cluster: Dict) -> Dict:
        """
        解密单个聚类块
        
        Args:
            cluster: 加密的聚类块
            
        Returns:
            Dict: 解密后的聚类块
        """
        decrypted_cluster = cluster.copy()
        
        # 解密向量
        if "encrypted_vector" in cluster:
            encrypted_vector = cluster["encrypted_vector"]
            if isinstance(encrypted_vector, tuple):
                ciphertext, tag = encrypted_vector
            else:
                ciphertext = encrypted_vector
                tag = b""
            
            decrypted_vector = self.aes_manager.decrypt_vector(ciphertext, tag)
            decrypted_cluster["vector"] = decrypted_vector
            del decrypted_cluster["encrypted_vector"]
        
        # 解密关键词
        if "encrypted_keywords" in cluster:
            encrypted_keywords = cluster["encrypted_keywords"]
            decrypted_keywords = []
            
            for encrypted_kw in encrypted_keywords:
                try:
                    decrypted_kw = self._decrypt_text(encrypted_kw)
                    decrypted_keywords.append(decrypted_kw)
                except Exception as e:
                    continue
            
            decrypted_cluster["keywords"] = decrypted_keywords
            del decrypted_cluster["encrypted_keywords"]
        
        # 解密文本内容
        if "encrypted_content" in cluster:
            encrypted_content = cluster["encrypted_content"]
            decrypted_content = self._decrypt_text(encrypted_content)
            decrypted_cluster["content"] = decrypted_content
            del decrypted_cluster["encrypted_content"]
        
        # 解密加密块字典（来自encryption_manager.encrypted_chunks）
        if "encrypted_chunks" in cluster:
            encrypted_chunks_dict = cluster["encrypted_chunks"]
            decrypted_chunks = []
            
            for chunk_id, encrypted_chunk in encrypted_chunks_dict.items():
                try:
                    decrypted_chunk = self._decrypt_encrypted_chunk(encrypted_chunk)
                    if decrypted_chunk:
                        decrypted_chunks.append({
                            "chunk_id": chunk_id,
                            "content": decrypted_chunk
                        })
                except Exception as e:
                    print(f"⚠️ 解密块 {chunk_id} 失败: {e}")
                    continue
            
            decrypted_cluster["chunks"] = decrypted_chunks
            del decrypted_cluster["encrypted_chunks"]
        
        return decrypted_cluster
    
    def _decrypt_encrypted_chunk(self, encrypted_chunk) -> Optional[str]:
        """
        解密加密的文本块
        
        Args:
            encrypted_chunk: 加密的文本块（可能是字节或字典）
            
        Returns:
            Optional[str]: 解密后的文本，失败返回None
        """
        try:
            # 如果是字典，说明是属性基加密的
            if isinstance(encrypted_chunk, dict) and "ciphertext" in encrypted_chunk:
                # 属性基加密的块，需要先解密属性基加密
                # 这里简化处理，假设客户端有相应的解密能力
                # 由于客户端没有abe_manager，我们跳过属性基加密的块
                self.logger.warning(f"⚠️ 跳过属性基加密的块（需要ABE解密）")
                return None
            
            # 如果是字节，直接解密
            elif isinstance(encrypted_chunk, bytes):
                # 尝试使用Pi2Lev的对称密钥解密
                # 注意：这里需要使用与encryption_manager相同的密钥
                # 由于客户端无法访问pi2lev_key，我们需要使用AES密钥解密
                return self._decrypt_bytes(encrypted_chunk)
            
            # 如果是字符串（十六进制），转换为字节后解密
            elif isinstance(encrypted_chunk, str):
                try:
                    encrypted_chunk_bytes = bytes.fromhex(encrypted_chunk)
                    return self._decrypt_bytes(encrypted_chunk_bytes)
                except ValueError:
                    # 不是十六进制字符串，可能是其他格式
                    self.logger.warning(f"⚠️ 无法解密字符串格式的加密块")
                    return None
            
            else:
                self.logger.warning(f"⚠️ 未知的加密块类型: {type(encrypted_chunk)}")
                return None
                
        except Exception as e:
            self.logger.warning(f"⚠️ 解密加密块失败: {e}")
            return None
    
    def _decrypt_bytes(self, encrypted_bytes: bytes) -> str:
        """
        解密字节数据
        
        Args:
            encrypted_bytes: 加密的字节数据
            
        Returns:
            str: 解密后的文本
        """
        try:
            # 使用AES-GCM解密
            # 假设格式为: nonce(12) + ciphertext_with_tag
            if len(encrypted_bytes) < 12 + 16:
                raise ValueError("加密数据长度不足")
            
            nonce = encrypted_bytes[:12]
            ciphertext_with_tag = encrypted_bytes[12:]
            
            text_bytes = self.aes_manager.aesgcm.decrypt(nonce, ciphertext_with_tag, None)
            return text_bytes.decode('utf-8')
        except Exception as e:
            raise ValueError(f"字节解密失败: {e}")
    
    def _decrypt_text(self, encrypted_hex: str) -> str:
        """
        解密文本内容
        
        Args:
            encrypted_hex: 加密后的文本（十六进制字符串）
            
        Returns:
            str: 解密后的文本
        """
        try:
            nonce = bytes.fromhex(encrypted_hex[:24])
            ciphertext_with_tag = bytes.fromhex(encrypted_hex[24:])
            text_bytes = self.aes_manager.aesgcm.decrypt(nonce, ciphertext_with_tag, None)
            return text_bytes.decode('utf-8')
        except Exception as e:
            raise ValueError(f"文本解密失败: {e}")
    
    def _rerank_results(self, decrypted_clusters: List[Dict], 
                       query: str) -> List[Dict]:
        """
        重排序解密后的结果
        
        Args:
            decrypted_clusters: 解密后的聚类块列表
            query: 用户查询文本
            
        Returns:
            List[Dict]: 重排序后的结果列表
        """
        if not decrypted_clusters:
            return []
        
        # 提取所有文档块，回退策略：
        # 1) 优先使用 cluster['chunks']（如果存在且非空）
        # 2) 否则尝试使用 cluster['content']（如果存在）
        # 3) 否则记录该簇无法构造文档并跳过
        all_chunks = []
        for i, cluster in enumerate(decrypted_clusters):
            # 调试信息：列出簇的关键字段
            cluster_keys = list(cluster.keys()) if isinstance(cluster, dict) else []
            self.logger.debug(f"   调试: 簇[{i}] keys={cluster_keys}")

            if "chunks" in cluster and cluster.get("chunks"):
                all_chunks.extend(cluster["chunks"])
            elif cluster.get("content"):
                # 将簇级内容包装为文档块格式
                all_chunks.append({
                    "chunk_id": cluster.get("chunk_id", f"cluster_{i}"),
                    "content": cluster.get("content")
                })
            else:
                # 无 chunks 且无 content，记录并继续
                self.logger.warning(f"⚠️ 簇[{i}] 没有可重排序的块，跳过 (keys={cluster_keys})")

        self.logger.info(f"🔍 重排序: {len(all_chunks)} 个文档")
        self.logger.info(f"   模型类型: {self.model_type}")
        
        # 使用英文重排序模型（本地cross-encoder）
        if self.model_type == "english" and self.rerank_enabled and self.reranker:
            self.logger.info(f"🔄 使用英文重排序模型进行重排序")
            try:
                # 准备文档内容
                documents = []
                for chunk in all_chunks:
                    doc = chunk.copy()
                    if "content" not in doc:
                        doc["content"] = ""
                    documents.append(doc)
                
                # 调用EnglishReranker进行重排
                reranked_docs = self.reranker.rerank_documents(query, documents, top_k=len(documents))
                
                # 处理重排结果
                final_results = []
                for doc in reranked_docs:
                    doc_copy = doc.copy()
                    doc_copy["final_score"] = doc_copy.get("score_rerank", 0.0)
                    doc_copy["relevance_score"] = doc_copy["final_score"]
                    final_results.append(doc_copy)
                
                # 使用关键词匹配增强结果
                if self.enable_keyword_matching and self.keyword_matcher:
                    final_results = self._enhance_with_keywords(final_results, query)
                
                self.logger.info(f"✅ 英文重排序模型重排序完成")
                return final_results
            except Exception as e:
                error_msg = f"英文重排序模型重排失败: {type(e).__name__}: {e}"
                self.logger.error(f"❌ {error_msg}")
                traceback.print_exc()
                # 回退：对原始文档使用默认重排分数并返回
                final_results = []
                for chunk in all_chunks:
                    doc_copy = chunk.copy()
                    doc_copy["score_rerank"] = 0.0
                    doc_copy["final_score"] = 0.0
                    doc_copy["relevance_score"] = 0.0
                    final_results.append(doc_copy)
                self.logger.warning("⚠️ 已回退到默认重排分数，继续返回结果")
                return final_results
        
        # 使用 qwen3-rerank 模型
        elif self.model_type == "qwen3" and self.rerank_enabled and self.reranker:
            self.logger.info(f"🔄 使用 qwen3-rerank 进行重排序")
            try:
                # 准备文档内容
                documents = []
                for chunk in all_chunks:
                    doc = chunk.copy()
                    if "content" not in doc:
                        doc["content"] = ""
                    documents.append(doc)
                
                # 调用Reranker进行重排
                try:
                    reranked_docs = self.reranker.rerank_documents(query, documents, top_k=len(documents))
                    # 计算最终分数
                    try:
                        final_results = self.reranker.calculate_final_score(reranked_docs, rerank_weight=0.6)
                    except Exception as e:
                        self.logger.warning(f"⚠️ 计算最终分数失败，使用回退分数: {e}")
                        traceback.print_exc()
                        final_results = []
                        for doc in reranked_docs:
                            doc_copy = doc.copy()
                            doc_copy["final_score"] = doc_copy.get("score_rerank", 0.0)
                            doc_copy["relevance_score"] = doc_copy["final_score"]
                            final_results.append(doc_copy)
                except Exception as e:
                    error_msg = f"qwen3-rerank 调用失败或抛出异常: {type(e).__name__}: {e}"
                    self.logger.error(f"❌ {error_msg}")
                    traceback.print_exc()
                    # 回退：对原始文档使用默认重排分数
                    final_results = []
                    for doc in documents:
                        doc_copy = doc.copy()
                        doc_copy["score_rerank"] = doc_copy.get("score_rerank", 0.0)
                        doc_copy["final_score"] = doc_copy.get("score_rerank", 0.0)
                        doc_copy["relevance_score"] = doc_copy["final_score"]
                        final_results.append(doc_copy)
                
                # 将final_score映射为relevance_score以保持兼容性
                for doc in final_results:
                    doc["relevance_score"] = doc["final_score"]
                
                # 使用关键词匹配增强结果
                if self.enable_keyword_matching and self.keyword_matcher:
                    final_results = self._enhance_with_keywords(final_results, query)
                
                self.logger.info(f"✅ qwen3-rerank 重排序完成")
                return final_results
            except Exception as e:
                error_msg = f"qwen3-rerank 重排失败: {type(e).__name__}: {e}"
                self.logger.error(f"❌ {error_msg}")
                traceback.print_exc()
                # 回退：对原始文档使用默认重排分数并返回，而不是抛出异常
                final_results = []
                for doc in documents:
                    doc_copy = doc.copy()
                    doc_copy["score_rerank"] = doc_copy.get("score_rerank", 0.0)
                    doc_copy["final_score"] = doc_copy.get("score_rerank", 0.0)
                    doc_copy["relevance_score"] = doc_copy["final_score"]
                    final_results.append(doc_copy)
                self.logger.warning("⚠️ 已回退到默认重排分数，继续返回结果")
                return final_results
        
        # 使用自定义模型
        elif self.model_type == "custom":
            self.logger.info(f"🔄 使用自定义模型进行重排序")
            try:
                from sentence_transformers import CrossEncoder
                
                # 准备输入对
                pairs = [(query, chunk.get("content", "")) for chunk in all_chunks]
                
                # 计算分数(CrossEncoder会自动使用GPU)
                scores = self.cross_encoder.predict(pairs, convert_to_numpy=True)
                
                # 添加分数到结果
                scored_results = []
                for chunk, score in zip(all_chunks, scores):
                    result = chunk.copy()
                    result["relevance_score"] = float(score)
                    scored_results.append(result)
                
                # 按分数排序
                scored_results.sort(key=lambda x: x["relevance_score"], reverse=True)
                
                # 使用关键词匹配增强结果
                if self.enable_keyword_matching and self.keyword_matcher:
                    scored_results = self._enhance_with_keywords(scored_results, query)
                
                self.logger.info(f"✅ 自定义模型重排序完成")
                return scored_results
            except Exception as e:
                error_msg = f"自定义模型重排序失败: {type(e).__name__}: {e}"
                self.logger.error(f"❌ {error_msg}")
                raise RuntimeError(error_msg)
        
        else:
            error_msg = "未配置可用的重排序模型\n"
            error_msg += "请提供以下之一：\n"
            error_msg += "  1. 英文重排序模型（默认自动初始化）\n"
            error_msg += "  2. rerank_api_key: 使用 qwen3-rerank 模型\n"
            error_msg += "  3. custom_model_path: 使用自定义模型路径"
            self.logger.error(f"❌ {error_msg}")
            raise RuntimeError(error_msg)
    
    def _enhance_with_keywords(self, results: List[Dict], query: str) -> List[Dict]:
        """
        使用关键词匹配增强重排序结果
        
        Args:
            results: 重排序后的结果列表
            query: 用户查询文本
            
        Returns:
            List[Dict]: 增强后的结果列表
        """
        if not self.keyword_matcher:
            return results
        
        # 提取查询关键词
        query_keywords = query.split()
        
        # 为每个结果添加关键词匹配分数
        for result in results:
            content = result.get("content", "")
            
            # 执行关键词匹配
            keyword_matches = self.keyword_matcher.match_keywords(
                content,
                query_keywords,
                top_k=5
            )
            
            # 计算关键词匹配分数
            keyword_score = 0.0
            if keyword_matches:
                keyword_score = sum(match["score"] for match in keyword_matches) / len(keyword_matches)
            
            # 融合关键词分数和相关性分数
            relevance_score = result.get("relevance_score", 0.0)
            keyword_weight = 0.3
            semantic_weight = 0.7
            
            # 计算最终分数
            final_score = (semantic_weight * relevance_score + keyword_weight * keyword_score)
            
            # 更新结果
            result["keyword_score"] = keyword_score
            result["final_score"] = final_score
            result["relevance_score"] = final_score
            result["keyword_matches"] = keyword_matches
        
        # 按最终分数重新排序
        results.sort(key=lambda x: x["relevance_score"], reverse=True)
        
        self.logger.info(f"✅ 关键词增强完成: {len(results)} 个结果")
        
        return results
    
    
    def _generate_cache_key(self, encrypted_clusters: List[Dict], 
                        query: str) -> str:
        """
        生成缓存键
        
        Args:
            encrypted_clusters: 加密的聚类块列表
            query: 查询文本
            
        Returns:
            str: 缓存键
        """
        # 使用查询文本和聚类块ID生成哈希
        cluster_ids = [c.get("chunk_id", "") for c in encrypted_clusters]
        key_str = f"{query}:{':'.join(cluster_ids)}"
        return hashlib.md5(key_str.encode()).hexdigest()
    
    def _update_cache(self, cache_key: str, results: List[Dict]):
        """
        更新缓存
        
        Args:
            cache_key: 缓存键
            results: 结果列表
        """
        if len(self.query_cache) >= self.cache_size:
            # 删除最旧的缓存项
            oldest_key = next(iter(self.query_cache))
            del self.query_cache[oldest_key]
        
        self.query_cache[cache_key] = results
    
    def record_user_selection(self, query: str, selected_results: List[Dict], 
                          feedback_score: Optional[float] = None):
        """
        记录用户选择
        
        Args:
            query: 用户查询
            selected_results: 用户选择的结果列表
            feedback_score: 用户反馈分数（可选）
        """
        record = {
            "timestamp": datetime.now().isoformat(),
            "query": query,
            "selected_results": selected_results,
            "feedback_score": feedback_score,
            "num_results": len(selected_results)
        }
        
        self.user_history.append(record)
        self._save_history()
        
        print(f"✅ 用户选择已记录: 查询='{query}', 结果数={len(selected_results)}")
    
    def get_history_statistics(self) -> Dict[str, Any]:
        """
        获取历史数据统计
        
        Returns:
            Dict[str, Any]: 历史统计信息
        """
        if not self.user_history:
            return {
                "total_queries": 0,
                "total_selections": 0,
                "avg_results_per_query": 0,
                "avg_feedback_score": None,
                "most_common_queries": [],
                "query_frequency": {}
            }
        
        total_queries = len(self.user_history)
        total_selections = sum(r["num_results"] for r in self.user_history)
        avg_results = total_selections / total_queries if total_queries > 0 else 0
        
        # 计算平均反馈分数
        feedback_scores = [r["feedback_score"] for r in self.user_history 
                        if r["feedback_score"] is not None]
        avg_feedback = np.mean(feedback_scores) if feedback_scores else None
        
        # 统计查询频率
        query_freq = {}
        for record in self.user_history:
            query = record["query"]
            query_freq[query] = query_freq.get(query, 0) + 1
        
        # 获取最常见的查询
        most_common = sorted(query_freq.items(), key=lambda x: x[1], reverse=True)[:10]
        
        return {
            "total_queries": total_queries,
            "total_selections": total_selections,
            "avg_results_per_query": avg_results,
            "avg_feedback_score": avg_feedback,
            "most_common_queries": most_common,
            "query_frequency": query_freq
        }
    
    def export_history_data(self, filepath: str, format: str = "json"):
        """
        导出历史数据用于模型训练
        
        Args:
            filepath: 导出文件路径
            format: 导出格式（'json' 或 'csv'）
        """
        try:
            if format == "json":
                with open(filepath, 'w', encoding='utf-8') as f:
                    json.dump(self.user_history, f, indent=2, ensure_ascii=False)
            elif format == "csv":
                import csv
                with open(filepath, 'w', encoding='utf-8', newline='') as f:
                    if self.user_history:
                        writer = csv.DictWriter(f, fieldnames=self.user_history[0].keys())
                        writer.writeheader()
                        writer.writerows(self.user_history)
            else:
                raise ValueError(f"不支持的格式: {format}")
            
            print(f"✅ 历史数据导出完成: {filepath}")
        except Exception as e:
            print(f"❌ 历史数据导出失败: {e}")
            raise
    
    def update_cross_encoder(self, training_data: List[Dict], 
                         epochs: int = 3, batch_size: int = 16):
        """
        使用历史数据更新Cross Encoder（仅支持自定义模型）
        
        Args:
            training_data: 训练数据列表，每个元素包含query和正样本
            epochs: 训练轮数
            batch_size: 批次大小
        """
        if not self.model_loaded or self.model_type != "custom":
            print("⚠️ Cross Encoder未加载或不支持更新（仅自定义模型可更新）")
            return
        
        print(f"🔄 开始更新自定义模型: {len(training_data)} 条训练数据")
        
        try:
            from sentence_transformers import InputExample
            
            # 准备训练数据
            train_examples = []
            for data in training_data:
                query = data["query"]
                positive = data["positive"]
                train_examples.append(InputExample(texts=[query, positive]))
            
            # 训练模型
            self.cross_encoder.fit(
                train_examples,
                epochs=epochs,
                batch_size=batch_size,
                show_progress_bar=True
            )
            
            print(f"✅ 自定义模型更新完成")
        except Exception as e:
            print(f"❌ 自定义模型更新失败: {e}")
            raise
    
    def evaluate_model_performance(self, test_data: List[Dict]) -> Dict[str, float]:
        """
        评估模型性能
        
        Args:
            test_data: 测试数据列表
            
        Returns:
            Dict[str, float]: 性能指标
        """
        if not test_data:
            return {
                "accuracy": 0.0,
                "precision": 0.0,
                "recall": 0.0,
                "f1_score": 0.0
            }
        
        print(f"📊 评估模型性能: {len(test_data)} 条测试数据")
        
        correct = 0
        total = len(test_data)
        
        for data in test_data:
            query = data["query"]
            positive = data["positive"]
            negatives = data.get("negatives", [])
            
            # 准备候选结果
            candidates = [positive] + negatives
            
            # 重排序
            reranked = self._rerank_results(
                [{"content": c} for c in candidates],
                query
            )
            
            # 检查正样本是否排在第一位
            if reranked and reranked[0]["content"] == positive:
                correct += 1
        
        accuracy = correct / total if total > 0 else 0.0
        
        return {
            "accuracy": accuracy,
            "precision": accuracy,
            "recall": accuracy,
            "f1_score": accuracy
        }
    
    def save_user_model(self, filepath: str):
        """
        保存用户特定的模型（仅支持自定义模型）
        
        Args:
            filepath: 模型保存路径
        """
        if not self.model_loaded or self.model_type != "custom":
            print("⚠️ Cross Encoder未加载或不支持保存（仅自定义模型可保存）")
            return
        
        try:
            self.cross_encoder.save(filepath)
            print(f"✅ 自定义模型已保存: {filepath}")
        except Exception as e:
            print(f"❌ 模型保存失败: {e}")
            raise
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """
        获取性能统计信息
        
        Returns:
            Dict[str, Any]: 性能统计
        """
        return self.performance_stats.copy()
    
    def clear_cache(self):
        """
        清除缓存
        """
        self.query_cache.clear()
        self.model_cache.clear()
        print("✅ 缓存已清除")
    
    def clear_history(self):
        """
        清除历史记录
        """
        self.user_history.clear()
        self._save_history()
        print("✅ 历史记录已清除")
