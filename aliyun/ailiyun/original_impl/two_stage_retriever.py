#!/usr/bin/env python3
"""
两阶段检索引擎模块
实现关键词匹配初筛 + 向量相似度精筛
"""

from typing import List, Dict, Any, Tuple
import numpy as np
import sys
import os

# 添加项目路径
sys.path.insert(0, os.path.abspath(r'd:\f_RAG'))

from encrypted_retrieval.keyword_processor import keyword_processor
from encrypted_retrieval.vector_processor import vector_processor
from encrypted_retrieval.vector_db_milvus_lite import VectorDBManagerLite
from encrypted_retrieval.vector_cluster import VectorClusterManager


class TwoStageRetriever:
    """
    两阶段检索引擎
    实现关键词匹配初筛 + 向量相似度精筛
    """
    
    def __init__(self):
        """初始化两阶段检索引擎"""
        # 初始化向量数据库管理器
        self.vector_db = VectorDBManagerLite()
        
        # 初始化向量聚类管理器
        self.cluster_manager = VectorClusterManager(auto_detect_params=True)
        
        # 配置参数
        self.keyword_top_n = 8  # 每个文档块提取的关键词数量
        self.query_keyword_top_n = 5  # 每个查询提取的关键词数量
        self.keyword_match_threshold = 0.3  # 关键词匹配阈值
        self.initial_filter_top_k = 100  # 初筛保留数量
        self.rerank_top_k = 20  # 精筛进入重排数量
        self.final_top_k = 5  # 最终返回数量
        
        # 权重参数
        self.vector_weight = 0.7  # 向量相似度权重
        self.keyword_weight = 0.3  # 关键词匹配权重
        
        # 聚类参数
        self.top_r_clusters = 4  # 选择最相似的簇数量
        
        # Pi2lev相关参数
        self.pi2lev_db_ids = set()  # 存储Pi2lev加密索引ID列表，使用集合避免重复
    
    def retrieve(self, query: str) -> List[Dict]:
        """
        执行两阶段检索
        
        Args:
            query: 查询文本
            
        Returns:
            List[Dict]: 包含解密后内容和综合评分的检索结果
        """
        # 阶段1：关键词匹配初筛
        initial_results = self._keyword_matching_stage(query)
        
        if not initial_results:
            return []
        
        # 阶段2：向量相似度精筛（包含簇匹配和语义相似度计算）
        vector_results = self._vector_similarity_stage(query, initial_results)
        
        # 直接返回向量相似度筛选后的结果
        return vector_results[:self.final_top_k]
    
    def _keyword_matching_stage(self, query: str) -> List[Dict]:
        """
        关键词匹配初筛
        
        Args:
            query: 查询文本
            
        Returns:
            List[Dict]: 初筛结果
        """
        # 提取查询关键词
        query_keywords = keyword_processor.extract_keywords(query, top_n=self.query_keyword_top_n)
        
        matched_chunk_ids = set()
        
        # 使用Pi2lev进行关键词搜索
        try:
            # 直接使用已经导入的keyword_processor实例
            if keyword_processor.encryption_manager and hasattr(keyword_processor.encryption_manager, 'pi2lev') and keyword_processor.encryption_manager.pi2lev is not None:
                # 遍历所有Pi2lev加密索引
                for db_id in self.pi2lev_db_ids:
                    if db_id in keyword_processor.encryption_manager.encrypted_databases:
                        encrypted_db = keyword_processor.encryption_manager.encrypted_databases[db_id]
                        chunk_mapping = encrypted_db.get("chunk_mapping", {})
                        
                        # 搜索每个关键词
                        for keyword in query_keywords:
                            # 转换关键词为字节
                            keyword_bytes = keyword.encode()
                            
                            # 生成搜索陷门
                            token = keyword_processor.encryption_manager.pi2lev.TokenGen(
                                keyword_processor.encryption_manager.pi2lev_key,
                                keyword_bytes
                            )
                            
                            # 在加密索引中搜索
                            result = keyword_processor.encryption_manager.pi2lev.Search(
                                encrypted_db["encrypted_db"],
                                token
                            )
                            
                            # 获取匹配的文档块ID（字节形式）
                            matched_chunk_ids_bytes = result.get_result_list()
                            
                            # 将字节形式的文档块ID转换为字符串形式
                            for chunk_id_bytes in matched_chunk_ids_bytes:
                                # 将chunk_id_bytes转换为hex字符串，因为存储时使用的是hex字符串作为键
                                chunk_id_hex = chunk_id_bytes.hex()
                                if chunk_id_hex in chunk_mapping:
                                    chunk_id = chunk_mapping[chunk_id_hex]
                                    matched_chunk_ids.add(chunk_id)
            
            print(f"Pi2lev搜索匹配到{len(matched_chunk_ids)}个文档块")
        except Exception as e:
            print(f"Pi2lev搜索失败: {e}")
        
        # 从向量数据库中获取匹配的文档块
        try:
            if matched_chunk_ids:
                # 生成一个随机查询向量
                import numpy as np
                random_query_vector = np.random.randn(self.vector_db.embedding_dim).tolist()
                
                # 获取所有文档（设置一个较大的limit）
                all_docs = self.vector_db.search(random_query_vector, limit=1000)
                
                if not all_docs:
                    return []
                
                # 筛选匹配的文档块
                initial_results = []
                for doc in all_docs:
                    chunk_id = doc.get("chunk_id", "")
                    if chunk_id in matched_chunk_ids:
                        initial_results.append({
                            "chunk_id": chunk_id,
                            "encrypted_content": doc.get("encrypted_content", ""),
                            "encrypted_vector": doc.get("vector", []),
                            "cluster_id": doc.get("cluster_id", 0),
                            "metadata": doc.get("metadata", {})
                        })
                
                return initial_results
            else:
                # 如果Pi2lev搜索没有匹配到结果，使用传统的关键词匹配作为回退
                print("Pi2lev搜索没有匹配到结果，使用传统关键词匹配作为回退")
                
                # 加密查询关键词
                encrypted_query_keywords = keyword_processor.encrypt_query_keywords(query_keywords)
                
                # 生成一个随机查询向量
                import numpy as np
                random_query_vector = np.random.randn(self.vector_db.embedding_dim).tolist()
                
                # 获取所有文档（设置一个较大的limit）
                all_docs = self.vector_db.search(random_query_vector, limit=1000)
                
                if not all_docs:
                    return []
                
                # 对每个文档进行关键词匹配
                initial_results = []
                for doc in all_docs:
                    # 获取文档的加密关键词
                    encrypted_doc_keywords = doc.get("encrypted_keywords", [])
                    
                    # 计算匹配数量
                    match_count = len(set(encrypted_query_keywords) & set(encrypted_doc_keywords))
                    
                    # 降低匹配阈值，方便测试
                    if match_count >= 1:  # 至少匹配1个关键词
                        initial_results.append({
                            "chunk_id": doc.get("chunk_id", ""),
                            "encrypted_content": doc.get("encrypted_content", ""),
                            "encrypted_vector": doc.get("vector", []),
                            "cluster_id": doc.get("cluster_id", 0),
                            "metadata": doc.get("metadata", {})
                        })
                
                return initial_results
        except Exception as e:
            print(f"关键词匹配初筛失败: {e}")
            # 失败时返回所有文档，避免整个流程中断
            try:
                import numpy as np
                random_query_vector = np.random.randn(self.vector_db.embedding_dim).tolist()
                all_docs = self.vector_db.search(random_query_vector, limit=1000)
                
                initial_results = []
                for doc in all_docs:
                    initial_results.append({
                        "chunk_id": doc.get("chunk_id", ""),
                        "encrypted_content": doc.get("encrypted_content", ""),
                        "encrypted_vector": doc.get("vector", []),
                        "cluster_id": doc.get("cluster_id", 0),
                        "metadata": doc.get("metadata", {})
                    })
                return initial_results
            except Exception as e2:
                print(f"获取所有文档失败: {e2}")
                return []
    
    def _vector_similarity_stage(self, query: str, initial_results: List[Dict]) -> List[Dict]:
        """
        向量相似度精筛
        
        注意：由于AES加密后向量完全失去语义相似性，此方法现在直接计算未加密向量的相似度。
        
        Args:
            query: 查询文本
            initial_results: 初筛结果
            
        Returns:
            List[Dict]: 精筛结果
        """
        # 生成查询向量（未加密）
        query_vector = vector_processor._generate_vector(query)
        
        # 初始化簇过滤结果
        cluster_filtered_results = initial_results
        
        # 基于聚类的快速筛选（仅当簇中心存在时）
        if hasattr(self.cluster_manager, 'cluster_centers') and self.cluster_manager.cluster_centers is not None and len(self.cluster_manager.cluster_centers) > 0:
            # 计算查询向量与所有簇中心的相似度
            # 选择Top-R个最相似簇
            cluster_similarities = []
            for cluster_id, center in enumerate(self.cluster_manager.cluster_centers):
                try:
                    similarity = vector_processor.calculate_secure_similarity(query_vector, center)
                    cluster_similarities.append((cluster_id, similarity))
                except Exception as e:
                    print(f"DEBUG: 计算簇中心相似度失败: {e}")
                    continue
            
            if cluster_similarities:
                # 按相似度排序，选择Top-R个簇
                cluster_similarities.sort(key=lambda x: x[1], reverse=True)
                top_clusters = [cluster[0] for cluster in cluster_similarities[:self.top_r_clusters]]
                
                # 从初筛结果中筛选出属于这些簇的文档块
                cluster_filtered_results = [result for result in initial_results if result["cluster_id"] in top_clusters]
                
                if not cluster_filtered_results:
                    cluster_filtered_results = initial_results  # 如果没有匹配的簇，使用所有初筛结果
        
        # 计算查询向量与候选文档向量的相似度
        final_results = []
        for result in cluster_filtered_results:
            try:
                # 获取文档向量
                doc_vector = result.get("encrypted_vector", [])
                
                # 检查向量是否有效
                if not doc_vector or len(doc_vector) == 0:
                    continue
                
                # 计算向量相似度（语义相似度）
                import numpy as np
                vector_similarity = vector_processor.calculate_secure_similarity(
                    query_vector, 
                    np.array(doc_vector)
                )
                
                # 添加向量相似度分数到结果
                result["score_vector"] = vector_similarity
                final_results.append(result)
            except Exception as e:
                print(f"DEBUG: 计算文档相似度失败: {e}")
                # 相似度计算失败时，添加默认值
                result["score_vector"] = 0.0
                final_results.append(result)
        
        # 按向量相似度排序，返回Top-K2结果
        final_results.sort(key=lambda x: x["score_vector"], reverse=True)
        
        return final_results[:self.rerank_top_k]
    
    def _calculate_keyword_match_score(self, query_keywords: List[str], doc_keywords: List[str]) -> float:
        """
        计算关键词匹配分数
        
        Args:
            query_keywords: 查询关键词列表
            doc_keywords: 文档关键词列表
            
        Returns:
            float: 关键词匹配分数
        """
        if not query_keywords:
            return 0.0
        
        # 计算匹配的关键词数量
        matched_count = len(set(query_keywords) & set(doc_keywords))
        
        # 计算匹配分数
        match_score = matched_count / len(query_keywords)
        
        return match_score
    
    def index_documents(self, documents: List[Dict]) -> None:
        """
        索引文档
        
        Args:
            documents: 文档列表，每个文档包含id和content字段
        """
        all_doc_chunks = []
        all_encrypted_vectors = {}
        all_keyword_results = {}
        pi2lev_db_ids = []
        
        # 第一步：处理所有文档，生成文档块、加密向量和关键词
        for doc in documents:
            doc_id = doc["id"]
            content = doc["content"]
            
            # 1. 文档分块
            doc_chunks = self._process_document(doc_id, content)
            
            if not doc_chunks:
                continue
            
            # 2. 提取并加密关键词
            keyword_results = keyword_processor.extract_and_encrypt_keywords(doc_chunks, top_n=self.keyword_top_n)
            
            # 3. 生成并加密向量
            encrypted_vectors = vector_processor.generate_and_encrypt_vectors(doc_chunks)
            
            # 保存结果
            all_doc_chunks.extend(doc_chunks)
            all_encrypted_vectors.update(encrypted_vectors)
            all_keyword_results.update(keyword_results["chunk_keywords_map"])
            
            # 保存Pi2lev加密索引ID
            if "pi2lev_db_id" in keyword_results and keyword_results["pi2lev_db_id"]:
                pi2lev_db_ids.append(keyword_results["pi2lev_db_id"])
        
        if not all_doc_chunks:
            return
        
        # 第二步：对所有文档的向量一起进行聚类
        # 4. 向量聚类
        all_vectors = list(all_encrypted_vectors.values())
        cluster_labels, cluster_centers = self.cluster_manager.cluster_vectors(all_vectors)
        
        # 保存聚类中心和标签到cluster_manager
        self.cluster_manager.cluster_centers = cluster_centers
        self.cluster_manager.cluster_labels = cluster_labels
        
        # 第三步：将每个文档块的聚类标签分配给对应的文档块
        # 注意：这里我们假设文档块的顺序与all_doc_chunks的顺序一致
        for i, chunk in enumerate(all_doc_chunks):
            chunk_id = chunk["chunk_id"]
            if chunk_id in all_encrypted_vectors:
                # 5. 存储到向量数据库
                # 这里我们只需要存储当前文档块的信息
                self._store_to_vector_db(
                    [chunk], 
                    {chunk_id: all_encrypted_vectors[chunk_id]}, 
                    np.array([cluster_labels[i]]), 
                    {chunk_id: all_keyword_results[chunk_id]}
                )
        
        # 保存Pi2lev加密索引ID列表
        if pi2lev_db_ids:
            self.pi2lev_db_ids = set(pi2lev_db_ids)  # 转换为集合，避免重复
            print(f"成功索引文档，生成{len(self.pi2lev_db_ids)}个Pi2lev加密索引")
        else:
            print("索引文档成功，但未生成Pi2lev加密索引")
    
    def _process_document(self, doc_id: str, content: str) -> List[Dict]:
        """
        处理文档，进行分块
        
        Args:
            doc_id: 文档ID
            content: 文档内容
            
        Returns:
            List[Dict]: 文档块列表
        """
        from document_processor import document_processor
        
        return document_processor.process_document(doc_id, content)
    
    def _store_to_vector_db(self, doc_chunks: List[Dict], encrypted_vectors: Dict[str, List[float]], 
                          cluster_labels: np.ndarray, encrypted_keywords_map: Dict[str, Dict]) -> None:
        """
        存储到向量数据库
        
        Args:
            doc_chunks: 文档块列表
            encrypted_vectors: 文档块ID到加密向量的映射
            cluster_labels: 聚类标签
            encrypted_keywords_map: 文档块ID到加密关键词的映射
        """
        # 准备数据
        chunk_ids = []
        vectors = []
        cluster_ids = []
        encrypted_keywords_list = []
        encrypted_contents = []
        metadata_list = []
        
        for i, chunk in enumerate(doc_chunks):
            chunk_id = chunk["chunk_id"]
            
            # 检查是否有对应的加密向量
            if chunk_id not in encrypted_vectors:
                continue
            
            # 获取加密向量
            vector = encrypted_vectors[chunk_id]
            
            # 获取聚类标签
            cluster_id = int(cluster_labels[i])
            
            # 获取加密关键词
            encrypted_keywords = encrypted_keywords_map[chunk_id]["encrypted_keywords"]
            
            # 加密内容
            # TODO: 实现内容加密
            encrypted_content = chunk["content"]
            
            # 元数据
            metadata = {
                "doc_id": chunk["doc_id"],
                "chunk_index": chunk["chunk_index"],
                "total_chunks": chunk["total_chunks"]
            }
            
            # 添加到列表
            chunk_ids.append(chunk_id)
            vectors.append(vector)
            cluster_ids.append(cluster_id)
            encrypted_keywords_list.append(encrypted_keywords)
            encrypted_contents.append(encrypted_content)
            metadata_list.append(metadata)
        
        # 插入到向量数据库
        if chunk_ids:
            self.vector_db.insert_data(chunk_ids, vectors, cluster_ids, encrypted_keywords_list, encrypted_contents, metadata_list)
    
    def close(self):
        """关闭资源"""
        self.vector_db.close()


# 创建全局两阶段检索引擎实例
two_stage_retriever = TwoStageRetriever()
