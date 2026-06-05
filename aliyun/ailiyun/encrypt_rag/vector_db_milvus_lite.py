#!/usr/bin/env python3
"""
向量数据库管理器模块
使用真实Milvus数据库，不使用内存存储
"""

from pymilvus import connections, utility, FieldSchema, CollectionSchema, DataType, Collection
import numpy as np


class VectorDBManagerLite:
    """
    向量数据库管理器
    使用真实Milvus数据库，不使用内存存储
    """
    
    def __init__(self):
        """初始化向量数据库管理器"""
        # Milvus连接参数
        self.host = "localhost"
        self.port = 19530
        self.collection_name = "encrypted_rag_collection"
        self.embedding_dim = 1024  # 使用text-embedding-v4的维度
        
        # 连接到Milvus
        self.connect()
        
        # 创建集合（如果不存在）
        self.create_collection()
    
    def connect(self):
        """连接到Milvus服务器"""
        try:
            connections.connect(
                alias="default",
                host=self.host,
                port=self.port
            )
            print(f"[OK] 成功连接到Milvus服务器: {self.host}:{self.port}")
        except Exception as e:
            print(f"[ERROR] 连接Milvus服务器失败: {e}")
            raise
    
    def create_collection(self):
        """创建集合（如果不存在）"""
        # 检查集合是否存在
        if utility.has_collection(self.collection_name):
            print(f"[INFO] 集合 {self.collection_name} 已存在")
            self.collection = Collection(self.collection_name)
            return
        
        # 定义字段
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=self.embedding_dim),
            FieldSchema(name="chunk_id", dtype=DataType.VARCHAR, max_length=512),
            FieldSchema(name="cluster_id", dtype=DataType.INT64),
            FieldSchema(name="encrypted_keywords", dtype=DataType.JSON),
            FieldSchema(name="encrypted_content", dtype=DataType.VARCHAR, max_length=4096),
            FieldSchema(name="metadata", dtype=DataType.JSON)
        ]
        
        # 定义模式
        schema = CollectionSchema(
            fields=fields,
            description="加密RAG知识库集合"
        )
        
        # 创建集合
        self.collection = Collection(
            name=self.collection_name,
            schema=schema,
            using="default"
        )
        
        # 创建索引
        index_params = {
            "index_type": "IVF_FLAT",
            "params": {"nlist": 128},
            "metric_type": "L2"
        }
        self.collection.create_index(
            field_name="vector",
            index_params=index_params
        )
        
        print(f"[OK] 成功创建集合: {self.collection_name}")
    
    def insert_data(self, chunk_ids, vectors, cluster_ids, encrypted_keywords_list, encrypted_contents, metadata_list):
        """插入数据到向量数据库
        
        Args:
            chunk_ids: 文档块ID列表
            vectors: 加密后的向量列表
            cluster_ids: 聚类标签列表
            encrypted_keywords_list: 加密关键词列表
            encrypted_contents: 加密内容列表
            metadata_list: 元数据列表
        """
        # 准备数据
        # 注意：字段顺序必须与schema中定义的顺序一致
        # schema顺序: vector, chunk_id, cluster_id, encrypted_keywords, encrypted_content, metadata
        data = [
            vectors,
            chunk_ids,
            cluster_ids,
            encrypted_keywords_list,
            encrypted_contents,
            metadata_list
        ]
        
        # 插入数据
        mr = self.collection.insert(data)
        
        # 刷新集合
        self.collection.flush()
        
        print(f"[OK] 成功插入 {len(mr.primary_keys)} 条数据到集合 {self.collection_name}")
        return mr.primary_keys
    
    def get_collection_stats(self):
        """获取集合统计信息
        
        Returns:
            int: 集合中的实体数量
        """
        # 加载集合到内存
        self.collection.load()
        
        # 获取集合统计信息
        stats = self.collection.num_entities
        
        return stats
    
    def search(self, query_vector, limit=5):
        """执行相似度搜索
        
        Args:
            query_vector: 查询向量
            limit: 返回结果数量
            
        Returns:
            List[Dict]: 搜索结果
        """
        # 加载集合到内存
        self.collection.load()
        
        # 搜索参数
        search_params = {
            "index_type": "IVF_FLAT",
            "params": {"nprobe": 10},
            "metric_type": "L2"
        }
        
        # 执行搜索
        results = self.collection.search(
            data=[query_vector],
            anns_field="vector",
            param=search_params,
            limit=limit,
            output_fields=["vector", "chunk_id", "cluster_id", "encrypted_keywords", "encrypted_content", "metadata"]
        )
        
        # 格式化搜索结果
        formatted_results = []
        for result in results[0]:
            # 构建结果字典
            result_dict = {
                "chunk_id": result.entity.get("chunk_id"),
                "score": result.distance,
                "cluster_id": result.entity.get("cluster_id"),
                "encrypted_keywords": result.entity.get("encrypted_keywords"),
                "encrypted_content": result.entity.get("encrypted_content"),
                "metadata": result.entity.get("metadata")
            }
            
            # 尝试获取向量字段
            # 注意：在Milvus中，搜索结果的向量字段可能需要通过不同的方式获取
            # 首先尝试直接从entity中获取
            vector = result.entity.get("vector")
            if vector is not None:
                try:
                    # Try to convert Milvus container / numpy array to plain Python list
                    result_dict["vector"] = list(vector)
                except Exception:
                    try:
                        import numpy as _np
                        result_dict["vector"] = _np.array(vector).tolist()
                    except Exception:
                        result_dict["vector"] = []
            else:
                # 如果直接获取失败，尝试从原始数据中获取
                # 注意：这是一个尝试性的修复，实际情况可能因Milvus版本不同而有所差异
                try:
                    # 检查result对象是否有vector属性
                    if hasattr(result, 'vector'):
                        result_dict["vector"] = result.vector
                    elif hasattr(result, 'entity') and hasattr(result.entity, 'vector'):
                        result_dict["vector"] = result.entity.vector
                except Exception as e:
                    print(f"获取向量字段失败: {e}")
                    # 向量获取失败时，添加一个空向量
                    result_dict["vector"] = []
            
            formatted_results.append(result_dict)
        
        return formatted_results

    def get_all_embeddings(self, limit: int = 1000):
        """Return up to `limit` embeddings and their chunk_ids from the collection.

        Non-destructive helper for sampling seed vectors.
        """
        self.collection.load()
        try:
            results = self.collection.query(expr=None, output_fields=["vector", "chunk_id"], limit=limit)
            out = []
            for r in results:
                vec = r.get('vector')
                cid = r.get('chunk_id')
                out.append({'chunk_id': cid, 'vector': vec})
            return out
        except Exception:
            # Fallback: return empty list if query not supported
            return []

    def insert_data_return_ids(self, records: list):
        """Insert simplified records and return inserted primary keys.

        records: list of dicts with keys: 'id'(str), 'vector'(list or np.ndarray), 'metadata'(dict)
        """
        self.collection.load()
        vectors = [r['vector'] for r in records]
        chunk_ids = [r.get('id', '') for r in records]
        # placeholders for other schema fields
        cluster_ids = [0 for _ in records]
        # Provide non-None default values for JSON / VARCHAR fields to satisfy Milvus validations
        encrypted_keywords_list = [{} for _ in records]
        encrypted_contents = ['' for _ in records]
        metadata_list = [r.get('metadata', {}) for r in records]

        data = [vectors, chunk_ids, cluster_ids, encrypted_keywords_list, encrypted_contents, metadata_list]
        mr = self.collection.insert(data)
        self.collection.flush()
        try:
            # convert primary keys container to plain list
            pks = list(mr.primary_keys)
        except Exception:
            pks = []
        return {'primary_keys': pks, 'inserted_chunk_ids': chunk_ids}
    
    def close(self):
        """关闭连接"""
        connections.disconnect(alias="default")
        print("[OK] 已关闭Milvus连接")
