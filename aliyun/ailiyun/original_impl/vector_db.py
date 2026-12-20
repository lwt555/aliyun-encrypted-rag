from pymilvus import connections, utility, FieldSchema, CollectionSchema, DataType, Collection
from typing import Optional
from config import VECTOR_DB_HOST, VECTOR_DB_PORT, VECTOR_DB_NAME, VECTOR_COLLECTION_NAME, EMBEDDING_DIMENSION

class VectorDBManager:
    """向量数据库管理器，负责连接Milvus、创建集合和存储加密数据"""
    
    def __init__(self):
        """初始化向量数据库管理器"""
        self.host = VECTOR_DB_HOST
        self.port = VECTOR_DB_PORT
        self.db_name = VECTOR_DB_NAME
        self.collection_name = VECTOR_COLLECTION_NAME
        self.embedding_dim = EMBEDDING_DIMENSION
        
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
            print(f"成功连接到Milvus服务器: {self.host}:{self.port}")
        except Exception as e:
            print(f"连接Milvus服务器失败: {e}")
            raise
    
    def create_collection(self):
        """创建集合（如果不存在）"""
        # 检查集合是否存在
        if utility.has_collection(self.collection_name):
            print(f"集合 {self.collection_name} 已存在")
            self.collection = Collection(self.collection_name)
            return
        
        # 定义字段
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=self.embedding_dim),
            FieldSchema(name="content_id", dtype=DataType.VARCHAR, max_length=512),  # 使用content_id替代content
            FieldSchema(name="source", dtype=DataType.VARCHAR, max_length=256)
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
        
        print(f"成功创建集合: {self.collection_name}")

    def create_collection_with_content_pk(self, coll_name: Optional[str] = None):
        """Create a collection where `content_id` (VARCHAR) is the primary key.

        This is useful to avoid auto-generated integer primary keys and make
        mapping between Milvus results and original doc ids stable.
        """
        name = coll_name or (self.collection_name + "_by_content")
        if utility.has_collection(name):
            print(f"集合 {name} 已存在")
            self.collection = Collection(name)
            self.collection_name = name
            return

        fields = [
            FieldSchema(name="content_id", dtype=DataType.VARCHAR, is_primary=True, max_length=512),
            FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=self.embedding_dim),
            FieldSchema(name="source", dtype=DataType.VARCHAR, max_length=256)
        ]
        schema = CollectionSchema(fields=fields, description="加密RAG集合（content_id 主键）")
        self.collection = Collection(name=name, schema=schema, using="default")
        index_params = {"index_type": "IVF_FLAT", "params": {"nlist": 128}, "metric_type": "L2"}
        self.collection.create_index(field_name="vector", index_params=index_params)
        self.collection_name = name
        print(f"成功创建集合（content_id 主键）: {self.collection_name}")
    
    def insert_data(self, vectors, content_ids, sources):
        """插入加密数据到向量数据库
        
        Args:
            vectors: 加密后的向量列表
            content_ids: 加密内容ID列表
            sources: 文档源路径列表
            
        Returns:
            插入的ID列表
        """
        # 准备数据
        data = [
            vectors,
            content_ids,
            sources
        ]
        
        # 插入数据
        mr = self.collection.insert(data)
        
        # 刷新集合
        self.collection.flush()
        
        print(f"成功插入 {len(mr.primary_keys)} 条数据到集合 {self.collection_name}")
        return mr.primary_keys

    def insert_data_with_content_ids(self, vectors, content_ids, sources):
        """Insert data into a collection that uses `content_id` as primary key.

        If the current collection is not using content_id as primary key,
        this method will create a new collection named <collection>_by_content
        and switch to it.
        """
        # detect if current collection schema uses content_id as primary
        try:
            has_content_pk = False
            for f in self.collection.schema.fields:
                if f.name == 'content_id' and f.is_primary:
                    has_content_pk = True
                    break
        except Exception:
            has_content_pk = False

        if not has_content_pk:
            # create or switch to content-keyed collection
            self.create_collection_with_content_pk()

        # prepare data order matching schema: content_id, vector, source
        data = [content_ids, vectors, sources]
        mr = self.collection.insert(data)
        self.collection.flush()
        print(f"成功插入 {len(mr.primary_keys)} 条数据到集合 {self.collection_name} (content_id PK)")
        return mr.primary_keys
    
    def search(self, query_vector, limit=5):
        """执行相似度搜索
        
        Args:
            query_vector: 加密后的查询向量
            limit: 返回结果数量
            
        Returns:
            搜索结果
        """
        # 加载集合到内存
        self.collection.load()
        
        # 搜索参数
        search_params = {
            "metric_type": "L2",
            "params": {"nprobe": 10}
        }
        
        # 执行搜索
        results = self.collection.search(
            data=[query_vector],
            anns_field="vector",
            param=search_params,
            limit=limit,
            output_fields=["content_id", "source"]
        )
        
        return results
    
    def get_collection_stats(self):
        """获取集合统计信息
        
        Returns:
            集合统计信息
        """
        self.collection.load()
        return self.collection.num_entities
    
    def close(self):
        """关闭连接"""
        connections.disconnect(alias="default")
        print("已关闭Milvus连接")
