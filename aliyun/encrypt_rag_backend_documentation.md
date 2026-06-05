# 加密检索系统后端详细技术文档

## 一、项目概述

本项目是一个**安全的加密检索系统（Encrypted RAG System）**，实现了在数据加密状态下进行高效语义检索的功能。系统采用多层加密架构，结合同态加密、AES加密、属性基加密等多种加密技术，确保在保护数据隐私的同时提供高质量的检索服务。

### 1.1 核心特性

- **多层加密架构**：结合同态加密、AES-GCM、属性基加密（ABE）等多种加密技术
- **层次聚类检索**：使用树状层次聚类结构实现高效的近似最近邻搜索
- **客户端重排序**：在客户端使用Cross-Encoder模型对检索结果进行精排
- **支持大规模数据**：通过向量聚类和批处理支持大规模语料库检索
- **多种检索模式**：支持语义检索、关键词检索和混合检索

### 1.2 技术栈

- **加密技术**：AES-GCM、同态加密（CKKS）、属性基加密
- **聚类算法**：K-Means、层次聚类
- **向量模型**：Sentence-Transformers（BGE-M3等）
- **重排序模型**：Cross-Encoder（ms-marco-MiniLM-L-6-v2等）
- **深度学习框架**：PyTorch、TenSEAL（同态加密库）

---

## 二、系统架构

### 2.1 整体架构图

```
┌─────────────────────────────────────────────────────────────┐
│                        客户端层                              │
├─────────────────────────────────────────────────────────────┤
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────┐   │
│  │ 查询向量生成 │  │ 结果解密    │  │ 重排序（Rerank） │   │
│  └─────────────┘  └─────────────┘  └─────────────────┘   │
└────────────────────────┬──────────────────────────────────┘
                         │ 加密查询向量
                         ▼
┌─────────────────────────────────────────────────────────────┐
│                        服务端层                              │
├─────────────────────────────────────────────────────────────┤
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────┐   │
│  │ 同态加密中心 │  │ 层次聚类树  │  │ 密文相似度计算  │   │
│  └─────────────┘  └─────────────┘  └─────────────────┘   │
│                                                             │
│  ┌─────────────────────────────────────────────────────┐   │
│  │              AES加密的文档向量和内容                   │   │
│  └─────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

### 2.2 数据流

1. **文档处理流程**：
   - 文档 → 分块 → 向量化 → 聚类 → 加密存储

2. **查询检索流程**：
   - 查询文本 → 向量化 → 同态加密 → 服务端检索 → 粗筛结果
   - → 客户端解密 → 重排序 → 返回Top-K结果

---

## 三、核心模块详解

### 3.1 加密模块（encryption.py）

**文件路径**：`/root/aliyun/ailiyun/encrypt_rag/encryption.py`

**核心类**：`AESEncryptionManager`

#### 3.1.1 功能概述

该模块实现了AES-GCM加密管理器，负责文档向量和文本内容的加密解密工作。

#### 3.1.2 关键方法

| 方法名 | 功能描述 | 输入参数 | 返回值 |
|--------|----------|----------|--------|
| `encrypt_vector()` | 加密单个向量 | `vector: np.ndarray` | `Tuple[bytes, bytes]`（密文, tag） |
| `decrypt_vector()` | 解密单个向量 | `ciphertext, tag` | `np.ndarray` |
| `encrypt_vectors()` | 批量加密向量 | `vectors: List[np.ndarray]` | `List[Tuple[bytes, bytes]]` |
| `encrypt_contents()` | 加密文本内容 | `contents: List[str]`, `access_policy` | `List[str]`（加密后的内容ID） |
| `decrypt_contents()` | 解密文本内容 | `encrypted_contents: List[str]` | `List[str]` |
| `search_encrypted_contents()` | 在加密文本中搜索关键词 | `encrypted_content_id`, `keywords` | `str` |

#### 3.1.3 加密流程

```python
# 1. 密钥派生（使用PBKDF2）
key = PBKDF2HMAC(password, salt, iterations=100000)

# 2. AES-GCM加密
ciphertext = AESGCM(key).encrypt(nonce, plaintext, None)

# 3. 认证标签分离
# AES-GCM输出格式：ciphertext + tag（16字节）
tag = ciphertext[-16:]
actual_ciphertext = nonce + ciphertext[:-16]
```

#### 3.1.4 属性基加密集成

模块集成了`AttributeBasedEncryptionManager`，支持：
- 基于属性的访问控制
- 细粒度的文档权限管理
- 支持复杂的访问策略（如"部门=IT AND 职位>=3"）

#### 3.1.5 Pi2Lev可搜索加密

尝试集成SSEPy库实现可搜索加密（Searchable Symmetric Encryption），但由于环境限制使用模拟实现。

---

### 3.2 同态加密模块（he_manager.py）

**文件路径**：`/root/aliyun/ailiyun/encrypt_rag/he_manager.py`

**核心类**：`HEEncryptionManager`

#### 3.2.1 功能概述

使用TenSEAL库实现CKKS（同态加密）方案，支持在加密数据上进行数学运算，无需解密即可计算相似度。

#### 3.2.2 CKKS方案原理

CKKS（Cheon-Kim-Kim-Song）是一种支持近似算术运算的同态加密方案，特别适合机器学习应用：

1. **编码**：将实数向量编码为多项式
2. **加密**：使用公钥加密多项式
3. **运算**：在密文上执行加法、乘法等运算
4. **解密**：使用私钥解密得到近似结果

#### 3.2.3 关键方法

| 方法名 | 功能描述 |
|--------|----------|
| `encrypt_vector()` | 加密向量（自动L2归一化，将余弦相似度转为内积） |
| `decrypt_vector()` | 解密向量 |
| `get_public_context()` | 提取仅含公钥的上下文，发给服务端 |
| `compute_encrypted_dot_product()` | 计算两个加密向量的内积 |
| `decrypt_score()` | 解密相似度分数 |
| `encrypt_vectors_batch()` | 批量加密向量（支持并行） |
| `compute_dot_products_batch()` | 批量计算内积（多线程并行） |

#### 3.2.4 L2归一化技巧

```python
def _normalize(self, vector):
    """L2归一化，将余弦相似度转换为内积"""
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 0 else vector

# 对于归一化向量：cosine_similarity(a, b) = dot(a, b)
```

#### 3.2.5 性能优化

- **批量处理**：减少序列化/反序列化开销
- **多线程并行**：使用ThreadPoolExecutor并行计算多个内积
- **批处理优化**（`compute_dot_products_batch_fast`）：减少线程切换开销

---

### 3.3 层次聚类模块（hierarchical_cluster.py）

**文件路径**：`/root/aliyun/ailiyun/encrypt_rag/hierarchical_cluster.py`

**核心类**：`HierarchicalClusterTree`、`TreeNode`

#### 3.3.1 功能概述

实现树状层次聚类结构，支持大规模向量数据的高效索引和检索。

#### 3.3.2 树结构设计

```
                    [Root]
                   /  |  \
              [C1] [C2] [C3]  ← 第一层聚类
              / \   / \   / \
           [...] [...] [...] [...]  ← 第二层聚类
            .   .   .   .   .   .
           / \ / \ / \ / \ / \ / \
        [L1][L2]...[L5][L6]...[Ln]  ← 叶子节点（实际数据）
```

#### 3.3.3 TreeNode类

```python
class TreeNode:
    node_id: str        # 节点唯一标识
    level: int         # 节点层级（0为根）
    cluster_id: int    # 簇ID
    parent_id: str     # 父节点ID
    children_ids: List[str]  # 子节点列表
    vectors: np.ndarray       # 叶子节点存储的向量
    metadata: List[Dict]      # 向量对应的元数据
    center_vector: np.ndarray # 聚类中心向量
    is_leaf: bool            # 是否为叶子节点
```

#### 3.3.4 聚类构建算法

```python
def _build_node_recursive(self, node_id, vectors, metadata, level):
    # 递归终止条件
    if level >= self.tree_depth or len(vectors) <= self.max_cluster_size:
        self._create_leaf_node(node_id, vectors, metadata)
        return
    
    # K-Means聚类
    n_clusters = min(self.branching_factor, len(vectors))
    kmeans = KMeans(n_clusters=n_clusters, **self.kmeans_config)
    labels = kmeans.fit_predict(vectors)
    
    # 递归构建子节点
    for cluster_idx in range(n_clusters):
        cluster_vectors = vectors[labels == cluster_idx]
        self._build_node_recursive(child_node_id, cluster_vectors, ...)
```

#### 3.3.5 树搜索算法

```python
def _search_node_recursive(self, node_id, query_vector, top_k):
    node = self.nodes[node_id]
    
    if node.is_leaf:
        # 返回叶子节点数据
        return [{"node_id": node_id, "vectors": node.vectors, ...}]
    
    # 计算与所有子节点的相似度
    child_similarities = []
    for child_id in node.children_ids:
        similarity = cosine_similarity(query_vector, 
                                       self.nodes[child_id].center_vector)
        child_similarities.append((child_id, similarity))
    
    # 选择Top-K子节点
    top_children = sorted(child_similarities, key=lambda x: x[1], 
                         reverse=True)[:top_k]
    
    # 递归搜索
    results = []
    for child_id, _ in top_children:
        results.extend(self._search_node_recursive(child_id, query_vector, top_k))
    return results
```

#### 3.3.6 弱加密支持

可选启用弱加密保护聚类中心点：
- 根据层级调整加密强度（高层节点使用较弱加密）
- 支持自定义加密强度参数

---

### 3.4 向量聚类管理器（vector_cluster.py）

**文件路径**：`/root/aliyun/ailiyun/encrypt_rag/vector_cluster.py`

**核心类**：`VectorClusterManager`

#### 3.4.1 功能概述

封装层次聚类功能，提供高层API进行向量聚类和索引构建。

#### 3.4.2 核心方法

| 方法名 | 功能描述 |
|--------|----------|
| `cluster_vectors()` | 对向量进行层次聚类 |
| `build_index()` | 构建索引，关联聚类结果与文档信息 |
| `search_similar_clusters()` | 搜索相似簇 |
| `validate_clustering()` | 验证聚类有效性 |
| `save_cluster_result()` | 保存聚类结果到文件 |
| `load_cluster_result()` | 从文件加载聚类结果 |
| `add_incremental_data()` | 增量添加新数据 |

#### 3.4.3 索引构建

```python
def build_index(self, encrypted_content_ids, text_info_list):
    """构建索引，关联向量与文档"""
    self.index_data = []
    for i in range(len(self.encrypted_dense_vectors)):
        index_entry = {
            "cluster_id": int(self.cluster_labels[i]),      # 所属簇ID
            "encrypted_content_id": encrypted_content_ids[i], # 文档ID
            "text_info": text_info_list[i],                 # 文档信息
            "vector_index": i                               # 向量索引
        }
        self.index_data.append(index_entry)
    return self.index_data
```

#### 3.4.4 自动参数检测

```python
def _auto_detect_parameters(self, vectors):
    """根据数据规模自动调整聚类参数"""
    n_samples = len(vectors)
    if n_samples < 100:
        self.max_cluster_size = 20
        self.tree_depth = 3
        self.branching_factor = 3
    elif n_samples < 500:
        self.max_cluster_size = 50
        self.tree_depth = 4
        self.branching_factor = 4
    # ... 更多规模配置
```

---

### 3.5 安全检索器（secure_retriever.py）

**文件路径**：`/root/aliyun/ailiyun/encrypt_rag/secure_retriever.py`

**核心类**：`EnhancedSecureRetriever`

#### 3.5.1 功能概述

实现两阶段检索架构：
1. **服务端粗筛**：基于同态加密中心点的密文检索
2. **客户端精筛**：解密和重排序

#### 3.5.2 检索流程

```python
def retrieve(self, query_text, query_vector, top_k=10, top_k_coarse=20):
    # 第一阶段：粗筛
    top_clusters = self.coarse_search_tree(query_vector, top_k=top_k_coarse)
    
    # 准备加密聚类块
    encrypted_clusters = []
    for cluster_id, similarity in top_clusters:
        cluster_data = self._get_cluster_data(cluster_id)
        cluster_data["score"] = similarity
        encrypted_clusters.append(cluster_data)
    
    # 第二阶段：客户端重排序
    results = self.client_side_rerank(encrypted_clusters, query_text, top_k)
    
    return results
```

#### 3.5.3 同态加密粗筛

支持多种模式：

1. **标准模式**：批量并行HE计算
2. **级联模式**：二级检索，先选超级簇再选原簇
3. **层次化模式**：利用树结构剪枝，O(log N)复杂度

```python
def _coarse_search_he(self, encrypted_query_bytes, top_k):
    """标准HE粗筛 - 批量并行"""
    server_context = ts.context_from(self.public_context_bytes)
    server_qvec = ts.ckks_vector_from(server_context, encrypted_query_bytes)
    
    # 批量处理减少开销
    BATCH_SIZE = 16
    for i in range(0, n_centroids, BATCH_SIZE):
        batch_centers = self.encrypted_centroids[i:i+BATCH_SIZE]
        for enc_center in batch_centers:
            server_center = ts.ckks_vector_from(server_context, enc_center)
            enc_score = server_center.dot(server_qvec)
            encrypted_scores.append(enc_score.serialize())
    
    # 批量解密
    decrypted_scores = [self._decrypt_score(enc) for enc in encrypted_scores]
    return top_k results
```

#### 3.5.4 缓存机制

```python
class EnhancedSecureRetriever:
    def __init__(self, cache_size=1000, ...):
        self.cache_size = cache_size
        self.query_cache = {}  # 查询结果缓存
    
    def retrieve(self, query_text, query_vector, ...):
        cache_key = self._generate_cache_key(query_text, top_k)
        
        # 检查缓存
        if cache_key in self.query_cache:
            return self.query_cache[cache_key]
        
        # ... 检索逻辑 ...
        
        # 更新缓存
        if len(self.query_cache) >= self.cache_size:
            del self.query_cache[oldest_key]
        self.query_cache[cache_key] = results
```

#### 3.5.5 性能指标追踪

```python
@dataclass
class RetrievalMetrics:
    coarse_search_time: float   # 粗筛时间
    client_rerank_time: float  # 客户端重排序时间
    total_time: float          # 总时间
    num_clusters_retrieved: int # 检索到的簇数
    num_chunks_reranked: int   # 重排序的块数
    cache_hits: int            # 缓存命中数
    cache_misses: int          # 缓存未命中数
```

---

### 3.6 客户端重排序器（client_reranker.py）

**文件路径**：`/root/aliyun/ailiyun/encrypt_rag/client_reranker.py`

**核心类**：`ClientSideReranker`

#### 3.6.1 功能概述

在客户端执行数据解密和结果重排序，确保敏感数据不在服务端暴露。

#### 3.6.2 核心流程

```python
def decrypt_and_rerank(self, encrypted_clusters, query, top_k):
    # 1. 检查缓存
    cache_key = self._generate_cache_key(encrypted_clusters, query)
    if cache_key in self.query_cache:
        return self.query_cache[cache_key]
    
    # 2. 解密聚类块
    decrypted_clusters = self._decrypt_clusters(encrypted_clusters)
    
    # 3. 重排序
    reranked_results = self._rerank_results(decrypted_clusters, query)
    
    # 4. 截取Top-K
    reranked_results = reranked_results[:top_k]
    
    # 5. 更新缓存
    self._update_cache(cache_key, reranked_results)
    
    return reranked_results
```

#### 3.6.3 支持的重排序模型

1. **英文重排序模型**（默认）：`cross-encoder/ms-marco-MiniLM-L-6-v2`
2. **通义重排序模型**：`qwen3-rerank`（需API Key）
3. **自定义模型**：用户指定的Cross-Encoder模型路径

#### 3.6.4 混合检索支持

```python
def _enhance_with_keywords(self, results, query):
    """使用关键词匹配增强语义检索结果"""
    query_keywords = self.keyword_matcher.extract_keywords(query)
    
    for result in results:
        content = result.get("content", "")
        keyword_matches = self.keyword_matcher.match_keywords(
            content, query_keywords
        )
        keyword_score = sum(m["score"] for m in keyword_matches) / len(keyword_matches)
        
        # 融合分数
        final_score = (0.7 * result["relevance_score"] + 
                       0.3 * keyword_score)
        result["final_score"] = final_score
    
    return sorted(results, key=lambda x: x["final_score"], reverse=True)
```

#### 3.6.5 用户历史记录

```python
def record_user_selection(self, query, selected_results, feedback_score=None):
    """记录用户选择，用于后续模型优化"""
    record = {
        "timestamp": datetime.now().isoformat(),
        "query": query,
        "selected_results": selected_results,
        "feedback_score": feedback_score
    }
    self.user_history.append(record)
    self._save_history()
```

---

### 3.7 密钥管理模块（key_manager.py）

**文件路径**：`/root/aliyun/ailiyun/encrypt_rag/key_manager.py`

**核心类**：`KeyManager`

#### 3.7.1 功能概述

提供安全的密钥存储、检索、轮换和导出功能。

#### 3.7.2 密钥管理功能

| 方法名 | 功能描述 |
|--------|----------|
| `add_key()` | 添加或更新密钥 |
| `get_key()` | 获取密钥（优先环境变量） |
| `generate_key()` | 生成强随机密钥 |
| `remove_key()` | 删除密钥 |
| `rotate_key()` | 轮换密钥 |
| `export_keys()` | 导出密钥（可选加密） |
| `import_keys()` | 导入密钥 |
| `validate_key()` | 验证密钥有效性 |

#### 3.7.3 密钥派生

```python
def _create_fernet_from_default_key(self):
    """从默认密钥派生Fernet密钥"""
    default_key = self.get_key("default")
    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=b'fixed_salt_for_key_export',
        iterations=100000
    )
    key = base64.urlsafe_b64encode(kdf.derive(default_key.encode()))
    return Fernet(key)
```

---

### 3.8 属性基加密模块（attribute_based_encryption.py）

**文件路径**：`/root/aliyun/ailiyun/encrypt_rag/attribute_based_encryption.py`

**核心类**：`AttributeBasedEncryptionManager`

#### 3.8.1 功能概述

实现基于属性的加密（ABE），支持细粒度的访问控制。

#### 3.8.2 访问策略示例

```
# 示例策略
"department == 'IT' AND clearance >= 3"
"(role == 'admin' OR role == 'manager') AND project == 'Alpha'"
```

#### 3.8.3 核心方法

| 方法名 | 功能描述 |
|--------|----------|
| `setup()` | 初始化ABE系统，生成公钥和主密钥 |
| `keygen()` | 为用户属性集合生成密钥 |
| `encrypt()` | 基于访问策略加密数据 |
| `decrypt()` | 验证属性并解密数据 |

---

### 3.9 集成测试模块（integration_tests.py）

**文件路径**：`/root/aliyun/ailiyun/encrypt_rag/integration_tests.py`

**核心类**：`IntegrationTests`、`NQDataLoader`

#### 3.9.1 测试覆盖范围

1. **端到端测试**
   - 文档处理和分块
   - 向量生成和加密
   - 层次聚类树构建
   - 完整检索流程
   - 关键词提取和匹配
   - 缓存机制

2. **安全性测试**
   - AES加密强度
   - 加密数据不可读性
   - 解密正确性
   - 密钥管理安全性

3. **性能测试**
   - 不同规模下的性能
   - 缓存性能
   - 异步处理性能

4. **准确性测试**
   - NQ数据集检索准确性
   - 客户端重排序效果
   - 关键词匹配准确性
   - 混合检索准确性

#### 3.9.2 NQ数据集加载器

```python
class NQDataLoader:
    def load_all(self, sample_size=None):
        # 加载查询
        self.queries = self.load_json(queries_json)[:sample_size]
        
        # 加载语料库
        corpus_data = self.load_json(corpus_json)[:sample_size]
        self.corpus = {doc['_id']: doc for doc in corpus_data}
        
        # 加载相关性标注
        self.qrels = self.load_qrels(qrels_file)
        
        # 确保相关文档在语料中
        self._prioritize_relevant_docs()
```

---

## 四、检索评估指标

### 4.1 评估指标定义

| 指标 | 计算公式 | 说明 |
|------|----------|------|
| **Recall@K** | `|Relevant ∩ Retrieved| / |Relevant|` | 召回率，衡量检索到相关文档的比例 |
| **Precision@K** | `|Relevant ∩ Retrieved| / |Retrieved|` | 精确率，衡量检索结果的相关性 |
| **F1 Score** | `2 × Precision × Recall / (Precision + Recall)` | 精确率和召回率的调和平均 |
| **NDCG@K** | `DCG / IDCG` | 归一化折损累积增益，考虑位置因素 |
| **MAP** | `Σ AP(q) / |Q|` | 平均精确率，对所有查询的平均 |

### 4.2 NDCG计算

```python
def calculate_ndcg(relevant_docs, retrieved_docs, k=50):
    # DCG (Discounted Cumulative Gain)
    dcg = 0.0
    for i, doc_id in enumerate(retrieved_docs[:k]):
        if doc_id in relevant_docs:
            dcg += 1.0 / math.log2(i + 2)
    
    # IDCG (Ideal DCG)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant_docs), k)))
    
    # NDCG
    return dcg / idcg if idcg > 0 else 0.0
```

---

## 五、配置文件说明

### 5.1 config.py 关键配置

```python
# 向量维度配置
EMBEDDING_DIM = 1024  # BGE-M3模型输出维度

# 聚类配置
MAX_CLUSTER_SIZE = 5000
TREE_DEPTH = 4
BRANCHING_FACTOR = 5

# 检索配置
TOP_K = 200
TOP_K_COARSE = 5
N_PROBE = 25  # IVF索引探测的簇数量

# 加密配置
CHUNK_SIZE = 512  # 文档分块大小
```

---

## 六、安全性分析

### 6.1 多层加密架构

```
┌────────────────────────────────────────────────────────┐
│  Layer 1: 同态加密（聚类中心点）                         │
│  - 服务端可进行密文相似度计算                            │
│  - 无法获取原始向量内容                                  │
├────────────────────────────────────────────────────────┤
│  Layer 2: AES-GCM（文档向量和内容）                      │
│  - 提供认证加密，防止篡改                                │
│  - 需要密钥才能解密                                      │
├────────────────────────────────────────────────────────┤
│  Layer 3: 属性基加密（敏感文档）                         │
│  - 基于属性的访问控制                                    │
│  - 支持复杂的访问策略                                    │
└────────────────────────────────────────────────────────┘
```

### 6.2 密钥分离原则

- **服务端**：仅持有同态加密公钥和AES加密后的数据
- **客户端**：持有所有私钥，负责解密和重排序
- **属性密钥**：根据用户属性独立生成

### 6.3 潜在风险与缓解措施

| 风险 | 缓解措施 |
|------|----------|
| 聚类中心点信息泄露 | 可选弱加密保护 |
| 关键词搜索隐私 | 使用可搜索加密（SSE） |
| 查询模式泄露 | 查询向量同态加密 |
| 缓存攻击 | 服务端不缓存查询结果 |

---

## 七、性能优化策略

### 7.1 向量处理优化

1. **批处理**：减少API调用和序列化开销
2. **缓存**：缓存频繁访问的向量和查询结果
3. **GPU加速**：使用GPU进行向量相似度计算

### 7.2 聚类优化

1. **层次聚类**：减少搜索空间，O(log N)复杂度
2. **参数自适应**：根据数据规模自动调整聚类参数
3. **增量更新**：支持增量添加新数据

### 7.3 同态加密优化

1. **并行计算**：多线程并行计算多个内积
2. **批处理**：减少密文打包/解包次数
3. **层次化搜索**：利用树结构剪枝

---

## 八、使用示例

### 8.1 基本检索流程

```python
from secure_retriever import EnhancedSecureRetriever
from client_reranker import ClientSideReranker
from vector_cluster import VectorClusterManager
from he_manager import HEEncryptionManager
from encryption import AESEncryptionManager

# 1. 初始化组件
he_manager = HEEncryptionManager()
aes_encryptor = AESEncryptionManager(user_key="your_key")
client_reranker = ClientSideReranker(user_key="your_key")

# 2. 构建聚类索引
cluster = VectorClusterManager(max_cluster_size=100, tree_depth=4)
cluster.cluster_vectors(document_vectors)
cluster.build_index(doc_ids, text_info_list)

# 3. 准备检索器
hierarchical_tree = {
    "tree": cluster.hierarchical_tree,
    "centroids": encrypted_centroids,
    "cluster_ids": cluster_ids
}

retriever = EnhancedSecureRetriever(
    hierarchical_cluster_tree=hierarchical_tree,
    he_manager=he_manager,
    aes_encryptor=aes_encryptor,
    client_reranker=client_reranker
)

# 4. 执行检索
results, metrics = retriever.retrieve(
    query_text="自然语言处理",
    query_vector=encrypted_query_vector,
    top_k=10,
    top_k_coarse=20
)

# 5. 获取结果
for result in results:
    print(f"文档ID: {result.chunk_id}")
    print(f"相关性分数: {result.relevance_score}")
    print(f"内容预览: {result.content[:100]}...")
```

### 8.2 批量检索

```python
queries = [
    ("自然语言处理", query_vector_1),
    ("机器学习", query_vector_2),
    ("深度学习", query_vector_3)
]

batch_results = retriever.batch_retrieve(queries, top_k=10)

for i, (results, metrics) in enumerate(batch_results):
    print(f"查询 {i+1}: {len(results)} 个结果")
```

---

## 九、扩展与定制

### 9.1 自定义重排序模型

```python
from client_reranker import ClientSideReranker

# 使用自定义Cross-Encoder模型
reranker = ClientSideReranker(
    user_key="your_key",
    custom_model_path="/path/to/your/model"
)
```

### 9.2 自定义访问策略

```python
from attribute_based_encryption import AttributeBasedEncryptionManager

abe_manager = AttributeBasedEncryptionManager()
abe_manager.setup()

# 定义访问策略
access_policy = "department == 'IT' AND (role == 'admin' OR clearance >= 3)"

# 加密文档
encrypted_doc = abe_manager.encrypt(document_content, access_policy)

# 为用户生成密钥
user_key_id = abe_manager.keygen(["department:IT", "role:admin", "clearance:5"])
```

---

## 十、部署建议

### 10.1 环境要求

- Python 3.8+
- PyTorch 1.9+
- TenSEAL 0.5+
- 16GB+ RAM（取决于语料库规模）
- CUDA支持（可选，用于GPU加速）

### 10.2 内存优化

- 使用向量分块处理大语料库
- 调整`max_cluster_size`减少内存占用
- 禁用不必要的缓存

### 10.3 安全建议

- 定期轮换加密密钥
- 使用环境变量存储敏感配置
- 限制服务端访问权限
- 启用完整的日志审计

---

## 十一、总结

本系统通过多层加密技术实现了隐私保护的向量检索功能，具有以下优势：

1. **安全性**：多层加密确保数据在服务端始终处于密文状态
2. **高效性**：层次聚类结构支持大规模语料库的低延迟检索
3. **灵活性**：支持多种重排序模型和混合检索策略
4. **可扩展性**：模块化设计便于功能扩展和定制

系统适用于对数据隐私有高要求的检索场景，如医疗记录检索、企业内部知识库等。
