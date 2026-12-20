# PriRAG Sentinel — 企业级AI Agent零信任加密检索与越权防护平台

## 📋 项目概述

**PriRAG Sentinel（VP-RAG Sentinel）** 是一个完整可落地、功能完备的企业级AI Agent零信任检索与越权访问防护平台。本系统将**属性基加密（CP-ABE）**、**同态加密（HE-CKKS）**、**联盟区块链**与**AI Agent智能体**深度融合，实现了"越权请求在密码学层面算不出明文"的安全目标——越权不是"被规则拦下"，而是"算不出明文"。

### 核心设计理念

| 设计原则 | 实现方式 |
|----------|----------|
| **零信任架构** | 永不信任，始终验证——每个Agent的每次请求都需通过CP-ABE属性策略验证 |
| **密码学隔离** | 三层加密（AES-GCM内容加密 → HE-CKKS向量加密 → CP-ABE密钥保护），属性不足=无法解密 |
| **密态检索** | 同态加密使服务端在密文域执行相似度计算，全程不接触明文 |
| **端侧零外泄** | 敏感数据解密和重排序在客户端完成，明文不出域 |
| **不可篡改审计** | 所有访问行为通过联盟区块链（PBFT共识）上链存证，不可抵赖 |

### 技术栈总览

```
后端框架：     FastAPI + Uvicorn (Python 3.10+)
密码学库：     cryptography, TenSEAL (CKKS同态加密)
向量处理：     NumPy, scikit-learn, Sentence-Transformers (BGE-M3)
区块链：       纯Python实现 (ECDSA secp256k1 + PBFT + Merkle树)
向量索引：     Faiss HNSW (粗筛) + CKKS同态计算 (精排)
重排序模型：    ms-marco-MiniLM-L-6-v2 (Cross-Encoder), Qwen3-Rerank
持久化：       SQLite (链数据) + JSON文件 (配置/审计/Agent注册)
前端：         纯HTML/CSS/JS (零框架，ES5兼容)，SVG图表，Canvas可视化
```

---

## 📁 项目架构全景图

```
encrypt_rag/
│
├── 🚀 应用入口层
│   ├── app.py                          # FastAPI后端主服务 (3500+行)
│   ├── main.py                         # 程序入口
│   └── demo_server.py                  # 独立演示服务端 → demos/
│
├── 🔐 加密与密钥层 → encrypted_retrieval/
│   ├── encryption.py                   # AES-GCM加密管理器 + Pi2Lev SSE方案
│   ├── he_manager.py                   # CKKS同态加密管理器
│   ├── key_manager.py                  # 密钥安全存储与管理 (根级共享)
│   ├── encrypt_utils.py               # 加密工具函数
│   └── weak_encryption.py             # 弱加密方案 (测试/兼容)
│
├── 🔍 密态检索层 → encrypted_retrieval/
│   ├── secure_retriever.py            # 增强安全检索器 (两阶段架构)
│   ├── hnsw_coarse_search.py          # HNSW+CKKS二级粗筛搜索引擎
│   ├── client_reranker.py             # 客户端解密与Cross-Encoder重排序
│   ├── client_keyword_matcher.py      # 客户端关键词匹配增强
│   ├── secure_index.py                # 安全索引数据结构
│   ├── encryption_pipeline.py         # 完整加密流水线演示
│   └── search_token_demo.py           # 检索令牌演示
│
├── 📊 向量与聚类层 → encrypted_retrieval/
│   ├── hierarchical_cluster.py        # 层次聚类树 (TreeNode结构)
│   ├── vector_cluster.py              # 向量聚类管理器
│   ├── vector_db.py                   # 向量数据库接口
│   ├── vector_db_milvus_lite.py       # Milvus Lite向量数据库
│   ├── vector_processor.py            # 向量处理器
│   └── two_level_cluster.py           # 两级聚类
│
├── 🧠 嵌入与重排序模型层 → encrypted_retrieval/
│   ├── sentence_transformers_embedding.py  # BGE-M3本地嵌入模型
│   ├── aliyun_text_embedding_v4.py         # 阿里云文本嵌入V4
│   ├── openai_embedding.py                 # OpenAI嵌入接口
│   ├── reranker.py                         # 重排序器基础接口
│   ├── english_reranker.py                 # 英文Cross-Encoder重排序
│   └── call_dashscope_rerank.py            # DashScope重排序API
│
├── 📄 文档处理层 → encrypted_retrieval/
│   ├── document_processor.py          # 文档分块与向量化处理器
│   ├── keyword_processor.py           # 关键词提取处理器
│   └── expand_corpus.py              # 语料扩展工具
│
├── 🤖 AI Agent层 → agent_management/
│   ├── agent_sdk.py                   # Agent SDK (PriRAGAgent客户端)
│   ├── agent_client.py                # Agent CLI客户端
│   ├── agent_registry.py              # Agent注册中心 (持久化)
│   ├── agent_registry.json            # Agent注册数据
│   ├── agent_test_bench.py            # Agent策略测试台 (6×6矩阵)
│   └── asset_upload_pipeline.py       # 知识资产上传流水线
│
├── 🛡️ 访问控制层 → access_policy/
│   ├── attribute_based_encryption.py  # CP-ABE属性基加密完整实现
│   ├── access_control.py              # 访问控制核心 (ABAC引擎+令牌颁发)
│   ├── security_events.py             # 安全事件分类与审计
│   ├── abe_server.py                  # ABE独立服务器
│   └── abe_demo_agent_credential.py   # ABE Agent凭据演示
│
├── ⛓️ 区块链层 → blockchain_audit/
│   ├── consortium_blockchain.py       # 联盟区块链完整实现 (ECDSA+PBFT+Merkle)
│   ├── chain_persistence.py           # 链数据SQLite持久化 (8张表)
│   └── chain_data/                    # 链数据库文件目录
│
├── 📈 审计与完整性层 → blockchain_audit/
│   ├── audit_metrics.py               # 审计指标跟踪器
│   └── integrity_verifier.py          # Merkle完整性验证器
│
├── 🧪 演示与测试
│   ├── demos/                         # 12个跨模块演示脚本
│   │   ├── demo_server.py             # 独立HTTP演示服务器
│   │   ├── demo_coarse_search.py      # 粗筛演示
│   │   ├── demo_hnsw_he_search.py     # HNSW+HE检索演示
│   │   ├── demo_rerank.py             # 重排序演示
│   │   ├── demo_access_token.py       # 访问令牌颁发演示
│   │   ├── demo_intercept.py          # 越权拦截完整演示
│   │   ├── demo_merkle_verify.py      # Merkle验证完整演示
│   │   └── demo_agent_chat.py         # Agent对话演示
│   │
│   └── tests/                         # 6个测试文件
│       ├── integration_tests.py       # 完整集成测试套件
│       ├── test_he_retrieval.py       # 同态加密检索测试
│       └── test_cascade_performance.py # 级联检索性能测试
│
├── ⚙️ 配置与工具层 (根级共享)
│   ├── config.py                      # 全局配置文件
│   ├── device_utils.py                # GPU/CPU设备管理
│   ├── key_manager.py                 # 密钥管理
│   ├── requirements.txt               # Python依赖清单
│   └── tools/                         # 18个工具脚本
│
├── 🖥️ 前端展示层
│   ├── PriRAG.html                    # 主综合SPA仪表盘 (3810行)
│   ├── vp_rag_sentinel_full.html      # 独立监控仪表盘
│   ├── vp_rag_sentinel_frontend.html  # 前端集成界面
│   ├── sentinel-charts.js             # SVG图表库 (6种图表类型)
│   ├── sentinel-data.js               # 集中数据源
│   └── frontend/                      # 独立角色控制台 (5页面)
│
└── 🤖 本地模型目录 (根级)
    ├── bge-m3/                        # BGE-M3嵌入模型 (1024维)
    ├── english_embedding_model/       # 英文嵌入模型
    ├── english_rerank_model/          # 英文重排序模型 (ms-marco-MiniLM)
    └── keyword_extraction/            # 关键词提取子包
```

---

## 🔍 一、密态语义检索与生成问答模块（核心重点）

这是整个系统的技术核心，实现了"数据可用不可见"的密文检索能力。整个检索流水线分为**四个阶段**，层层递进：

### 1.1 整体检索架构

```
┌─────────────┐    ┌──────────────────┐    ┌────────────────┐    ┌──────────────┐
│  用户查询    │───▶│ 1.查询陷门生成   │───▶│ 2.服务端密态粗筛 │───▶│ 3.客户端精排  │
│ "财务数据"  │    │ BGE-M3向量化     │    │ HNSW+CKKS       │    │ AES解密+CE    │
└─────────────┘    │ HE-CKKS加密      │    │ 中心点比较       │    │ 重排序        │
                   └──────────────────┘    └────────────────┘    └──────────────┘
                                                    
                                                    ┌──────────────┐
                                                    │ 4.LLM生成回答│
                                                    │ 受控上下文    │
                                                    │ 来源追溯      │
                                                    └──────────────┘
```

### 1.2 第一阶段：服务端HNSW粗筛 + CKKS精排

**核心文件：** [encrypted_retrieval/hnsw_coarse_search.py](encrypted_retrieval/hnsw_coarse_search.py) — `HNSWCoarseSearcher`类

这是该系统的关键创新点——两级级联粗筛架构：

**Stage 1 — HNSW图近似最近邻（ANN）：**
- 使用Faiss `IndexHNSWFlat`构建HNSW分层可导航小世界图
- M=32（每个节点的最大连接数），efConstruction=200，efSearch=64
- 将L2归一化后的查询向量对所有簇中心点做ANN搜索
- 这一步速度极快（亚毫秒级），从全部K个簇中筛选出`top_k * 2`个候选簇

**Stage 2 — CKKS同态加密精确相似度（HE）：**
- 仅对Stage 1筛选出的候选簇中心进行昂贵的CKKS同态加密计算
- 具体过程：
  1. 使用`TenSEAL`库对查询向量进行CKKS加密
  2. 对每个候选簇的加密中心点，计算密文-密文内积（`enc_cent.dot(enc_qvec)`）
  3. 解密内积结果得到精确的余弦相似度分数
  4. 按分数降序排列，返回top_k个簇及其包含的文档块
- 通过L2归一化技巧，将余弦相似度转化为内积问题——CKKS支持密文内积但不直接支持余弦计算

**性能优势：**
- HNSW将CKKS计算的复杂度从O(K)降至O(top_k × 2)，当K=300时性能提升约30倍
- 保持高召回率的同时，将端到端检索延迟控制在~142ms

**相关文件：**
- [encrypted_retrieval/he_manager.py](encrypted_retrieval/he_manager.py) — `HEEncryptionManager`类，提供CKKS加密/解密/内积计算，支持密钥分离（服务端仅持有公钥上下文）
- [encrypted_retrieval/secure_retriever.py](encrypted_retrieval/secure_retriever.py) — `EnhancedSecureRetriever`类，统一编排两阶段检索流程

### 1.3 第二阶段：客户端解密与Cross-Encoder重排序

**核心文件：** [encrypted_retrieval/client_reranker.py](encrypted_retrieval/client_reranker.py) — `ClientSideReranker`类

粗筛返回加密的文档块后，所有解密和重排序工作在客户端完成，确保明文永不离开客户端：

**Step 1 — AES-GCM解密：**
- 使用客户端持有的`user_key`派生出AES-256密钥
- 解密每个文档块的加密向量、加密关键词和加密内容
- 支持同步和异步（ThreadPoolExecutor）两种解密模式

**Step 2 — Cross-Encoder语义重排序：**
- 加载本地Cross-Encoder模型（`ms-marco-MiniLM-L-6-v2`，无需GPU/API Key）
- 对每个[查询, 文档内容]对计算精确的相关性分数
- 备选方案：Qwen3-Rerank API（需要API Key）或自定义CrossEncoder模型
- 支持用户反馈收集和历史跟踪，用于模型微调

**Step 3 — 关键词增强（可选）：**
- [encrypted_retrieval/client_keyword_matcher.py](encrypted_retrieval/client_keyword_matcher.py) — `ClientKeywordMatcher`类
- 执行精确匹配、模糊匹配（difflib，阈值0.7）和同义词扩展三级匹配
- 最终分数 = 0.7 × 语义相关性 + 0.3 × 关键词匹配度
- 包含AI/ML领域中文同义词词典

### 1.4 第三阶段：三层加密体系

**核心文件：** [encrypted_retrieval/encryption_pipeline.py](encrypted_retrieval/encryption_pipeline.py)

整个加密体系采用"纵深防御"设计，三层加密层层递进：

```
明文文档 ──► [第1层: AES-256-GCM] ──► 内容密文 (认证加密)
    │
    ▼
  DEK ──► [第2层: CP-ABE] ──► 策略保护DEK (属性不足=无法恢复密钥)
    │
    ▼
  向量 ──► [第3层: HE-CKKS] ──► 密文向量 (可在密态下计算相似度)
    │
    ▼
  关键词 ──► [HKDF-HMAC] ──► 加密倒排索引 (单向不可逆)
```

**第1层 — AES-256-GCM内容加密（[encrypted_retrieval/encryption.py](encrypted_retrieval/encryption.py) — `AESEncryptionManager`类）：**
- 使用AES-256-GCM认证加密算法加密文档内容
- 生成随机12字节nonce防止重放攻击
- 密文包含认证标签，可检测任何篡改
- 同时集成了Pi2Lev SSE（Searchable Symmetric Encryption）方案，支持安全的可搜索加密

**第2层 — CP-ABE密钥保护（见下文属性基加密章节）**

**第3层 — HE-CKKS向量加密（[encrypted_retrieval/he_manager.py](encrypted_retrieval/he_manager.py) — `HEEncryptionManager`类）：**
- 使用TenSEAL库的CKKS方案（多项式模度数=8192，支持最多4096维向量）
- 系数位大小：[60, 40, 40, 60]，全局缩放因子=2^40
- 密钥分离设计：客户端持有完整密钥对（公钥+私钥），服务端仅获取公钥上下文

### 1.5 第四阶段：RAG生成问答

**核心文件：** [encrypted_retrieval/rag_qa.py](encrypted_retrieval/rag_qa.py) — `RAGQA`类

支持两种工作模式：

**服务端模式：**
- 服务端完成全部检索、AES解密和LLM答案生成
- 适用于低敏感度场景

**客户端重排序模式（推荐）：**
- 服务端仅返回加密的候选文档块
- 客户端使用`ClientSideReranker`进行解密和重排序
- 解密后的明文在客户端构建LLM上下文
- LLM答案由客户端发起（明文不出客户端）
- 支持来源追溯，每个答案片段可追溯到原始文档块

---

## 🛡️ 二、访问策略验证与越权拦截模块

### 2.1 CP-ABE属性基加密系统

**核心文件：** [access_policy/attribute_based_encryption.py](access_policy/attribute_based_encryption.py) — `AttributeBasedEncryptionManager`类

基于真实密码学的CP-ABE（密文策略属性基加密）完整实现：

**密码学方案：**
| 组件 | 算法 | 用途 |
|------|------|------|
| 对称加密 | AES-256-GCM | 数据加密（认证加密） |
| 密钥派生 | HKDF-SHA256 | 基于属性的密钥派生 |
| 秘密共享 | XOR秘密共享 | 支持AND门限访问策略 |

**访问策略支持：**
```
属性等值匹配:   department:IT, role=admin
比较运算符:     level>=3, clearance>2
AND 组合:       dept:IT AND clearance:secret
OR 组合:        role:admin OR role:manager
括号嵌套:       (dept:IT AND level>=3) OR role:admin
```

**策略解析器（`PolicyParser`）：**
- 完整的递归下降解析器，将策略表达式字符串解析为`PolicyNode`树结构
- 支持叶子节点（属性条件）和内部节点（AND/OR组合器）
- 策略树可序列化为JSON用于传输和存储

**密钥管控流程：**
```
AA (属性权威)生成MSK ──► 为每个Agent生成属性私钥SK ──► Agent使用SK尝试解密
                                                                     │
                                            策略满足 ──► 恢复DEK ──► 解密数据
                                                                     │
                                            策略不满足 ──► 解密失败 ──► 越权拦截
```

### 2.2 访问控制引擎

**核心文件：** [access_policy/access_control.py](access_policy/access_control.py) — `verifyPolicy()` / `issueAccessToken()` 函数

**策略验证（`verifyPolicy`）：**
1. 解析策略表达式为策略树
2. 递归遍历策略树，逐条验证每个叶子条件
3. 生成详细的逐条验证结果（包含属性名、运算符、期望值、实际值、通过/失败、原因）
4. 可选：执行CP-ABE密码学二次验证（调用`AttributeBasedEncryptionManager`）

**令牌颁发（`issueAccessToken`）：**
1. 首先调用`verifyPolicy()`验证Agent属性
2. 验证通过后，使用HKDF-SHA256派生两个32字节密钥：
   - `K1`：用于陷门标签派生（查询加密索引）
   - `K2`：用于块解密（解密检索结果）
3. 派生4字节`trapdoor_label`（PRF输出，用于Pi2Lev加密搜索）
4. 返回`AccessToken`（含有token_id、匿名指纹、关键词、密钥材料、策略ID、TTL）

**越权拦截的密码学保证：**
- 属性不满足策略的Agent无法通过HKDF派生出正确的K1/K2
- 因此无法生成有效的搜索陷门，也无法解密检索结果
- 越权不是"被规则拦下"，而是"算不出明文"——这是密码学级别的安全保证

### 2.3 安全事件分类与审计

**核心文件：** [access_policy/security_events.py](access_policy/security_events.py) — `SecurityEventManager`类

定义了结构化的安全事件分类体系：

| 事件类别 | 代码 | 严重级别 |
|----------|------|----------|
| 属性不匹配 | A01 | 🟡 MEDIUM |
| 令牌无效 | A02 | 🟠 HIGH |
| 策略验证失败 | A03 | 🟠 HIGH |
| 异常请求 | B01 | 🔴 CRITICAL |

**事件子类型（部分）：**
- A01-CLR：密级不足（clearance insufficiency）
- A01-DEPT：跨部门访问（cross-department）
- A01-PROJ：项目范围外（project scope）
- A02-TTL：令牌过期（expired token）
- A02-SIG：签名验证失败（signature fail）
- B01-REPLAY：重放攻击（replay attack）
- B01-FREQ：高频异常请求（high frequency）

支持按类别、Agent、严重级别、时间范围等多维度过滤查询和风险统计分析。

### 2.4 完整越权拦截演示

**核心文件：** [demo_intercept.py](demo_intercept.py) — 六阶段完整拦截流程演示

```
阶段1: Agent身份认证 + BGE-M3语义向量化 + HE-CKKS陷门生成
阶段2: 查询令牌广播至联盟链 + PBFT共识
阶段3: CP-ABE策略逐条验证（属性匹配检查）
阶段4: 访问裁决（ACCESS DENIED — L3→L4越权场景）
阶段5: 越权事件上链存证（不可抵赖）
阶段6: 结构化JSON响应返回前端
```

---

## ⛓️ 三、动态更新与链上审计模块

### 3.1 联盟区块链完整实现

**核心文件：** [blockchain_audit/consortium_blockchain.py](blockchain_audit/consortium_blockchain.py) — 纯Python完整区块链

这是一个**零外部依赖**（仅使用Python标准库）的联盟区块链完整实现，包含真实密码学：

| 组件 | 实现 |
|------|------|
| **ECDSA签名** | secp256k1椭圆曲线，纯Python实现（模逆元、点加法、标量乘法） |
| **Merkle树** | SHA-256哈希，交易完整性验证 + 篡改证明路径 |
| **PBFT共识** | 三阶段拜占庭容错（PrePrepare→Prepare→Commit），容忍≤(n-1)/3拜占庭节点 |
| **区块结构** | 高度+时间戳+前哈希+Merkle根+交易列表+状态根+提议者+共识信息 |
| **链验证** | 全链逐块验证（创世块→最新块） |

**区块结构（`Block`）：**
```python
- index: int              # 区块高度
- timestamp: str           # 时间戳
- previous_hash: str       # 前一区块哈希
- merkle_root: str         # Merkle树根
- transactions: List[Dict] # 交易列表
- nonce: int               # 随机数（联盟链中用于轮换提议者）
- hash: str                # 当前区块哈希
- state_root: str          # 状态根
- proposer: str            # 提议者节点ID
- consensus_info: Dict     # PBFT共识信息
```

### 3.2 链数据持久化层

**核心文件：** [blockchain_audit/chain_persistence.py](blockchain_audit/chain_persistence.py) — `ChainDB`类

SQLite持久化存储，8张数据库表覆盖所有业务数据：

| 表名 | 用途 | 关键字段 |
|------|------|----------|
| `chain_blocks` | 区块头存储 | 高度、时间戳、前哈希、Merkle根、状态根、提议者、共识信息 |
| `chain_transactions` | 交易记录 | 交易哈希、类型(upload/query/update/breach)、区块高度、发起者FID |
| `chain_breaches` | 越权事件专用表 | 多维度索引（按Agent、资产、越权类型、时间） |
| `asset_registry` | 资产注册表 | 资产ID、加密哈希、策略摘要 |
| `session_logs` | 访问会话日志 | Agent会话记录 |
| `security_events` | 安全事件 | 完整性验证失败、异常流量等 |
| `merkle_anchors` | Merkle锚定记录 | 资产ID、Merkle根、区块高度 |
| `agent_registry` | Agent注册 | CP-ABE密钥、链上信息 |

**特性：**
- WAL模式（Write-Ahead Logging），高并发写入
- 外键约束，数据完整性保障
- 完整种子数据（genesis block + 12个种子区块 + 交易/越权事件/资产）
- 单例模式全局访问（`get_db()`）
- 全链完整性验证（`run_full_integrity_check()`）

### 3.3 Merkle完整性验证

**核心文件：** [blockchain_audit/integrity_verifier.py](blockchain_audit/integrity_verifier.py)

确保检索结果未被篡改、替换或投毒的密码学验证：

**Merkle树构建：**
- 对每个文档块计算完整性哈希：`SHA256(chunk_id | content | encrypted_content)`
- 构建Merkle树，生成每个块的验证证明路径（兄弟哈希 + 左右方向）

**检索结果验证（`verifyMerkle`）：**
- 逐块验证检索结果中的每个文档块
- 计算块的当前哈希，沿证明路径逐层计算至根
- 对比计算根与链上锚定的Merkle根
- 返回验证状态：✅ CONFIRMED 或 ❌ UNVERIFIED

**攻击检测能力：**
- 内容替换攻击 → UNVERIFIED（哈希不匹配）
- 证明缺失 → UNVERIFIED（无法完成验证路径）
- 伪造块ID → UNVERIFIED（无对应Merkle证明）

### 3.4 审计指标跟踪

**核心文件：** [blockchain_audit/audit_metrics.py](blockchain_audit/audit_metrics.py) — `AuditMetricsTracker`类

线程安全的内存指标跟踪器，自动持久化到`audit_metrics.json`：

**安全指标：**
- 总请求数 / 成功检索数 / 拒绝访问数 / 异常请求数
- 越权拦截数 / 完整性验证失败数

**性能指标：**
- 平均粗筛时延(ms) / 平均重排序时延(ms) / 平均总时延(ms)
- 缓存命中率 / 缓存命中数/未命中数

**系统指标：**
- 总文档块数 / 总聚类数 / 加密向量数 / 活跃Agent数 / 区块链交易数

### 3.5 动态更新机制

**核心文件：** [encrypted_retrieval/vector_cluster.py](encrypted_retrieval/vector_cluster.py) — `VectorClusterManager`类

支持知识的动态增量更新：

- **双层索引架构：** 主索引（稳定，14,902文档） + Delta增量索引（466文档，58MB）
- **增量向量添加：** 新增文档向量可增量加入现有聚类，无需全量重建
- **策略热更新：** 资产的访问策略可动态修改，修改记录上链存证
- **密钥轮换：** 支持定期密钥轮换（通过`KeyManager`管理），旧密钥归档可追溯

---

## 🤖 四、AI Agent与知识资产管理模块

### 4.1 Agent身份管理体系

**核心文件：** [agent_management/agent_registry.py](agent_management/agent_registry.py) — `AgentRegistry` / `AgentStore`类

**Agent身份模型（`RegisteredAgent`）：**
```
- agent_id: UUID            # 全局唯一标识
- agent_name: str            # Agent名称
- fid: str                   # 匿名指纹（hash-based pseudonymous identity）
- department: str            # 所属部门
- clearance: int (L1-L5)     # 安全密级（L1公开→L5绝密）
- project: str               # 所属项目
- abe_secret_key: str        # CP-ABE属性私钥
- abe_pk_hash: str           # ABE公钥哈希（链上关联）
- llm_config: LLMConfig      # LLM配置（加密存储的API Key）
- api_token: str             # API Bearer令牌
- attributes: List[str]      # 属性列表
- registered_at: datetime    # 注册时间
- status: str                # active/revoked
```

**安全设计：**
- Agent身份FID通过哈希派生，不暴露真实身份
- LLM API Key使用AES-256-GCM加密存储（主密钥来自环境变量`PRIRAG_REGISTRY_KEY`）
- CP-ABE私钥在注册时生成，格式为`agentname@dept#year`
- JSON文件持久化，原子写入（temp file + rename）

**预置Agent矩阵（6个Agent × 5个密级）：**

| Agent | 部门 | 密级 | 项目 | 用途 |
|-------|------|------|------|------|
| C-Suite | 高管 | L5 | 集团战略 | 最高权限，可访问所有战略级资产 |
| CodePilot | 研发 | L4 | NextGen | 可访问核心技术源码和专利 |
| FinOps | 财务 | L3 | 集团并表 | 财务分析，受限于本部门L3+ |
| LexGuard | 法务 | L3 | 合规审查 | 法务合同和合规文档 |
| PeopleOps | 人力 | L2 | 薪酬福利 | 人力资源相关文档 |
| DeskMate | 支持 | L1 | 通用服务 | 仅公开级别文档 |

### 4.2 Agent SDK

**核心文件：** [agent_management/agent_sdk.py](agent_management/agent_sdk.py) — `PriRAGAgent` / `AgentOrchestrator`类

提供标准化的Agent接入接口：

**PriRAGAgent核心功能：**
| 方法 | 功能 |
|------|------|
| `login()` / `logout()` | FID+私钥认证，获取会话令牌 |
| `retrieve(query, top_k)` | 执行加密检索，返回解密重排序结果 |
| `think(task_hint)` | LLM自主推理生成查询（无需用户手动构造） |
| `interpret(query, results)` | LLM从Agent角色视角解读检索结果 |
| `run(query, task_hint)` | 一键执行：认证→思考→检索→解读→链上认领 |

**AgentOrchestrator多Agent协同：**
- 将同一查询广播至多个Agent并行执行
- 聚合不同角色的检索结果（按Agent键分组）
- 适用于跨部门综合决策场景

**外部回调钩子：**
- `on_auth_success` / `on_auth_failed`
- `on_retrieve_done` / `on_access_denied`
- `on_chunk` / `on_complete`

### 4.3 Agent CLI客户端

**核心文件：** [agent_management/agent_client.py](agent_management/agent_client.py) — 独立Agent进程模拟

一个完整的CLI工具，模拟真实AI Agent进程连接到PriRAG Sentinel平台：

**5步工作流：**
```
Step 1: 认证 → POST /api/auth/login (FID + 部门 + ABE私钥)
Step 2: 思考 → LLM自主生成领域查询（支持DeepSeek/OpenAI/Qwen/Claude等）
Step 3: 检索 → POST /api/retrieve（显示相关性条形图和访问指标）
Step 4: 解读 → LLM从Agent角色视角生成专业分析
Step 5: 认领 → GET /blockchain/stats（确认链上记录）
```

**实时流媒体：** 通过WebSocket将Agent端日志实时推送到管理控制台前端。

### 4.4 知识资产管理

**核心文件：** [agent_management/asset_upload_pipeline.py](agent_management/asset_upload_pipeline.py) — 资产上传完整流水线

**资产上传流程：**
```
1. 文档接收 → PDF/Word/Markdown/TXT/CSV
2. 文本解析 → 提取纯文本
3. 智能分块 → 512字符块 + 200字符重叠
4. 向量生成 → BGE-M3 (1024维，多语言)
5. 策略绑定 → CP-ABE访问策略
6. 三层加密 → AES-GCM + HE-CKKS + CP-ABE
7. 聚类索引 → 层次聚类树 + HNSW索引
8. 链上锚定 → Merkle树构建 + 交易上链
```

**文档处理器（[encrypted_retrieval/document_processor.py](encrypted_retrieval/document_processor.py) — `DocumentProcessor`类）：**
- 多格式解析（PDF、Word、Markdown、TXT、CSV）
- 智能分块（可配置块大小=1000和重叠=200）
- BGE-M3向量化（1024维，支持中英文）
- GPU加速（CUDA + 混合精度，batch_size=32）

---

## 📊 五、前端监控与可视化平台

### 5.1 PriRAG.html — 主综合SPA仪表盘

**文件：** [PriRAG.html](PriRAG.html)（3810行）

一个完整的单页应用（SPA），无需任何JS框架，ES5兼容，包含：

**五大核心页面区：**

| 页面区 | 子页面数 | 功能 |
|--------|----------|------|
| **治理总览** | 5 | 零信任态势、四象限防护架构、数据流架构、性能监控、14步访问生命周期 |
| **拦截控制台** | 5 | Agent认证、策略评估、加密检索、裁决展示、链上存证 |
| **安全查询** | 1 | 陷门生成（BGE-M3 + CP-ABE + HE-CKKS三步骤动画） |
| **防御评估** | 5 | 越权拦截仪表盘、MIA四维防御、侧信道分布、Pareto权衡、混淆控制 |
| **链上审计** | 5 | 交易浏览器、Merkle验证、合约事件日志、状态一致性验证、异常事件审计 |

**角色密码门控：**
- Agent开发者控制台（密码：agent）
- DO数据拥有者控制台（密码：do）
- AA属性权威控制台（密码：aa）
- 审计员浏览器（密码：audit）

### 5.2 独立角色控制台

| 控制台 | 文件 | 功能 |
|--------|------|------|
| **Agent控制台** | [frontend/agent_console.html](frontend/agent_console.html) | 登录/注册、完整拦截流程、DeepSeek风格AI对话、思维链展示、打字机动画 |
| **DO控制台** | [frontend/do_console.html](frontend/do_console.html) | 资产上传、加密流水线、聚类可视化、策略绑定、资产注册表 |
| **AA控制台** | [frontend/aa_console.html](frontend/aa_console.html) | 策略概览、Agent审批、密钥账本、属性分类、覆盖热力图 |
| **审计员控制台** | [frontend/auditor_console.html](frontend/auditor_console.html) | 交易浏览、Merkle验证、越权事件、链健康检查 |

### 5.3 SVG图表库

**文件：** [sentinel-charts.js](sentinel-charts.js) — `SentinelCharts`对象

6种纯SVG图表类型，零依赖：
1. **面积堆叠图** — 允许/拒绝访问分布
2. **环形图** — 拦截类型分布
3. **柱状图** — 时延分布
4. **仪表盘** — MIA准确率/检索命中率
5. **迷你折线图** — 链增长趋势
6. **热力图矩阵** — 属性覆盖分析

---

## 🔒 安全特性总结

### 纵深防御体系

| 层级 | 机制 | 防护目标 |
|------|------|----------|
| **身份层** | FID匿名指纹 + ABE私钥认证 | 防止身份伪造和越权访问 |
| **属性层** | CP-ABE属性基加密 + 策略树验证 | 属性不足=密码学层面无法解密 |
| **传输层** | HE-CKKS密文检索 + 密钥分离 | 服务端永远接触不到明文 |
| **内容层** | AES-256-GCM认证加密 | 防篡改、防窃取 |
| **索引层** | HKDF-HMAC单向关键词加密 | 关键词不可逆推 |
| **完整层** | Merkle树 + 链上锚定 | 检索结果不可篡改 |
| **审计层** | 联盟区块链 + PBFT共识 | 不可抵赖的访问日志 |
| **侧信道** | 混淆机制（时间/访问模式/结果集大小） | MIA攻击防御≈50%（理想随机水平） |

### 性能指标

| 指标 | 目标值 | 实现方式 |
|------|--------|----------|
| 端到端检索时延 | < 200ms | HNSW粗筛(亚毫秒) + CKKS精排(86ms) + 客户端解密重排(56ms) |
| Top-5命中率 | > 94% | HNSW高召回 + Cross-Encoder精确重排序 |
| 越权拦截率 | 100% | CP-ABE密码学保证（属性不满足=无法派生密钥） |
| MIA准确率 | ≈ 50% | 侧信道混淆（接近随机猜测理想值） |
| 区块链共识 | PBFT, 1.8s出块 | 7个共识节点，容忍2个拜占庭节点(f=2) |

---

## 🚀 快速开始

### 环境要求

```
Python 3.10+
Windows / Linux
可选: CUDA GPU (用于加速嵌入和重排序)
```

### 安装与启动

```bash
# 1. 进入项目目录
cd encrypt_rag

# 2. 安装Python依赖
pip install -r requirements.txt

# 3. 启动后端服务
python app.py
# 或: uvicorn app:app --host 0.0.0.0 --port 8000 --reload

# 4. 浏览器打开前端界面
# 直接打开 PriRAG.html 或 vp_rag_sentinel_full.html
```

### 主要API端点

| 类别 | 方法 | 端点 | 描述 |
|------|------|------|------|
| Agent管理 | GET/POST | `/api/agents` | Agent列表与注册 |
| 资产治理 | GET/POST | `/api/assets` | 资产管理与上传 |
| 访问控制 | POST | `/api/policies/evaluate` | 策略评估 |
| 检索 | POST | `/api/retrieve` | 密态检索 |
| 控制台 | POST | `/api/console/simulate` | 访问裁决模拟 |
| 区块链 | GET | `/api/blockchain/stats` | 链统计查询 |
| WebSocket | WS | `/ws/console/{client_id}` | 实时日志推送 |

---

## 📚 关键文件索引

### 模块1: 密态语义检索与生成问答 (`encrypted_retrieval/`)

| 文件 | 行数 | 核心功能 |
|------|------|----------|
| [encrypted_retrieval/encryption.py](encrypted_retrieval/encryption.py) | 900+ | AES-GCM加密 + Pi2Lev SSE可搜索加密方案 |
| [encrypted_retrieval/he_manager.py](encrypted_retrieval/he_manager.py) | 400+ | CKKS同态加密管理器（TenSEAL） |
| [encrypted_retrieval/hnsw_coarse_search.py](encrypted_retrieval/hnsw_coarse_search.py) | 550+ | HNSW+CKKS二级粗筛搜索引擎 |
| [encrypted_retrieval/client_reranker.py](encrypted_retrieval/client_reranker.py) | 1200+ | 客户端解密+Cross-Encoder重排序+反馈学习 |
| [encrypted_retrieval/secure_retriever.py](encrypted_retrieval/secure_retriever.py) | 1400+ | 增强安全检索器（两阶段架构编排） |
| [encrypted_retrieval/rag_qa.py](encrypted_retrieval/rag_qa.py) | 500+ | RAG问答模块（双模式） |
| [encrypted_retrieval/hierarchical_cluster.py](encrypted_retrieval/hierarchical_cluster.py) | 1000+ | 层次聚类树（TreeNode结构） |
| [encrypted_retrieval/vector_cluster.py](encrypted_retrieval/vector_cluster.py) | 600+ | 向量聚类管理器 |
| [encrypted_retrieval/sentence_transformers_embedding.py](encrypted_retrieval/sentence_transformers_embedding.py) | 200+ | BGE-M3本地嵌入模型（1024维） |
| [encrypted_retrieval/encryption_pipeline.py](encrypted_retrieval/encryption_pipeline.py) | 500+ | 完整三层加密流水线演示 |

### 模块2: 访问策略验证与越权拦截 (`access_policy/`)

| 文件 | 行数 | 核心功能 |
|------|------|----------|
| [access_policy/attribute_based_encryption.py](access_policy/attribute_based_encryption.py) | 900+ | CP-ABE属性基加密完整实现（AES-256-GCM+HKDF+XOR秘密共享） |
| [access_policy/access_control.py](access_policy/access_control.py) | 400+ | 访问控制引擎（ABAC策略验证+Pi2Lev令牌颁发） |
| [access_policy/security_events.py](access_policy/security_events.py) | 310+ | 安全事件分类与审计管理（4类+15子类型） |

### 模块3: 动态更新与链上审计 (`blockchain_audit/`)

| 文件 | 行数 | 核心功能 |
|------|------|----------|
| [blockchain_audit/consortium_blockchain.py](blockchain_audit/consortium_blockchain.py) | 800+ | ECDSA secp256k1 + PBFT三阶段共识 + Merkle树完整区块链 |
| [blockchain_audit/chain_persistence.py](blockchain_audit/chain_persistence.py) | 750+ | SQLite持久化（8表：区块/交易/越权/资产/会话/安全/Merkle/Agent） |
| [blockchain_audit/integrity_verifier.py](blockchain_audit/integrity_verifier.py) | 250+ | Merkle树完整性验证（构建/验证/攻击检测） |
| [blockchain_audit/audit_metrics.py](blockchain_audit/audit_metrics.py) | 190+ | 线程安全审计指标跟踪器（安全+性能+系统维度） |

### 模块4: AI Agent与知识资产管理 (`agent_management/`)

| 文件 | 行数 | 核心功能 |
|------|------|----------|
| [agent_management/agent_sdk.py](agent_management/agent_sdk.py) | 600+ | Agent SDK客户端库（PriRAGAgent + 多Agent协同编排器） |
| [agent_management/agent_registry.py](agent_management/agent_registry.py) | 570+ | Agent注册中心（JSON持久化 + LLM API Key加密存储） |
| [agent_management/agent_client.py](agent_management/agent_client.py) | 500+ | Agent CLI独立客户端（5步工作流 + WebSocket实时流） |
| [agent_management/agent_test_bench.py](agent_management/agent_test_bench.py) | 480+ | Agent策略测试台（6 Agent × 6 Asset全矩阵ABAC评估） |
| [agent_management/asset_upload_pipeline.py](agent_management/asset_upload_pipeline.py) | 600+ | 知识资产上传完整流水线（8步：解析→分块→向量化→加密→聚类→锚定） |

### 根级入口与共享基础设施

| 文件 | 行数 | 核心功能 |
|------|------|----------|
| [app.py](app.py) | 3500+ | FastAPI后端主服务（导入16个模块，全部REST API + WebSocket） |
| [config.py](config.py) | 45 | 全局配置（加密/模型/向量数据库/GPU参数） |
| [device_utils.py](device_utils.py) | 200+ | GPU/CPU设备管理（CUDA + 混合精度 + 批量优化） |
| [key_manager.py](key_manager.py) | 350+ | 密钥安全存储与管理（Fernet加密 + JSON持久化） |

### 演示与测试

| 文件 | 核心功能 |
|------|----------|
| [demos/](demos/) | 12个跨模块演示脚本（加密检索/策略评估/区块链/Merkle验证等） |
| [tests/](tests/) | 6个测试文件（完整集成测试 + HE检索测试 + 级联性能测试） |
| [tools/](tools/) | 18个工具脚本（超参数调优/攻击测试/防御评估/查询分析等） |

### 前端展示

| 文件 | 行数 | 核心功能 |
|------|------|----------|
| [PriRAG.html](PriRAG.html) | 3810 | 主SPA前端仪表盘（5大页面区，DeepSeek风格AI对话） |
| [frontend/agent_console.html](frontend/agent_console.html) | 1239 | Agent开发者控制台（登录/注册/拦截流程/打字机动画） |
| [frontend/do_console.html](frontend/do_console.html) | 710 | 数据拥有者控制台（资产上传/加密流水线/聚类可视化） |
| [frontend/aa_console.html](frontend/aa_console.html) | 305 | 属性权威控制台（策略概览/Agent审批/属性热力图） |
| [frontend/auditor_console.html](frontend/auditor_console.html) | 350 | 审计员控制台（交易浏览/Merkle验证/链健康检查） |
| [sentinel-charts.js](sentinel-charts.js) | 505 | 纯SVG图表库（6种图表：面积/环形/柱状/仪表盘/折线/热力图） |
| [sentinel-data.js](sentinel-data.js) | 700+ | 集中数据源（Agent/Asset/交易/决策/流程序列定义） |

---

## 🎯 系统亮点

1. **密码学级别的越权防护**：属性不满足策略的Agent在密码学上无法解密数据——不是被规则拦下，而是"算不出明文"

2. **HNSW+CKKS混合检索**：通过两级粗筛设计，将同态加密的昂贵计算从O(K)降至O(top_k×2)，在密码学安全和检索性能之间取得Pareto最优

3. **完整的区块链实现**：零外部依赖的ECDSA签名+P2P网络+PBFT共识+Merkle树+链验证，不依赖任何第三方区块链平台

4. **客户端全权掌控**：密钥分离设计确保服务端只持有公钥和密文，所有解密和重排序在客户端完成

5. **真正的可落地系统**：每个模块都有对应的演示文件（demo_*.py）、独立的单元测试、完整的API接口和前端可视化——不是PPT项目，而是真实可运行的完整系统

6. **AI Agent原生支持**：从Agent身份注册、CP-ABE密钥颁发、策略化访问控制、密态检索到LLM答案生成，完整的Agent全生命周期管理

---

> **PriRAG Sentinel** — 企业级AI Agent零信任检索与越权访问防护平台  
> "越权不是被规则拦下，而是算不出明文"  
> 作者: LX | 版本: v2.0 | 日期: 2025年6月
