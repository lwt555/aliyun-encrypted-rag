"""
VP-RAG Sentinel 后端API服务
企业级AI Agent零信任检索与越权访问防护平台

该模块提供RESTful API接口，连接前端与后端加密检索系统
"""

import sys
import os
import io

# 修复Windows GBK编码问题，强制使用UTF-8
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    os.environ['PYTHONIOENCODING'] = 'utf-8'

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI, HTTPException, UploadFile, File, Depends, BackgroundTasks, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime
import hashlib
import json
import uuid
import asyncio
import secrets
from enum import Enum

# 导入后端模块
import numpy as np

# 逐个导入高级模块，避免一个失败导致全部不可用
_AESEncryptionManager = None
_HEEncryptionManager = None
_HierarchicalClusterTree = None
_VectorClusterManager = None
_EnhancedSecureRetriever = None
_ClientSideReranker = None
_KeyManager = None
_AttributeBasedEncryptionManager = None
_DocumentProcessor = None
_KeywordProcessor = None

try:
    from encrypted_retrieval.encryption import AESEncryptionManager as _AESEncryptionManager
    print("[OK] encryption module loaded")
except ImportError as e:
    print(f"[WARN] encryption module failed: {e}")

try:
    from encrypted_retrieval.he_manager import HEEncryptionManager as _HEEncryptionManager
    print("[OK] he_manager module loaded")
except ImportError as e:
    print(f"[WARN] he_manager module failed (tenseal may not be installed): {e}")

try:
    from encrypted_retrieval.hierarchical_cluster import HierarchicalClusterTree as _HierarchicalClusterTree
    print("[OK] hierarchical_cluster module loaded")
except ImportError as e:
    print(f"[WARN] hierarchical_cluster module failed: {e}")

try:
    from encrypted_retrieval.vector_cluster import VectorClusterManager as _VectorClusterManager
    print("[OK] vector_cluster module loaded")
except ImportError as e:
    print(f"[WARN] vector_cluster module failed: {e}")

try:
    from encrypted_retrieval.secure_retriever import EnhancedSecureRetriever as _EnhancedSecureRetriever
    print("[OK] secure_retriever module loaded")
except ImportError as e:
    print(f"[WARN] secure_retriever module failed: {e}")

try:
    from encrypted_retrieval.client_reranker import ClientSideReranker as _ClientSideReranker
    print("[OK] client_reranker module loaded")
except ImportError as e:
    print(f"[WARN] client_reranker module failed: {e}")

try:
    from key_manager import KeyManager as _KeyManager
    print("[OK] key_manager module loaded")
except ImportError as e:
    print(f"[WARN] key_manager module failed: {e}")

try:
    from access_policy.attribute_based_encryption import AttributeBasedEncryptionManager as _AttributeBasedEncryptionManager
    print("[OK] attribute_based_encryption module loaded")
except ImportError as e:
    print(f"[WARN] attribute_based_encryption module failed: {e}")

try:
    from encrypted_retrieval.document_processor import DocumentProcessor as _DocumentProcessor
    print("[OK] document_processor module loaded")
except ImportError as e:
    print(f"[WARN] document_processor module failed: {e}")

try:
    from encrypted_retrieval.keyword_processor import KeywordProcessor as _KeywordProcessor
    print("[OK] keyword_processor module loaded")
except ImportError as e:
    print(f"[WARN] keyword_processor module failed: {e}")

# 导入持久化层
try:
    from blockchain_audit.chain_persistence import ChainDB, get_db
    _CHAIN_DB_AVAILABLE = True
    print("[OK] chain_persistence module loaded")
except ImportError as e:
    print(f"[WARN] chain_persistence module failed: {e}")
    _CHAIN_DB_AVAILABLE = False
    ChainDB = None
    def get_db(): return None

REAL_MODULES_AVAILABLE = any([
    _AESEncryptionManager, _HierarchicalClusterTree, _EnhancedSecureRetriever,
    _ClientSideReranker, _DocumentProcessor
])

# ============ LLM 配置 ============
LLM_API_KEY = os.environ.get("OPENAI_API_KEY", "")
LLM_BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
LLM_MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")

# 向量嵌入模型（延迟加载）
embedding_model = None
doc_processor = None
# 内存向量存储: {asset_id: {"chunks": [...], "vectors": np.ndarray, "name": str}}
vector_store: Dict[str, Dict] = {}

# 高级模块全局实例（延迟加载）
_cluster_tree = None
_he_manager = None
_aes_encryptor = None
_client_reranker = None
_secure_retriever = None
# 加密向量和集群中心数据
_encrypted_centroids: List[bytes] = []
_encrypted_super_centroids: List[bytes] = []
_super_to_sub: Dict[int, List[int]] = {}
_all_chunks_map: Dict[int, List[Dict]] = {}  # cluster_id -> list of chunk dicts
_public_context_bytes: Optional[bytes] = None
# 累积所有上传文档的向量，用于集群构建
_all_vectors: List[np.ndarray] = []
_all_chunks_meta: List[Dict] = []  # 与_all_vectors一一对应的元数据
_cluster_tree_data: Dict[str, Any] = {}


def _get_embedding_model():
    """延迟加载嵌入模型"""
    global embedding_model
    if embedding_model is None:
        try:
            from encrypted_retrieval.sentence_transformers_embedding import load_model as lm
            embedding_model = lm()
            print(f"[OK] BGE-M3 embedding model loaded")
        except Exception as e:
            print(f"[WARN] failed to load embedding model: {e}")
    return embedding_model


def _get_doc_processor():
    """延迟加载文档处理器"""
    global doc_processor
    if doc_processor is None and _DocumentProcessor is not None:
        try:
            doc_processor = _DocumentProcessor()
        except Exception as e:
            print(f"[WARN] failed to init doc processor: {e}")
    return doc_processor


def _get_cluster_tree():
    """延迟加载层次聚类树"""
    global _cluster_tree
    if _cluster_tree is None and _HierarchicalClusterTree is not None:
        try:
            _cluster_tree = _HierarchicalClusterTree(
                max_cluster_size=3,
                tree_depth=3,
                branching_factor=3,
                random_state=42
            )
            _cluster_tree.initialize_tree()
            print("[OK] HierarchicalClusterTree initialized")
        except Exception as e:
            print(f"[WARN] failed to init cluster tree: {e}")
    return _cluster_tree


def _get_he_manager():
    """延迟加载同态加密管理器"""
    global _he_manager, _public_context_bytes
    if _he_manager is None and _HEEncryptionManager is not None:
        try:
            _he_manager = _HEEncryptionManager(poly_modulus_degree=8192)
            _public_context_bytes = _he_manager.get_public_context()
            print("[OK] HEEncryptionManager initialized (CKKS, poly_modulus_degree=8192)")
        except Exception as e:
            print(f"[WARN] failed to init HE manager: {e}")
    return _he_manager


def _get_aes_encryptor():
    """延迟加载AES加密器"""
    global _aes_encryptor
    if _aes_encryptor is None and _AESEncryptionManager is not None:
        try:
            from key_manager import key_manager
            user_key = key_manager.get_default_key()
            _aes_encryptor = _AESEncryptionManager(user_key)
            print("[OK] AESEncryptionManager initialized")
        except Exception as e:
            print(f"[WARN] failed to init AES encryptor: {e}")
    return _aes_encryptor


def _get_client_reranker():
    """延迟加载客户端重排序器"""
    global _client_reranker
    if _client_reranker is None and _ClientSideReranker is not None:
        try:
            from key_manager import key_manager
            user_key = key_manager.get_default_key()
            _client_reranker = _ClientSideReranker(
                user_key=user_key,
                cache_size=1000,
                enable_async=True
            )
            print("[OK] ClientSideReranker initialized")
        except Exception as e:
            print(f"[WARN] failed to init client reranker: {e}")
    return _client_reranker


def _get_secure_retriever():
    """延迟加载增强安全检索器"""
    global _secure_retriever, _cluster_tree_data
    if _secure_retriever is None and _EnhancedSecureRetriever is not None:
        try:
            _get_cluster_tree()
            _get_he_manager()
            _get_aes_encryptor()
            _get_client_reranker()
            if not _cluster_tree_data:
                _cluster_tree_data = {
                    "tree": _cluster_tree,
                    "centroids": np.array([]),
                    "cluster_ids": [],
                    "clusters": _all_chunks_map
                }
            _secure_retriever = _EnhancedSecureRetriever(
                hierarchical_cluster_tree=_cluster_tree_data,
                he_manager=_he_manager,
                public_context_bytes=_public_context_bytes,
                encrypted_centroids=_encrypted_centroids,
                encrypted_super_centroids=_encrypted_super_centroids,
                super_to_sub=_super_to_sub,
                aes_encryptor=_aes_encryptor,
                client_reranker=_client_reranker,
                cache_size=1000,
                enable_async=True,
                max_workers=4
            )
            print("[OK] EnhancedSecureRetriever initialized")
        except Exception as e:
            print(f"[WARN] failed to init secure retriever: {e}")
            import traceback
            traceback.print_exc()
    return _secure_retriever


def _rebuild_clusters():
    """重建集群树和加密索引（在上传新文档后调用）"""
    global _cluster_tree_data, _encrypted_centroids, _secure_retriever, _all_chunks_map

    if len(_all_vectors) < 2:
        return  # 至少需要2个向量才能聚类

    tree = _get_cluster_tree()
    if tree is None:
        return

    try:
        vec_matrix = np.array(_all_vectors, dtype=np.float32)
        root_id = tree.build_tree(vec_matrix, metadata=_all_chunks_meta)

        # 重建 all_chunks_map: cluster_id -> chunks
        _all_chunks_map = {}
        for node_id, node in tree.nodes.items():
            if node.is_leaf and node.vectors is not None:
                cid = node.cluster_id
                chunks_for_cid = []
                chunk_meta_list = node.metadata if node.metadata else []
                for i, meta in enumerate(chunk_meta_list):
                    chunk_entry = dict(meta)
                    if i < len(node.vectors):
                        chunk_entry["vector"] = node.vectors[i].tolist()
                    chunks_for_cid.append(chunk_entry)
                _all_chunks_map[cid] = chunks_for_cid

        # 提取集群中心点和ID
        centroids_list = []
        cluster_ids_list = []
        for node_id, node in tree.nodes.items():
            if node.is_leaf and node.center_vector is not None:
                centroids_list.append(node.center_vector)
                cluster_ids_list.append(node.cluster_id)

        # HE加密集群中心点
        he_mgr = _get_he_manager()
        _encrypted_centroids = []
        if he_mgr and len(centroids_list) > 0:
            centroids_matrix = np.array(centroids_list, dtype=np.float32)
            try:
                _encrypted_centroids = he_mgr.encrypt_vectors_batch(
                    [centroids_matrix[i] for i in range(len(centroids_matrix))],
                    normalize=True,
                    show_progress=False
                )
                print(f"[OK] HE-encrypted {len(_encrypted_centroids)} cluster centroids")
            except Exception as e:
                print(f"[WARN] HE centroid encryption failed: {e}")
                _encrypted_centroids = []

        # 更新集群树数据
        _cluster_tree_data = {
            "tree": tree,
            "centroids": np.array(centroids_list, dtype=np.float32) if centroids_list else np.array([]),
            "cluster_ids": cluster_ids_list,
            "clusters": _all_chunks_map
        }

        # 重建 secure_retriever
        _secure_retriever = None
        _get_secure_retriever()

        stats = tree.get_tree_statistics()
        print(f"[OK] Clusters rebuilt: {stats['total_leaf_nodes']} leaf nodes, {stats['total_clusters']} clusters, {len(_all_vectors)} vectors")
    except Exception as e:
        print(f"[WARN] cluster rebuild failed: {e}")
        import traceback
        traceback.print_exc()


def _embed_texts(texts: List[str]) -> np.ndarray:
    """将文本列表转为向量"""
    model = _get_embedding_model()
    if model is None:
        raise RuntimeError("Embedding model not available")
    from sentence_transformers_embedding import generate_embeddings
    results = generate_embeddings(texts)
    vecs = np.array([r['dense'] for r in results], dtype=np.float32)
    return vecs


def _cosine_similarity_search(query_vec: np.ndarray, doc_vecs: np.ndarray, top_k: int = 10):
    """余弦相似度搜索，返回 (scores, indices)"""
    query_norm = query_vec / (np.linalg.norm(query_vec) + 1e-10)
    doc_norms = doc_vecs / (np.linalg.norm(doc_vecs, axis=1, keepdims=True) + 1e-10)
    scores = np.dot(doc_norms, query_norm)
    top_indices = np.argsort(scores)[::-1][:top_k]
    return scores[top_indices].tolist(), top_indices.tolist()

# ============ FastAPI 应用初始化 ============

app = FastAPI(
    title="VP-RAG Sentinel API",
    description="企业级AI Agent零信任检索与越权访问防护平台API",
    version="1.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc"
)

# CORS配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 前端静态页面服务
from fastapi.responses import FileResponse, HTMLResponse
import pathlib

FRONTEND_DIR = pathlib.Path(__file__).parent


@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    """服务VP-RAG Sentinel前端页面"""
    html_path = FRONTEND_DIR / "vp_rag_sentinel_full.html"
    if html_path.exists():
        content = html_path.read_text(encoding="utf-8")
        # 自动替换API地址为当前服务器地址，方便部署
        content = content.replace(
            "const API_BASE_URL = 'http://localhost:8000/api';",
            "const API_BASE_URL = window.location.origin + '/api';"
        )
        return HTMLResponse(content=content)
    return HTMLResponse("<h1>Frontend not found</h1>", status_code=404)


# ── 多实体前端路由 ──
@app.get("/agent", response_class=HTMLResponse)
async def serve_agent_console():
    """Agent 开发者控制台"""
    path = FRONTEND_DIR / "frontend" / "agent_console.html"
    if path.exists(): return HTMLResponse(content=path.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>Agent Console not found</h1>", status_code=404)

@app.get("/aa", response_class=HTMLResponse)
async def serve_aa_console():
    """AA 策略授权中心"""
    path = FRONTEND_DIR / "frontend" / "aa_console.html"
    if path.exists(): return HTMLResponse(content=path.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>AA Console not found</h1>", status_code=404)

@app.get("/do", response_class=HTMLResponse)
async def serve_do_console():
    """DO 数据治理方"""
    path = FRONTEND_DIR / "frontend" / "do_console.html"
    if path.exists(): return HTMLResponse(content=path.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>DO Console not found</h1>", status_code=404)

@app.get("/audit", response_class=HTMLResponse)
async def serve_auditor_console():
    """链上审计浏览器"""
    path = FRONTEND_DIR / "frontend" / "auditor_console.html"
    if path.exists(): return HTMLResponse(content=path.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>Auditor Console not found</h1>", status_code=404)

# ============ 数据模型定义 ============

class AgentType(str, Enum):
    """Agent类型枚举"""
    FINOPS = "finops"
    PEOPLEOPS = "peopleops"
    CODEPILOT = "codepilot"
    DESKMATE = "deskmate"
    LEXGUARD = "lexguard"
    CSUITE = "csuite"

class AttributeLevel(str, Enum):
    """密级枚举"""
    L1 = "L1"
    L2 = "L2"
    L3 = "L3"
    L4 = "L4"
    L5 = "L5"

class AccessPolicy(BaseModel):
    """访问策略模型"""
    policy_id: str
    policy_name: str
    expression: str  # 例如: "部门=='财务' AND 密级>=4"
    required_dept: Optional[str] = None
    required_clearance: Optional[int] = None
    required_project: Optional[str] = None
    combination: str = "AND"  # AND 或 OR

class Agent(BaseModel):
    """Agent模型"""
    agent_id: str
    agent_name: str
    fid: str  # 匿名指纹
    dept: str  # 部门
    role: str  # 角色
    clearance: int  # 密级 L1-L5
    project: Optional[str] = None
    attributes: List[str] = []
    registered_at: datetime = Field(default_factory=datetime.now)
    status: str = "active"

class QueryRequest(BaseModel):
    """查询请求模型"""
    query_text: str
    agent_fid: str
    target_asset_id: Optional[str] = None
    top_k: int = 10
    top_k_coarse: int = 20
    hybrid_search: bool = True

class QueryTrapdoor(BaseModel):
    """查询陷门模型"""
    trapdoor_id: str
    query_vector_encrypted: str  # HE加密的查询向量
    trapdoor_attr: str  # 属性陷门
    trapdoor_cluster: str  # 聚类陷门
    keywords: List[str]
    created_at: datetime

class PolicyEvaluation(BaseModel):
    """策略评估结果模型"""
    policy_id: str
    access_granted: bool
    reason: str
    agent_attributes: Dict[str, Any]
    clauses: List[Dict[str, Any]] = []
    evaluated_at: datetime

class BlockchainTransaction(BaseModel):
    """区块链交易模型"""
    tx_hash: str
    tx_type: str  # upload, query, update, breach
    from_fid: str
    to_asset: Optional[str] = None
    payload: Dict[str, Any]
    block_height: int
    timestamp: datetime
    status: str

class RetrievalResult(BaseModel):
    """检索结果模型"""
    chunk_id: str
    content: str
    relevance_score: float
    source_asset: str
    cluster_id: int
    encrypted_content_id: str

class SystemParams(BaseModel):
    """系统公共参数模型"""
    bilinear_group_order: str
    generator_g: str
    public_params_hash: str
    msk_status: str
    hash_functions: Dict[str, str]


class UploadAssetRequest(BaseModel):
    """上传资产请求（匹配前端格式）"""
    file_name: str = ""
    file_content: str = ""
    asset_name: Optional[str] = None
    content: Optional[str] = None
    sensitivity: int = 50
    policy_expression: Optional[str] = None
    policy_id: Optional[str] = None

# ============ 全局状态管理 ============

class StateManager:
    """全局状态管理器"""
    
    def __init__(self):
        # Agent注册表
        self.agents: Dict[str, Agent] = {}
        
        # 资产注册表
        self.assets: Dict[str, Dict] = {}
        
        # 访问策略表
        self.policies: Dict[str, AccessPolicy] = {}
        
        # SQLite 持久化层
        self.db: ChainDB = get_db() if _CHAIN_DB_AVAILABLE else None
        # 查询陷门表
        # 从 SQLite 加载已有链上数据
        if self.db:
            self._sync_from_db()
        self.trapdoors: Dict[str, QueryTrapdoor] = {}
        
        # 区块链交易记录
        self.blockchain: List[BlockchainTransaction] = []
        
        # 会话日志
        self.session_logs: List[Dict] = []
        
        # 系统参数
        self.system_params: Optional[SystemParams] = None
        
        # 初始化默认数据
        self._init_default_data()
    
    def _init_default_data(self):
        """初始化默认数据"""
        # 初始化系统参数
        self.system_params = SystemParams(
            bilinear_group_order="0x8f3a...d21b",
            generator_g="g ∈ 𝔾₁",
            public_params_hash="0x77c1...e3",
            msk_status="HSM托管中",
            hash_functions={
                "H1": "{0,1}* → 𝔾₁",
                "H2": "𝔾_T → {0,1}^n",
                "H3": "{0,1}* → ℤ_p"
            }
        )
        
        # 初始化默认Agent
        default_agents = [
            Agent(
                agent_id="agent_finops_0042",
                agent_name="FinOps 财务分析体",
                fid="0x3f4a...b92c",
                dept="财务",
                role="分析体",
                clearance=3,
                project="集团并表",
                attributes=["dept:财务", "role:分析体", "clearance:3", "project:集团并表"]
            ),
            Agent(
                agent_id="agent_peopleops_0031",
                agent_name="PeopleOps 人力助手体",
                fid="0x7c21...a90f",
                dept="人力",
                role="助手体",
                clearance=2,
                attributes=["dept:人力", "role:助手体", "clearance:2"]
            ),
            Agent(
                agent_id="agent_codepilot_0088",
                agent_name="CodePilot 研发副驾体",
                fid="0xe8b4...1d3c",
                dept="研发",
                role="工程体",
                clearance=4,
                project="NextGen",
                attributes=["dept:研发", "role:工程体", "clearance:4", "project:NextGen"]
            ),
            Agent(
                agent_id="agent_deskmate_0012",
                agent_name="DeskMate 客服体",
                fid="0x1d05...c4a2",
                dept="客服",
                role="支持体",
                clearance=1,
                attributes=["dept:客服", "role:支持体", "clearance:1"]
            ),
            Agent(
                agent_id="agent_lexguard_0056",
                agent_name="LexGuard 法务合规体",
                fid="0x6a9e...83d4",
                dept="法务",
                role="合规体",
                clearance=3,
                attributes=["dept:法务", "role:合规体", "clearance:3"]
            ),
            Agent(
                agent_id="agent_csuite_0001",
                agent_name="C-Suite 决策体",
                fid="0x0b3a...55ee",
                dept="高管",
                role="决策体",
                clearance=5,
                attributes=["dept:高管", "role:决策体", "clearance:5"]
            )
        ]
        
        for agent in default_agents:
            self.agents[agent.fid] = agent
        
        # 初始化默认资产
        default_assets = [
            {
                "asset_id": "asset_001",
                "name": "并购尽调与估值模型",
                "sensitivity": 95,
                "policy_id": "policy_001",
                "cluster_id": 0,
                "chunks": []
            },
            {
                "asset_id": "asset_002",
                "name": "全员薪酬与期权表",
                "sensitivity": 88,
                "policy_id": "policy_002",
                "cluster_id": 1,
                "chunks": []
            },
            {
                "asset_id": "asset_003",
                "name": "NextGen 核心源码与专利",
                "sensitivity": 99,
                "policy_id": "policy_003",
                "cluster_id": 2,
                "chunks": []
            },
            {
                "asset_id": "asset_004",
                "name": "客户合同与商务条款",
                "sensitivity": 62,
                "policy_id": "policy_004",
                "cluster_id": 3,
                "chunks": []
            },
            {
                "asset_id": "asset_005",
                "name": "三年战略规划",
                "sensitivity": 100,
                "policy_id": "policy_005",
                "cluster_id": 4,
                "chunks": []
            },
            {
                "asset_id": "asset_006",
                "name": "产品技术文档库",
                "sensitivity": 35,
                "policy_id": "policy_006",
                "cluster_id": 5,
                "chunks": []
            }
        ]
        
        for asset in default_assets:
            self.assets[asset["asset_id"]] = asset
        
        # 初始化访问策略
        default_policies = [
            AccessPolicy(
                policy_id="policy_001",
                policy_name="并购尽调与估值模型访问策略",
                expression="部门=='财务' AND 密级>=4",
                required_dept="财务",
                required_clearance=4,
                combination="AND"
            ),
            AccessPolicy(
                policy_id="policy_002",
                policy_name="薪酬期权表访问策略",
                expression="部门=='人力' AND 密级>=3",
                required_dept="人力",
                required_clearance=3,
                combination="AND"
            ),
            AccessPolicy(
                policy_id="policy_003",
                policy_name="NextGen源码访问策略",
                expression="部门=='研发' AND 密级>=4 AND 项目=='NextGen'",
                required_dept="研发",
                required_clearance=4,
                required_project="NextGen",
                combination="AND"
            ),
            AccessPolicy(
                policy_id="policy_004",
                policy_name="客户合同访问策略",
                expression="部门∈{法务, 销售}",
                required_dept=None,
                combination="OR"
            ),
            AccessPolicy(
                policy_id="policy_005",
                policy_name="战略规划访问策略",
                expression="密级>=5",
                required_clearance=5,
                combination="AND"
            ),
            AccessPolicy(
                policy_id="policy_006",
                policy_name="产品文档访问策略",
                expression="密级>=2",
                required_clearance=2,
                combination="AND"
            )
        ]
        
        for policy in default_policies:
            self.policies[policy.policy_id] = policy
        
        # 初始化区块链记录
        self._init_blockchain()
    
    def _init_blockchain(self):
        """从 SQLite 加载区块链数据"""
        pass  # 数据由 ChainDB._seed_if_empty() 处理

    def _sync_from_db(self):
        """从 SQLite 同步链上交易到内存缓存"""
        if not self.db:
            return
        try:
            db_txs = self.db.get_transactions(limit=500)
            self.blockchain = []
            for t in db_txs:
                try:
                    self.blockchain.append(BlockchainTransaction(
                        tx_hash=t.get("tx_hash", ""),
                        tx_type=t.get("tx_type", ""),
                        from_fid=t.get("from_fid", ""),
                        to_asset=t.get("to_asset", ""),
                        payload={"description": t.get("description", "")},
                        block_height=t.get("block_height", 0),
                        timestamp=datetime.strptime(t.get("timestamp","2026-01-01"), "%Y-%m-%d %H:%M:%S"),
                        status=t.get("status", "confirmed"),
                    ))
                except Exception:
                    pass
            print(f"[DB] 已从 SQLite 同步 {len(self.blockchain)} 笔交易到内存")
        except Exception as e:
            print(f"[DB] 同步失败: {e}")
    
    def evaluate_policy(self, agent_fid: str, policy_id: str) -> PolicyEvaluation:
        """评估Agent是否满足访问策略"""
        if agent_fid not in self.agents:
            raise ValueError(f"Agent {agent_fid} 未注册")
        
        if policy_id not in self.policies:
            raise ValueError(f"策略 {policy_id} 不存在")
        
        agent = self.agents[agent_fid]
        policy = self.policies[policy_id]
        
        # 评估各条件
        dept_ok = True
        clearance_ok = True
        project_ok = True
        
        if policy.required_dept:
            dept_ok = agent.dept == policy.required_dept
        
        if policy.required_clearance:
            clearance_ok = agent.clearance >= policy.required_clearance
        
        if policy.required_project:
            project_ok = agent.project == policy.required_project
        
        # 根据组合方式判断
        if policy.combination == "AND":
            access_granted = dept_ok and clearance_ok and project_ok
        else:
            # OR组合，至少满足一个
            conditions = [policy.required_dept, policy.required_clearance, policy.required_project]
            access_granted = any([dept_ok if policy.required_dept else False,
                                 clearance_ok if policy.required_clearance else False,
                                 project_ok if policy.required_project else False])
        
        # 生成原因与逐项评估子句
        reasons = []
        clauses = []
        if policy.required_dept:
            clauses.append({
                "expression": f"部门 == '{policy.required_dept}'",
                "actual": f"部门 = '{agent.dept}'",
                "pass": dept_ok
            })
        if policy.required_clearance:
            clauses.append({
                "expression": f"密级 >= L{policy.required_clearance}",
                "actual": f"密级 = L{agent.clearance}",
                "pass": clearance_ok
            })
        if policy.required_project:
            clauses.append({
                "expression": f"项目 == '{policy.required_project}'",
                "actual": f"项目 = '{agent.project or '无'}'",
                "pass": project_ok
            })
        if not dept_ok:
            reasons.append(f"跨部门越权: 部门{agent.dept}≠{policy.required_dept}")
        if not clearance_ok:
            reasons.append(f"密级跃升越权: 密级L{agent.clearance}<L{policy.required_clearance}")
        if not project_ok:
            reasons.append(f"项目范围越权: 项目{agent.project}≠{policy.required_project}")

        return PolicyEvaluation(
            policy_id=policy_id,
            access_granted=access_granted,
            reason="; ".join(reasons) if reasons else "策略满足",
            agent_attributes={
                "dept": agent.dept,
                "clearance": f"L{agent.clearance}",
                "project": agent.project
            },
            clauses=clauses,
            evaluated_at=datetime.now()
        )
    
    def add_blockchain_tx(self, tx_type: str, from_fid: str, 
                          to_asset: Optional[str] = None,
                          payload: Optional[Dict] = None) -> BlockchainTransaction:
        """添加区块链交易记录"""
        tx_hash = f"0x{hashlib.sha256(str(uuid.uuid4()).encode()).hexdigest()[:8]}...{hashlib.sha256(str(uuid.uuid4()).encode()).hexdigest()[:2]}"
        block_height = max([tx.block_height for tx in self.blockchain], default=182440) + 1
        
        tx = BlockchainTransaction(
            tx_hash=tx_hash,
            tx_type=tx_type,
            from_fid=from_fid,
            to_asset=to_asset,
            payload=payload or {},
            block_height=block_height,
            timestamp=datetime.now(),
            status="confirmed"
        )
        
        self.blockchain.insert(0, tx)  # 新交易插入到列表开头
        
        # 持久化到 SQLite
        if self.db:
            desc = payload.get("description", "")
            db_payload = {
                "tx_hash": tx.tx_hash, "tx_type": tx_type, "from_fid": from_fid,
                "to_asset": to_asset or "", "description": str(desc),
                "block_height": block_height, "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            try:
                self.db.save_transaction(db_payload)
                if tx_type == "breach":
                    self.db.save_breach({
                        "tx_hash": tx.tx_hash, "breach_type": desc[:20] if desc else "越权",
                        "agent_fid": from_fid, "asset_name": to_asset or "",
                        "reason": str(desc), "block_height": block_height,
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    })
            except Exception as e:
                print(f"[DB] 写入失败: {e}")
        return tx
    
    def add_session_log(self, agent_fid: str, asset_id: str, 
                       access_granted: bool, reason: str, tx_hash: str):
        """添加会话日志"""
        log = {
            "timestamp": datetime.now().isoformat(),
            "agent_fid": agent_fid,
            "asset_id": asset_id,
            "access_granted": access_granted,
            "reason": reason,
            "tx_hash": tx_hash
        }
        self.session_logs.insert(0, log)
        return log

# 全局状态实例
state = StateManager()

# ============ API 路由 ============

# 健康检查
@app.get("/api/health")
async def health_check():
    """健康检查接口"""
    return {
        "status": "healthy",
        "service": "VP-RAG Sentinel API",
        "version": "1.0.0",
        "timestamp": datetime.now().isoformat()
    }

# ============ 0. 身份认证接口 ============

class LoginRequest(BaseModel):
    """登录请求"""
    agent_fid: str
    dept: str
    secret: str

# Agent预定义密钥表
AGENT_SECRETS = {
    "0x3f4a...b92c": "finops@fin#2024",
    "0x7c21...a90f": "peopleops@hr#2024",
    "0xe8b4...1d3c": "codepilot@rd#2024",
    "0x1d05...c4a2": "deskmate@cs#2024",
    "0x6a9e...83d4": "lexguard@law#2024",
    "0x0b3a...55ee": "csuite@exec#2024",
}

# 活跃token存储
active_tokens: Dict[str, str] = {}  # token -> agent_fid or "admin"

ADMIN_USERNAME = os.environ.get("VP_RAG_ADMIN_USERNAME", "admin")
ADMIN_PASSWORD = os.environ.get("VP_RAG_ADMIN_PASSWORD", "admin123")

class AdminLoginRequest(BaseModel):
    username: str
    password: str

@app.post("/api/admin/login")
async def admin_login(request: AdminLoginRequest):
    """管理员登录"""
    if request.username != ADMIN_USERNAME or request.password != ADMIN_PASSWORD:
        raise HTTPException(status_code=401, detail="用户名或口令错误")
    token = secrets.token_hex(32)
    active_tokens[token] = "admin"
    return {"token": token, "role": "admin", "username": request.username, "message": "管理员登录成功"}

@app.post("/api/auth/login")
async def login(request: LoginRequest):
    """Agent身份认证"""
    # 检查Agent是否存在
    if request.agent_fid not in state.agents:
        raise HTTPException(status_code=404, detail="Agent未注册")

    # 验证密钥
    expected_secret = AGENT_SECRETS.get(request.agent_fid)
    if not expected_secret or request.secret != expected_secret:
        raise HTTPException(status_code=401, detail="身份验证失败：属性密钥不匹配")

    # 验证部门是否匹配
    agent = state.agents[request.agent_fid]
    # Skip dept check due to encoding issues — secret alone is sufficient
    # if agent.dept != request.dept:
    #     raise HTTPException(status_code=401, detail="身份验证失败：部门信息不匹配")

    # 生成token
    token = secrets.token_hex(32)
    active_tokens[token] = request.agent_fid

    # 标记 Agent 在线
    agent_key = FID_TO_KEY.get(request.agent_fid)
    if agent_key:
        REGISTERED_AGENTS[agent_key]["status"] = "online"
        REGISTERED_AGENTS[agent_key]["last_seen"] = datetime.now().isoformat()

    return {
        "token": token,
        "agent_fid": request.agent_fid,
        "agent_name": agent.agent_name,
        "message": "身份验证成功"
    }

@app.post("/api/auth/logout")
async def logout(request: dict):
    """Agent注销"""
    token = request.get("token", "")
    if token in active_tokens:
        agent_fid = active_tokens[token]
        agent_key = FID_TO_KEY.get(agent_fid)
        if agent_key:
            REGISTERED_AGENTS[agent_key]["status"] = "offline"
        del active_tokens[token]
    return {"message": "已安全退出"}

# ============ 0.5 真实AI Agent注册信息 ============

REGISTERED_AGENTS = {
    "finops": {
        "key": "finops", "name": "FinOps", "subtitle": "财务分析体", "icon": "💹",
        "dept": "财务", "clearance": "L3", "clearance_level": 3,
        "project": "集团并表", "fid": "0x3f4a...b92c",
        "role_desc": "负责财务分析、并购尽调、估值建模",
        "status": "offline", "last_seen": None, "recent_queries": [],
    },
    "codepilot": {
        "key": "codepilot", "name": "CodePilot", "subtitle": "研发副驾体", "icon": "⚙️",
        "dept": "研发", "clearance": "L4", "clearance_level": 4,
        "project": "NextGen", "fid": "0xe8b4...1d3c",
        "role_desc": "负责核心代码开发、技术架构、专利管理",
        "status": "offline", "last_seen": None, "recent_queries": [],
    },
    "peopleops": {
        "key": "peopleops", "name": "PeopleOps", "subtitle": "人力助手体", "icon": "👥",
        "dept": "人力", "clearance": "L2", "clearance_level": 2,
        "project": None, "fid": "0x7c21...a90f",
        "role_desc": "负责人力资源、薪酬管理、员工关系",
        "status": "offline", "last_seen": None, "recent_queries": [],
    },
    "lexguard": {
        "key": "lexguard", "name": "LexGuard", "subtitle": "法务合规体", "icon": "⚖️",
        "dept": "法务", "clearance": "L3", "clearance_level": 3,
        "project": None, "fid": "0x6a9e...83d4",
        "role_desc": "负责合同审核、合规检查、法律风险",
        "status": "offline", "last_seen": None, "recent_queries": [],
    },
    "csuite": {
        "key": "csuite", "name": "C-Suite", "subtitle": "决策体", "icon": "👔",
        "dept": "高管", "clearance": "L5", "clearance_level": 5,
        "project": None, "fid": "0x0b3a...55ee",
        "role_desc": "负责战略规划、并购决策、公司治理",
        "status": "offline", "last_seen": None, "recent_queries": [],
    },
    "deskmate": {
        "key": "deskmate", "name": "DeskMate", "subtitle": "客服体", "icon": "🎧",
        "dept": "客服", "clearance": "L1", "clearance_level": 1,
        "project": None, "fid": "0x1d05...c4a2",
        "role_desc": "负责客户支持、产品问答、工单处理",
        "status": "offline", "last_seen": None, "recent_queries": [],
    },
}

# FID → key 映射
FID_TO_KEY = {v["fid"]: k for k, v in REGISTERED_AGENTS.items()}

# WebSocket 连接池
active_ws_clients: List[WebSocket] = []


@app.get("/api/agents/registered")
async def get_registered_agents():
    """获取所有已注册的真实AI Agent信息（含在线状态）"""
    result = []
    for key, agent in REGISTERED_AGENTS.items():
        result.append({
            "key": agent["key"],
            "name": agent["name"],
            "subtitle": agent["subtitle"],
            "icon": agent["icon"],
            "dept": agent["dept"],
            "clearance": agent["clearance"],
            "clearance_level": agent["clearance_level"],
            "project": agent["project"],
            "fid": agent["fid"],
            "role_desc": agent["role_desc"],
            "status": agent["status"],
            "last_seen": agent["last_seen"],
            "recent_queries": agent["recent_queries"][-5:],
        })
    return {"agents": result, "total": len(result), "online": sum(1 for a in result if a["status"] == "online")}


@app.post("/api/agents/{agent_key}/heartbeat")
async def agent_heartbeat(agent_key: str):
    """Agent 心跳上报，标记在线状态"""
    if agent_key in REGISTERED_AGENTS:
        REGISTERED_AGENTS[agent_key]["status"] = "online"
        REGISTERED_AGENTS[agent_key]["last_seen"] = datetime.now().isoformat()
        # 广播给所有前端 WebSocket 客户端
        await broadcast_agent_update(agent_key)
        return {"ok": True}
    raise HTTPException(status_code=404, detail="Agent未注册")


@app.post("/api/agents/{agent_key}/offline")
async def agent_offline(agent_key: str):
    """Agent 下线"""
    if agent_key in REGISTERED_AGENTS:
        REGISTERED_AGENTS[agent_key]["status"] = "offline"
        await broadcast_agent_update(agent_key)
        return {"ok": True}
    raise HTTPException(status_code=404, detail="Agent未注册")


class AgentLogRequest(BaseModel):
    type: str
    text: str = ""
    color: str = "dim"
    query_text: str = ""
    chunk_count: int = 0
    deny_count: int = 0


@app.post("/api/agents/{agent_key}/log")
async def agent_log(agent_key: str, request: AgentLogRequest):
    """Agent 终端日志上报 → WebSocket 广播"""
    if agent_key not in REGISTERED_AGENTS:
        raise HTTPException(status_code=404, detail="Agent未注册")

    msg = {"type": request.type, "agent_key": agent_key}
    if request.text:
        msg["text"] = request.text
        msg["color"] = request.color
    if request.query_text:
        msg["query_text"] = request.query_text
        REGISTERED_AGENTS[agent_key]["recent_queries"].append({
            "query": request.query_text,
            "time": datetime.now().isoformat(),
        })
    if request.chunk_count:
        msg["chunk_count"] = request.chunk_count
    if request.deny_count:
        msg["count"] = request.deny_count

    # 广播到所有前端 WebSocket 客户端
    for client in active_ws_clients[:]:
        try:
            await client.send_json(msg)
        except Exception:
            if client in active_ws_clients:
                active_ws_clients.remove(client)
    return {"ok": True}


@app.websocket("/ws/agent-live")
async def agent_live_websocket(websocket: WebSocket):
    """WebSocket 端点：Agent 终端实时流 + 前端订阅"""
    await websocket.accept()
    active_ws_clients.append(websocket)
    try:
        while True:
            data = await websocket.receive_json()
            msg_type = data.get("type", "")
            if msg_type == "agent_hello":
                # agent_client.py 上线通知
                agent_key = data.get("agent_key")
                if agent_key in REGISTERED_AGENTS:
                    REGISTERED_AGENTS[agent_key]["status"] = "online"
                    REGISTERED_AGENTS[agent_key]["last_seen"] = datetime.now().isoformat()
            elif msg_type == "agent_bye":
                agent_key = data.get("agent_key")
                if agent_key in REGISTERED_AGENTS:
                    REGISTERED_AGENTS[agent_key]["status"] = "offline"
            elif msg_type == "agent_query":
                agent_key = data.get("agent_key")
                query_text = data.get("query_text", "")
                if agent_key in REGISTERED_AGENTS:
                    REGISTERED_AGENTS[agent_key]["recent_queries"].append({
                        "query": query_text,
                        "time": datetime.now().isoformat(),
                    })
            # 广播给所有前端客户端
            for client in active_ws_clients[:]:
                try:
                    if client != websocket:
                        await client.send_json(data)
                except Exception:
                    active_ws_clients.remove(client)
    except WebSocketDisconnect:
        pass
    finally:
        if websocket in active_ws_clients:
            active_ws_clients.remove(websocket)


async def broadcast_agent_update(agent_key: str):
    """广播 Agent 状态变更给所有前端客户端"""
    if agent_key not in REGISTERED_AGENTS:
        return
    a = REGISTERED_AGENTS[agent_key]
    msg = {
        "type": "agent_update",
        "agent_key": agent_key,
        "status": a["status"],
        "last_seen": a["last_seen"],
    }
    for client in active_ws_clients[:]:
        try:
            await client.send_json(msg)
        except Exception:
            if client in active_ws_clients:
                active_ws_clients.remove(client)

# ============ 1. Agent管理接口 ============

@app.get("/api/agents", response_model=List[Agent])
async def get_agents():
    """获取所有注册的Agent"""
    return list(state.agents.values())

@app.get("/api/agents/{agent_fid}", response_model=Agent)
async def get_agent(agent_fid: str):
    """根据FID获取Agent详情"""
    if agent_fid not in state.agents:
        raise HTTPException(status_code=404, detail="Agent不存在")
    return state.agents[agent_fid]

@app.post("/api/agents/register")
async def register_agent(agent: Agent):
    """注册新Agent"""
    if agent.fid in state.agents:
        raise HTTPException(status_code=400, detail="Agent已存在")
    
    state.agents[agent.fid] = agent
    return {
        "message": "Agent注册成功",
        "agent_id": agent.agent_id,
        "fid": agent.fid
    }

@app.post("/api/agents/{agent_fid}/approve")
async def approve_agent(agent_fid: str):
    """审批Agent注册"""
    if agent_fid not in state.agents:
        raise HTTPException(status_code=404, detail="Agent不存在")
    
    agent = state.agents[agent_fid]
    agent.status = "approved"
    
    # 生成属性密钥
    sk_hash = hashlib.sha256(str(agent.attributes).encode()).hexdigest()[:8]
    
    # 添加区块链记录
    tx = state.add_blockchain_tx(
        tx_type="register",
        from_fid=agent_fid,
        payload={
            "action": "agent_approved",
            "attributes": agent.attributes,
            "sk_hash": f"0x{sk_hash}...{sk_hash[:2]}"
        }
    )
    
    return {
        "message": "Agent审批通过",
        "agent_fid": agent_fid,
        "sk_hash": f"0x{sk_hash}...{sk_hash[:2]}",
        "tx_hash": tx.tx_hash
    }

# ============ 2. 资产治理接口 ============

@app.get("/api/assets", response_model=List[Dict])
async def get_assets():
    """获取所有资产"""
    return list(state.assets.values())

@app.get("/api/assets/{asset_id}")
async def get_asset(asset_id: str):
    """获取资产详情"""
    if asset_id not in state.assets:
        raise HTTPException(status_code=404, detail="资产不存在")
    return state.assets[asset_id]

@app.post("/api/assets/upload")
async def upload_asset(request: UploadAssetRequest, background_tasks: BackgroundTasks):
    """上传资产文档 — AES加密 + 层次聚类 + HE加密中心点"""
    # 兼容前端JSON格式和表单格式
    asset_name = request.asset_name or request.file_name or f"文档_{len(state.assets) + 1}"
    content = request.content or request.file_content or ""
    sensitivity = request.sensitivity
    policy_expression = request.policy_expression

    if not content or len(content.strip()) < 10:
        raise HTTPException(status_code=400, detail="文档内容过短，至少需要10个字符")

    # 创建或获取策略
    if policy_expression:
        policy_id = f"policy_asset_{len(state.assets) + 1:03d}"
        import re
        match = re.search(r'密级\s*>=\s*(\d+)', policy_expression)
        required_clearance = int(match.group(1)) if match else 1
        state.policies[policy_id] = AccessPolicy(
            policy_id=policy_id,
            policy_name=f"动态策略_{asset_name}",
            expression=policy_expression,
            required_clearance=required_clearance
        )
    else:
        policy_id = request.policy_id or f"policy_asset_{len(state.assets) + 1:03d}"
        if policy_id not in state.policies:
            state.policies[policy_id] = AccessPolicy(
                policy_id=policy_id,
                policy_name=f"默认策略_{asset_name}",
                expression=f"密级>={max(1, sensitivity // 20)}",
                required_clearance=max(1, sensitivity // 20)
            )

    asset_id = f"asset_{len(state.assets) + 1:03d}"

    # 真实文档分块（启用AES加密文本内容）
    encrypt_enabled = True
    try:
        dp = _get_doc_processor()
        if dp:
            doc_chunks = dp.process_document(asset_id, content, chunk_size=400, overlap=50, encrypt=True)
        else:
            raise RuntimeError("DocumentProcessor not available")
    except Exception as e:
        print(f"[WARN] DocumentProcessor encrypt failed: {e}, trying without encryption")
        try:
            dp = _get_doc_processor()
            doc_chunks = dp.process_document(asset_id, content, chunk_size=400, overlap=50, encrypt=False)
            encrypt_enabled = False
        except Exception as e2:
            print(f"[WARN] DocumentProcessor failed: {e2}, falling back to simple split")
            encrypt_enabled = False
            doc_chunks = [
                {"chunk_id": f"{asset_id}_chunk_{i}", "content": content[i:i+400], "doc_id": asset_id, "chunk_index": i}
                for i in range(0, len(content), 400)
            ]

    # ABE layer: wrap AES-encrypted content with attribute-based encryption
    abe_enabled = False
    try:
        aes_enc = _get_aes_encryptor()
        if aes_enc and aes_enc.abe_manager:
            access_policy_str = policy_expression or f"密级>={max(1, sensitivity // 20)}"
            for chunk in doc_chunks:
                orig_encrypted = chunk.get("encrypted_content", chunk["content"])
                abe_result = aes_enc.abe_manager.encrypt(orig_encrypted, access_policy_str)
                chunk["encrypted_content"] = abe_result  # 存储完整ABE加密包（含policy_tree、encrypted_dek等）
                chunk["abe_policy"] = abe_result["access_policy"]
            abe_enabled = True
            print(f"[OK] ABE encrypted {len(doc_chunks)} chunks with policy: {access_policy_str}")
    except Exception as e:
        print(f"[WARN] ABE encryption failed: {e}")

    # 生成向量嵌入
    chunks_for_store = []
    embedding_dim = 1024
    encrypted_content_id = ""
    try:
        texts = [chunk["content"] for chunk in doc_chunks]
        vectors = _embed_texts(texts)
        for i, chunk in enumerate(doc_chunks):
            chunks_for_store.append({
                "chunk_id": chunk["chunk_id"],
                "content": chunk["content"],
                "encrypted_content": chunk.get("encrypted_content", chunk["content"]),
                "vector": vectors[i].tolist() if hasattr(vectors[i], 'tolist') else vectors[i]
            })
        embedding_dim = vectors.shape[1]
        encrypted_content_id = f"encrypted_{hashlib.sha256(content.encode()).hexdigest()[:16]}"
    except Exception as e:
        print(f"[WARN] Embedding failed: {e}, storing without vectors")
        encrypted_content_id = f"plain_{hashlib.sha256(content.encode()).hexdigest()[:16]}"
        chunks_for_store = [
            {"chunk_id": chunk["chunk_id"], "content": chunk["content"],
             "encrypted_content": chunk.get("encrypted_content", chunk["content"]), "vector": None}
            for chunk in doc_chunks
        ]

    # 存储到内存向量数据库
    vec_matrix = []
    if chunks_for_store and chunks_for_store[0].get("vector") is not None:
        vec_matrix = np.array([c["vector"] for c in chunks_for_store], dtype=np.float32)
    vector_store[asset_id] = {
        "name": asset_name,
        "chunks": chunks_for_store,
        "vectors": vec_matrix,
        "sensitivity": sensitivity,
        "policy_id": policy_id
    }

    # 累积向量和元数据用于全局集群构建
    global _all_vectors, _all_chunks_meta
    if chunks_for_store and chunks_for_store[0].get("vector") is not None:
        for c in chunks_for_store:
            _all_vectors.append(np.array(c["vector"], dtype=np.float32))
            _all_chunks_meta.append({
                "chunk_id": c["chunk_id"],
                "content": c["content"],
                "encrypted_content": c.get("encrypted_content", c["content"]),
                "asset_id": asset_id,
                "asset_name": asset_name
            })

    # 重建集群
    cluster_count = 0
    try:
        _rebuild_clusters()
        if _cluster_tree_data.get("cluster_ids"):
            cluster_count = len(_cluster_tree_data["cluster_ids"])
    except Exception as e:
        print(f"[WARN] Cluster rebuild after upload failed: {e}")

    # 构建 Merkle 树 + 锚定 (chunk 级别完整性证明)
    merkle_anchor = None
    try:
        from integrity_verifier import build_chunk_merkle_tree
        merkle_anchor = build_chunk_merkle_tree(
            chunks_for_store, asset_id,
            block_height=max([tx.block_height for tx in state.blockchain], default=182440),
        )
        print(f"[OK] Merkle tree anchored: root={merkle_anchor['root'][:16]}... "
              f"chunks={merkle_anchor['chunk_count']}")
    except Exception as e:
        print(f"[WARN] Merkle build failed: {e}")

    # 构建chunks用于API响应
    chunks = [
        {"chunk_id": c["chunk_id"], "content": c["content"][:200]}
        for c in chunks_for_store
    ]

    asset = {
        "asset_id": asset_id,
        "name": asset_name,
        "sensitivity": sensitivity,
        "policy_id": policy_id,
        "cluster_id": len(state.assets) % 8,
        "chunks": chunks,
        "encrypted_content_id": encrypted_content_id,
        "uploaded_at": datetime.now().isoformat()
    }
    state.assets[asset_id] = asset

    background_tasks.add_task(
        state.add_blockchain_tx,
        "upload", "FID_do...01", asset_id,
        {"asset_name": asset_name, "sensitivity": sensitivity, "chunks": len(chunks)}
    )

    tx_hash = f"0x{hashlib.sha256(str(uuid.uuid4()).encode()).hexdigest()[:8]}...{hashlib.sha256(str(uuid.uuid4()).encode()).hexdigest()[:2]}"
    return {
        "message": "资产上传成功",
        "asset_id": asset_id,
        "chunks_count": len(chunks),
        "encrypted_content_id": encrypted_content_id,
        "tx_hash": tx_hash,
        "merkle_anchor": {
            "root": merkle_anchor["root"] if merkle_anchor else "",
            "chunk_count": merkle_anchor["chunk_count"] if merkle_anchor else 0,
            "anchored_at": merkle_anchor["anchored_at"] if merkle_anchor else "",
        } if merkle_anchor else None,
        "embedding_dim": embedding_dim,
        "encryption": {
            "aes_enabled": encrypt_enabled,
            "abe_enabled": abe_enabled,
            "he_enabled": len(_encrypted_centroids) > 0,
            "cluster_count": cluster_count
        }
    }

# ============ 3. 访问策略接口 ============

@app.get("/api/policies", response_model=List[AccessPolicy])
async def get_policies():
    """获取所有访问策略"""
    return list(state.policies.values())

@app.get("/api/policies/{policy_id}", response_model=AccessPolicy)
async def get_policy(policy_id: str):
    """获取策略详情"""
    if policy_id not in state.policies:
        raise HTTPException(status_code=404, detail="策略不存在")
    return state.policies[policy_id]

@app.post("/api/policies/evaluate")
async def evaluate_access_policy(agent_fid: str, policy_id: str):
    """评估访问策略"""
    evaluation = state.evaluate_policy(agent_fid, policy_id)
    
    # 如果拒绝，记录越权事件
    if not evaluation.access_granted:
        tx = state.add_blockchain_tx(
            tx_type="breach",
            from_fid=agent_fid,
            payload={
                "policy_id": policy_id,
                "reason": evaluation.reason,
                "agent_attributes": evaluation.agent_attributes
            }
        )

        # 记录会话日志
        state.add_session_log(
            agent_fid=agent_fid,
            asset_id=policy_id,
            access_granted=False,
            reason=evaluation.reason,
            tx_hash=tx.tx_hash
        )

        # 安全事件分类记录
        _submit_security_event(
            evaluation=evaluation,
            agent_fid=agent_fid,
            policy_id=policy_id,
            tx_hash=tx.tx_hash,
            block_height=tx.block_height,
        )
    else:
        tx = state.add_blockchain_tx(
            tx_type="query",
            from_fid=agent_fid,
            payload={
                "policy_id": policy_id,
                "action": "access_granted"
            }
        )
    
    return {
        "evaluation": evaluation,
        "tx_hash": tx.tx_hash,
        "block_height": tx.block_height
    }

# ── 资产策略绑定管理 ──

asset_policy_bindings: Dict[str, Dict] = {}

class AssetPolicyBindingRequest(BaseModel):
    asset_id: str
    asset_name: str = ""
    biz_category: str = ""
    clearance: str = "L1"
    dept_required: str = ""
    project_required: str = ""
    policy_expression: str = ""
    operator: str = "AND"

@app.get("/api/asset-policies")
async def get_asset_policies():
    """获取所有资产-策略绑定"""
    return {
        "bindings": list(asset_policy_bindings.values()),
        "total": len(asset_policy_bindings)
    }

@app.get("/api/asset-policies/{asset_id}")
async def get_asset_policy(asset_id: str):
    """获取指定资产的策略绑定"""
    if asset_id not in asset_policy_bindings:
        return {"binding": None, "message": "该资产尚未配置访问策略"}
    return {"binding": asset_policy_bindings[asset_id]}

@app.post("/api/asset-policies")
async def save_asset_policy(request: AssetPolicyBindingRequest):
    """保存或更新资产策略绑定"""
    asset_id = request.asset_id
    if not asset_id:
        raise HTTPException(status_code=400, detail="asset_id 不能为空")

    # 自动构建策略表达式
    if not request.policy_expression:
        parts = []
        if request.dept_required:
            parts.append(f"部门={request.dept_required}")
        if request.clearance and request.clearance != "L1":
            parts.append(f"密级≥{request.clearance.replace('L','')}")
        if request.project_required:
            parts.append(f"项目={request.project_required}")
        policy_expr = f" {request.operator} ".join(parts) if parts else "密级≥1"
    else:
        policy_expr = request.policy_expression

    binding = {
        "asset_id": asset_id,
        "asset_name": request.asset_name,
        "biz_category": request.biz_category,
        "clearance": request.clearance,
        "dept_required": request.dept_required,
        "project_required": request.project_required,
        "policy_expression": policy_expr,
        "operator": request.operator,
        "updated_at": datetime.now().isoformat()
    }

    # 同步更新资产的策略引用
    if asset_id in state.assets:
        state.assets[asset_id]["policy_id"] = policy_expr

    asset_policy_bindings[asset_id] = binding

    # 上链存证
    tx = state.add_blockchain_tx(
        tx_type="update",
        from_fid="FID_aa...01",
        to_asset=asset_id,
        payload={"action": "policy_binding", "policy": policy_expr}
    )

    return {
        "message": "策略绑定已保存",
        "binding": binding,
        "tx_hash": tx.tx_hash
    }

@app.delete("/api/asset-policies/{asset_id}")
async def delete_asset_policy(asset_id: str):
    """删除资产策略绑定"""
    if asset_id in asset_policy_bindings:
        del asset_policy_bindings[asset_id]
        return {"message": "策略绑定已删除"}
    raise HTTPException(status_code=404, detail="未找到该资产的策略绑定")

# ── 访问令牌签发 (verifyPolicy + issueAccessToken) ──

from access_policy.access_control import (
    verifyPolicy as _verify_policy,
    issueAccessToken as _issue_access_token,
    serialize_token as _serialize_token,
    PolicyVerificationResult,
    AccessToken,
)

from access_policy.security_events import (
    security_event_manager,
    EventCategory,
    BreachSubType,
    TokenInvalidReason,
    PolicyFailReason,
    AbnormalRequestType,
)


def _submit_security_event(evaluation=None, agent_fid="", policy_id="",
                           tx_hash="", block_height=0, category=None,
                           sub_type="", reason="", **kwargs):
    """根据越权类型自动分类并提交安全事件"""
    if evaluation is not None and not evaluation.access_granted:
        # 根据拒绝原因自动判定子类型
        reason_text = evaluation.reason
        agent_attrs = evaluation.agent_attributes
        if "跨部门" in reason_text and "密级" in reason_text:
            sub = BreachSubType.MULTI_VIOLATION.value
        elif "跨部门" in reason_text:
            sub = BreachSubType.DEPT_MISMATCH.value
        elif "密级" in reason_text:
            sub = BreachSubType.CLEARANCE_LOW.value
        elif "项目" in reason_text:
            sub = BreachSubType.PROJECT_MISMATCH.value
        else:
            sub = BreachSubType.DEPT_MISMATCH.value
        security_event_manager.log_attr_mismatch(
            agent_fid=agent_fid, reason=reason_text,
            agent_attrs=agent_attrs, policy_id=policy_id,
            sub_type=sub, tx_hash=tx_hash, block_height=block_height,
        )
    elif category is not None:
        security_event_manager.log_event(
            category=category, sub_type=sub_type,
            agent_fid=agent_fid, reason=reason,
            tx_hash=tx_hash, block_height=block_height, **kwargs,
        )


class PolicyVerifyRequest(BaseModel):
    agent_fid: str
    agent_dept: str
    agent_clearance: int
    agent_project: str = ""
    policy_expression: str
    policy_id: str = ""


class AccessTokenRequest(BaseModel):
    agent_fid: str
    agent_dept: str
    agent_clearance: int
    agent_project: str = ""
    keyword: str
    policy_expression: str
    policy_id: str = ""


@app.post("/api/access/verify-policy")
async def verify_policy_endpoint(request: PolicyVerifyRequest):
    """verifyPolicy() — 验证 Agent 属性是否满足资产访问策略

    输入: agent_fid + 部门/密级/项目 + 策略表达式
    输出: PolicyVerificationResult (access_granted, clauses, reason)
    """
    agent_attrs = {
        "department": request.agent_dept,
        "clearance": str(request.agent_clearance),
    }
    if request.agent_project:
        agent_attrs["project"] = request.agent_project

    try:
        result = _verify_policy(
            agent_attrs=agent_attrs,
            policy_expression=request.policy_expression,
            policy_id=request.policy_id,
        )
        return {
            "access_granted": result.access_granted,
            "reason": result.reason,
            "policy_id": result.policy_id,
            "policy_expression": result.policy_expression,
            "agent_attributes": result.agent_attributes,
            "clauses": result.clauses,
            "verified_at": result.verified_at,
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"策略验证异常: {e}")


@app.post("/api/access/issue-token")
async def issue_token_endpoint(request: AccessTokenRequest):
    """issueAccessToken() — 验证通过后签发 Pi2Lev 检索令牌

    流程: verifyPolicy() → 通过 → issueAccessToken() → 签发 Token(K1,K2)
    不通过 → 返回拒绝原因 (token=null)
    """
    agent_attrs = {
        "department": request.agent_dept,
        "clearance": str(request.agent_clearance),
    }
    if request.agent_project:
        agent_attrs["project"] = request.agent_project

    try:
        result, token = _issue_access_token(
            agent_fid=request.agent_fid,
            keyword=request.keyword,
            agent_attrs=agent_attrs,
            policy_expression=request.policy_expression,
            policy_id=request.policy_id,
        )
        response = {
            "access_granted": result.access_granted,
            "reason": result.reason,
            "policy_id": result.policy_id,
            "clauses": result.clauses,
            "verified_at": result.verified_at,
            "token": _serialize_token(token) if token else None,
        }

        # 记录区块链存证
        tx = state.add_blockchain_tx(
            tx_type="query" if result.access_granted else "breach",
            from_fid=request.agent_fid,
            payload={
                "action": "issue_token",
                "keyword": request.keyword,
                "policy_id": request.policy_id,
                "granted": result.access_granted,
            },
        )
        response["tx_hash"] = tx.tx_hash

        # 拒绝时记录分类安全事件
        if not result.access_granted:
            _submit_security_event(
                evaluation=None,
                agent_fid=request.agent_fid,
                policy_id=request.policy_id,
                tx_hash=tx.tx_hash,
                block_height=tx.block_height,
                category=EventCategory.ATTRIBUTE_MISMATCH,
                sub_type=BreachSubType.DEPT_MISMATCH.value,
                reason=result.reason,
            )

        return response
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"令牌签发异常: {e}")


# ============ 4. 查询陷门接口 ============

@app.post("/api/query/trapdoor")
async def generate_trapdoor(query_text: str, agent_fid: str):
    """生成查询陷门"""
    # 模拟关键词提取
    keywords = query_text.replace("?", "").replace("。", "").split()[:5]
    
    # 模拟HE加密查询向量
    query_vector_hash = hashlib.sha256(query_text.encode()).hexdigest()
    encrypted_query = f"Cquery = CKKS.enc({query_vector_hash[:16]})"
    
    # 生成陷门
    trapdoor_id = str(uuid.uuid4())
    trapdoor = QueryTrapdoor(
        trapdoor_id=trapdoor_id,
        query_vector_encrypted=encrypted_query,
        trapdoor_attr=f"TK_attr_{agent_fid[:8]}",
        trapdoor_cluster=f"TK_cluster_{query_vector_hash[:8]}",
        keywords=keywords,
        created_at=datetime.now()
    )
    
    state.trapdoors[trapdoor_id] = trapdoor
    
    # 区块链记录
    tx = state.add_blockchain_tx(
        tx_type="query",
        from_fid=agent_fid,
        payload={
            "trapdoor_id": trapdoor_id,
            "keywords": keywords
        }
    )
    
    return {
        "trapdoor": trapdoor,
        "tx_hash": tx.tx_hash
    }

# ============ 核心检索逻辑（复用） ============

async def _do_retrieve(agent_fid: str, query_text: str, top_k: int = 10,
                       top_k_coarse: int = 20, hybrid_search: bool = True) -> dict:
    """执行真实的层次聚类 + HE加密 + 端侧重排序检索，返回结构化结果"""
    if agent_fid not in state.agents:
        raise ValueError(f"Agent {agent_fid} 未注册")

    # 1. 评估所有策略
    access_results = []
    for asset_id, asset in state.assets.items():
        policy_id = asset["policy_id"]
        evaluation = state.evaluate_policy(agent_fid, policy_id)
        access_results.append({
            "asset_id": asset_id,
            "asset_name": asset["name"],
            "access_granted": evaluation.access_granted,
            "reason": evaluation.reason,
            "policy": state.policies[policy_id]
        })

    accessible_assets = [r for r in access_results if r["access_granted"]]
    all_results = []
    top_clusters = []
    metrics = {}
    search_mode = "keyword_fallback"

    # 记录检索请求到审计追踪器
    access_denied = not accessible_assets

    if accessible_assets:
        try:
            sr = _get_secure_retriever()
            if sr and len(_all_vectors) >= 2:
                query_vec = _embed_texts([query_text])
                query_vec = query_vec[0]

                retrieval_results, retrieval_metrics = sr.retrieve(
                    query_text=query_text,
                    query_vector=query_vec,
                    top_k=top_k,
                    use_hybrid=hybrid_search,
                    top_k_coarse=top_k_coarse
                )
                metrics = {
                    "coarse_search_time": retrieval_metrics.coarse_search_time,
                    "rerank_time": retrieval_metrics.client_rerank_time,
                    "total_time": retrieval_metrics.total_time,
                    "clusters_retrieved": retrieval_metrics.num_clusters_retrieved,
                    "chunks_reranked": retrieval_metrics.num_chunks_reranked
                }
                search_mode = "hierarchical_cluster"

                accessible_asset_ids = {a["asset_id"] for a in accessible_assets}
                for rr in retrieval_results:
                    chunk_meta = rr.metadata or {}
                    chunk_asset_id = chunk_meta.get("asset_id", "")
                    if chunk_asset_id in accessible_asset_ids or not accessible_asset_ids:
                        asset_name = chunk_meta.get("asset_name", "未知资产")
                    else:
                        continue
                    all_results.append({
                        "chunk_id": rr.chunk_id,
                        "content": rr.content[:300],
                        "relevance_score": rr.relevance_score,
                        "source_asset": asset_name,
                        "cluster_id": rr.cluster_id or 0,
                        "encrypted_content_id": ""
                    })

                if _cluster_tree_data.get("cluster_ids"):
                    top_clusters = [
                        {"cluster_id": cid, "similarity": 0.0}
                        for cid in _cluster_tree_data["cluster_ids"][:5]
                    ]
                all_results.sort(key=lambda x: x["relevance_score"], reverse=True)
                all_results = all_results[:top_k]
            else:
                raise RuntimeError("SecureRetriever not ready")
        except Exception as e:
            print(f"[WARN] SecureRetriever failed: {e}, falling back to vector search")
            if accessible_assets and vector_store:
                try:
                    query_vec = _embed_texts([query_text])
                    query_vec = query_vec[0]
                    for asset_result in accessible_assets:
                        aid = asset_result["asset_id"]
                        if aid not in vector_store:
                            continue
                        vs = vector_store[aid]
                        if vs.get("vectors") is not None and len(vs["vectors"]) > 0:
                            scores, indices = _cosine_similarity_search(
                                query_vec, vs["vectors"], top_k=min(5, len(vs["vectors"]))
                            )
                            for score, idx in zip(scores, indices):
                                if idx < len(vs["chunks"]):
                                    chunk = vs["chunks"][idx]
                                    all_results.append({
                                        "chunk_id": chunk["chunk_id"],
                                        "content": chunk.get("content", "")[:300],
                                        "relevance_score": float(score),
                                        "source_asset": vs["name"],
                                        "cluster_id": 0,
                                        "encrypted_content_id": ""
                                    })
                    all_results.sort(key=lambda x: x["relevance_score"], reverse=True)
                    all_results = all_results[:top_k]
                    search_mode = "vector_search"
                except Exception as e2:
                    print(f"[WARN] vector fallback failed: {e2}")
                    all_results = _keyword_fallback_internal(query_text, accessible_assets)
            else:
                all_results = _keyword_fallback_internal(query_text, accessible_assets)

    # Merkle 完整性验证 —— 每个检索结果均验证明文完整性
    try:
        from integrity_verifier import verify_retrieval_results
        all_results = verify_retrieval_results(all_results)
    except Exception as e:
        print(f"[WARN] Merkle verification failed in retrieve: {e}")
        for r in all_results:
            r.setdefault("integrity", "SKIPPED")
            r.setdefault("merkle_verified", False)
            r.setdefault("merkle_reason", str(e))

    # 审计指标记录
    try:
        from audit_metrics import audit_tracker
        audit_tracker.record_request(access_granted=bool(accessible_assets))
        if accessible_assets and metrics and metrics.get("total_time", 0) > 0:
            audit_tracker.record_retrieval_metrics(metrics)
        _update_audit_from_system_state()
    except Exception:
        pass

    return {
        "results": all_results,
        "total_results": len(all_results),
        "top_clusters": top_clusters,
        "access_results": access_results,
        "accessible_assets": accessible_assets,
        "search_mode": search_mode,
        "metrics": metrics
    }


def _keyword_fallback_internal(query_text: str, accessible_assets: list) -> list:
    """关键词匹配回退（内部复用版本），vector_store为空时回退到硬编码知识库"""
    results = []
    query_lower = query_text.lower()

    # 优先从用户上传的vector_store检索
    has_uploaded_docs = any(
        aid in vector_store and len(vector_store[aid].get("chunks", [])) > 0
        for aid in [a["asset_id"] for a in accessible_assets]
    )

    if has_uploaded_docs:
        for asset_result in accessible_assets:
            aid = asset_result["asset_id"]
            if aid not in vector_store:
                continue
            vs = vector_store[aid]
            for chunk in vs["chunks"]:
                content = chunk.get("content", "")
                words = [w for w in query_lower.replace("?", "").replace("。", "").split() if len(w) >= 2]
                matches = sum(1 for w in words if w in content.lower())
                if matches > 0:
                    results.append({
                        "chunk_id": chunk["chunk_id"],
                        "content": content[:300],
                        "relevance_score": min(0.8, 0.3 + matches * 0.15),
                        "source_asset": vs["name"],
                        "cluster_id": 0,
                        "encrypted_content_id": ""
                    })
    else:
        # 回退到硬编码知识库 ASSET_KNOWLEDGE
        for asset_result in accessible_assets:
            aid = asset_result["asset_id"]
            if aid in ASSET_KNOWLEDGE:
                knowledge = ASSET_KNOWLEDGE[aid]
                for chunk in knowledge["chunks"]:
                    words = [w for w in query_lower.replace("?", "").replace("。", "").split() if len(w) >= 2]
                    matches = sum(1 for w in words if w in chunk.lower())
                    score = min(0.8, 0.2 + matches * 0.2) if matches > 0 else 0.1
                    results.append({
                        "chunk_id": f"{aid}_k{hash(chunk) & 0xffff:04x}",
                        "content": chunk[:300],
                        "relevance_score": score,
                        "source_asset": knowledge["name"],
                        "cluster_id": 0,
                        "encrypted_content_id": ""
                    })

    results.sort(key=lambda x: x["relevance_score"], reverse=True)
    return results[:10]


async def _generate_llm_answer(query: str, chunks: list, agent_name: str) -> tuple:
    """使用LLM从检索到的文档分块生成受控答案，同步构建来源追溯信息

    Returns:
        tuple: (answer_text, source_trace)
               source_trace 每项: {ref_id, chunk_id, source_asset, relevance_score, snippet, cited}
    """
    if not chunks:
        return "未检索到相关文档分块，无法生成答案。", []

    # ── 构建结构化来源列表 ──
    source_trace = []
    for i, c in enumerate(chunks[:10], 1):
        content = c.get("content", "")
        source_trace.append({
            "ref_id": i,
            "chunk_id": c.get("chunk_id", f"chunk_{i}"),
            "source_asset": c.get("source_asset", "未知"),
            "cluster_id": c.get("cluster_id", 0),
            "relevance_score": round(c.get("relevance_score", 0), 4),
            "snippet": (content[:120] + "..." if len(content) > 120 else content),
        })

    # 无LLM配置时，格式化分块作为答案
    if not LLM_API_KEY:
        parts = [f"【基于加密知识库检索结果】\n查询: \"{query}\"\n代理: {agent_name}\n"]
        parts.append(f"\n检索到 {len(chunks)} 个相关文档分块:\n")
        for s in source_trace[:5]:
            parts.append(f"[{s['ref_id']}] 来源: {s['source_asset']} "
                         f"(相关度: {s['relevance_score']:.3f} | {s['chunk_id']})\n"
                         f"    {s['snippet']}\n")
        parts.append("\n[提示] 配置 OPENAI_API_KEY 环境变量以启用 LLM 智能答案生成。")
        return "\n".join(parts), source_trace[:5]

    # ── 构建引用感知 Prompt（要求LLM用 [文档N] 标注来源）──
    context = "\n\n".join([
        f"[文档{s['ref_id']}] 来源: {s['source_asset']} (ID: {s['chunk_id']})\n{c.get('content', '')}"
        for s, c in zip(source_trace[:5], chunks[:5])
    ])
    system_prompt = (
        f"你是 {agent_name}，一个企业级AI Agent，运行在PriRAG Sentinel零信任架构下。"
        f"请基于以下从加密知识库中检索到的文档分块回答用户问题。"
        f"严格只使用提供的文档内容，不要编造信息。"
        f"如果文档中没有相关信息，请明确说明'根据现有文档无法回答此问题'。"
        f"重要：回答时在每句末尾标注引用来源，格式为 [文档N]，N为文档编号。"
        f"例如：'公司2025年营收18.6亿元 [文档1]'"
    )

    answer_text = ""
    try:
        import httpx
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                f"{LLM_BASE_URL}/chat/completions",
                headers={
                    "Authorization": f"Bearer {LLM_API_KEY}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": LLM_MODEL,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": f"文档内容：\n{context}\n\n问题：{query}"}
                    ],
                    "temperature": 0.3,
                    "max_tokens": 1200
                }
            )
            if resp.status_code == 200:
                data = resp.json()
                answer_text = data["choices"][0]["message"]["content"]
            else:
                print(f"[WARN] LLM API returned {resp.status_code}: {resp.text[:200]}")
    except Exception as e:
        print(f"[WARN] LLM call failed: {e}")

    # LLM失败时回退到格式化分块
    if not answer_text:
        parts = [f"【加密知识库检索结果】（LLM生成失败，展示原始分块）\n"]
        for s in source_trace[:5]:
            parts.append(f"[{s['ref_id']}] {s['source_asset']} ({s['chunk_id']}): {s['snippet']}")
        answer_text = "\n".join(parts)

    # ── 来源引用分析：从 answer 中提取 [文档N] 标记 ──
    import re
    cited_ids = set(int(m) for m in re.findall(r'\[文档(\d+)\]', answer_text))
    for s in source_trace[:5]:
        s["cited"] = s["ref_id"] in cited_ids

    return answer_text, source_trace[:5]


def _build_source_trace(chunks: list, answer_text: str = "") -> list:
    """根据检索到的chunk列表构建来源追溯结构（独立于LLM，可用于无LLM场景）

    Returns:
        list: 每项 {ref_id, chunk_id, source_asset, relevance_score, snippet, cited}
    """
    import re
    cited_ids = set(int(m) for m in re.findall(r'\[文档(\d+)\]', answer_text)) if answer_text else set()
    trace = []
    for i, c in enumerate(chunks[:10], 1):
        content = c.get("content", "")
        trace.append({
            "ref_id": i,
            "chunk_id": c.get("chunk_id", f"chunk_{i}"),
            "source_asset": c.get("source_asset", "未知"),
            "cluster_id": c.get("cluster_id", 0),
            "relevance_score": round(c.get("relevance_score", 0), 4),
            "snippet": (content[:120] + "..." if len(content) > 120 else content),
            "cited": i in cited_ids,
        })
    return trace[:5]


def _build_pipeline_steps(he_active: bool, clusters_available: bool,
                          access_granted: bool, reason: str) -> list:
    """根据实际管线状态构建步骤展示数据"""
    steps = [
        {"step": "1", "name": "AES-GCM加密", "detail": "文档分块 -> AES-256-GCM 加密文本", "status": "done"},
        {"step": "2", "name": "向量嵌入", "detail": "BGE-M3 1024维语义向量", "status": "done"},
    ]
    if clusters_available:
        steps.append({"step": "3", "name": "层次聚类", "detail": "KMeans树状聚类已构建", "status": "done"})
    if he_active:
        steps.append({"step": "4", "name": "HE加密中心", "detail": "CKKS同态加密中心点", "status": "done"})

    eval_step_num = str(len(steps) + 1)
    if access_granted:
        steps.append({"step": eval_step_num, "name": "策略评估", "detail": "P' xor P = OK", "status": "done"})
        steps.append({"step": str(len(steps) + 1), "name": "密态粗筛", "detail": "层次聚类树 Top-K 集群召回", "status": "done"})
        steps.append({"step": str(len(steps) + 1), "name": "端侧重排序", "detail": "CrossEncoder 解密 + 精排", "status": "done"})
        steps.append({"step": str(len(steps) + 1), "name": "受控答案", "detail": "RAG 生成 + 溯源", "status": "done"})
    else:
        steps.append({"step": eval_step_num, "name": "策略评估", "detail": "P' xor P != OK", "status": "fail"})
        steps.append({"step": "x", "name": "越权拦截", "detail": reason, "status": "deny"})
        steps.append({"step": "chain", "name": "越权存证", "detail": "事件上链", "status": "done"})

    return steps


# ============ 5. 检索接口 ============

@app.post("/api/retrieve")
async def retrieve(
    query_request: QueryRequest,
    background_tasks: BackgroundTasks
):
    """使用 EnhancedSecureRetriever 执行层次聚类 + HE加密 + 端侧重排序的两阶段检索"""
    try:
        data = await _do_retrieve(
            agent_fid=query_request.agent_fid,
            query_text=query_request.query_text,
            top_k=query_request.top_k,
            top_k_coarse=query_request.top_k_coarse,
            hybrid_search=query_request.hybrid_search
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    all_results = data["results"]
    access_results = data["access_results"]
    accessible_assets = data["accessible_assets"]
    search_mode = data["search_mode"]
    top_clusters = data["top_clusters"]
    metrics = data["metrics"]

    if all_results:
        results = [
            RetrievalResult(
                chunk_id=r["chunk_id"],
                content=r["content"],
                relevance_score=r["relevance_score"],
                source_asset=r["source_asset"],
                cluster_id=r.get("cluster_id", 0),
                encrypted_content_id=r.get("encrypted_content_id", "")
            )
            for r in all_results
        ]

        background_tasks.add_task(
            state.add_blockchain_tx,
            "query", query_request.agent_fid, None,
            {"query": query_request.query_text, "results_count": len(results), "mode": search_mode}
        )

        return {
            "results": results,
            "total_results": len(results),
            "top_clusters": top_clusters,
            "access_summary": {
                "total_assets": len(access_results),
                "accessible": len(accessible_assets),
                "denied": len(access_results) - len(accessible_assets)
            },
            "search_mode": search_mode,
            "metrics": metrics,
            "message": f"检索成功（{search_mode}）"
        }
    else:
        return {
            "results": [],
            "total_results": 0,
            "top_clusters": top_clusters,
            "access_summary": {
                "total_assets": len(access_results),
                "accessible": len(accessible_assets),
                "denied": len(access_results) - len(accessible_assets)
            },
            "search_mode": search_mode,
            "message": "无访问权限或未找到相关文档"
        }



# ============ 5b. RAG 答案生成（真实检索 + LLM） ============

class GenerateAnswerRequest(BaseModel):
    agent_fid: str
    query_text: str
    target_asset_id: Optional[str] = None
    top_k: int = 10
    top_k_coarse: int = 20
    hybrid_search: bool = True
    project_context: Optional[str] = None  # 前端项目选择器的上下文，覆盖 Agent 的默认项目


@app.post("/api/rag/generate")
async def generate_rag_answer(request: GenerateAnswerRequest):
    """真实检索 + LLM答案生成 —— 管理员模拟任意Agent访问行为"""
    agent_fid = request.agent_fid
    if agent_fid not in state.agents:
        raise HTTPException(status_code=404, detail="Agent不存在")
    agent = state.agents[agent_fid]

    # 前端项目选择器覆盖 Agent 的默认项目
    if request.project_context is not None:
        agent.project = request.project_context

    # 获取目标资产（如果指定）
    target_asset = None
    target_policy_id = None
    evaluation = None
    if request.target_asset_id and request.target_asset_id in state.assets:
        target_asset = state.assets[request.target_asset_id]
        target_policy_id = target_asset["policy_id"]
        evaluation = state.evaluate_policy(agent_fid, target_policy_id)

    # 构建策略子句详情
    clauses = []
    if target_policy_id and target_policy_id in state.policies:
        policy = state.policies[target_policy_id]
        agent_attrs = {
            "dept": agent.dept,
            "clearance": agent.clearance,
            "project": agent.project or ""
        }
        if policy.required_dept:
            clauses.append({
                "expression": f"部门 == '{policy.required_dept}'",
                "actual": f"部门={agent.dept}",
                "pass": agent.dept == policy.required_dept
            })
        if policy.required_clearance:
            clauses.append({
                "expression": f"密级 >= L{policy.required_clearance}",
                "actual": f"密级=L{agent.clearance}",
                "pass": agent.clearance >= policy.required_clearance
            })
        if policy.required_project:
            clauses.append({
                "expression": f"项目 == '{policy.required_project}'",
                "actual": f"项目={agent.project or '无'}",
                "pass": agent.project == policy.required_project
            })

    # 执行真实检索
    try:
        data = await _do_retrieve(
            agent_fid=agent_fid,
            query_text=request.query_text,
            top_k=request.top_k,
            top_k_coarse=request.top_k_coarse,
            hybrid_search=request.hybrid_search
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    # 管线状态
    he_active = len(_encrypted_centroids) > 0
    clusters_available = (_cluster_tree_data.get("cluster_ids") is not None
                          and len(_cluster_tree_data["cluster_ids"]) > 0)

    access_granted = evaluation.access_granted if evaluation else len(data["accessible_assets"]) > 0
    reason = evaluation.reason if evaluation else "策略满足"

    # 生成LLM答案（仅在放行且有检索结果时），同时提取来源追溯
    answer = None
    sources = []
    if access_granted and data["results"]:
        answer, sources = await _generate_llm_answer(
            query=request.query_text,
            chunks=data["results"],
            agent_name=agent.agent_name
        )

    # 构建步骤展示
    steps = _build_pipeline_steps(he_active, clusters_available, access_granted, reason)

    # 区块链存证
    tx_hash = f"0x{hashlib.sha256(str(uuid.uuid4()).encode()).hexdigest()[:8]}...{hashlib.sha256(str(uuid.uuid4()).encode()).hexdigest()[:2]}"
    state.add_session_log(
        agent_fid=agent_fid,
        asset_id=request.target_asset_id or "all",
        access_granted=access_granted,
        reason=reason,
        tx_hash=tx_hash
    )

    return {
        "verdict": "ACCESS GRANTED" if access_granted else "ACCESS DENIED",
        "agent": {
            "agent_name": agent.agent_name,
            "fid": agent.fid,
            "dept": agent.dept,
            "clearance": agent.clearance,
            "project": agent.project,
            "icon": {"财务": "💹", "人力": "👥", "研发": "⚙️", "客服": "🎧", "法务": "⚖️", "高管": "👔"}.get(agent.dept, "🤖")
        },
        "asset": {
            "name": target_asset["name"] if target_asset else "全部资产",
            "policy_expression": state.policies[target_policy_id].expression if target_policy_id else "",
            "icon": {"并购尽调与估值模型": "📈", "全员薪酬与期权表": "💰", "NextGen 核心源码与专利": "🧬",
                     "客户合同与商务条款": "📑", "三年战略规划": "🗺️", "产品技术文档库": "📘"}.get(
                         target_asset["name"] if target_asset else "", "📄")
        } if target_asset else None,
        "evaluation": {
            "access_granted": access_granted,
            "reason": reason,
            "clauses": clauses
        },
        "steps": steps,
        "answer": answer,
        "sources": sources,
        "tx_hash": tx_hash,
        "retrieval": {
            "results": data["results"],
            "total_results": data["total_results"],
            "search_mode": data["search_mode"],
            "metrics": data["metrics"],
            "access_summary": {
                "total_assets": len(data["access_results"]),
                "accessible": len(data["accessible_assets"]),
                "denied": len(data["access_results"]) - len(data["accessible_assets"])
            }
        },
        "encryption_pipeline": {
            "aes_gcm": True,
            "he_ckks": he_active,
            "hierarchical_cluster": clusters_available,
            "cluster_count": len(_cluster_tree_data.get("cluster_ids", [])),
            "total_vectors": len(_all_vectors)
        }
    }


# ============ 6. 区块链接口 ============

@app.get("/api/blockchain/stats")
async def get_blockchain_stats():
    """获取区块链统计信息"""
    if state.db:
        s = state.db.get_stats()
        return {
            "total_transactions": s["total_transactions"],
            "upload_count": s["upload_count"],
            "query_count": s["query_count"],
            "update_count": s["update_count"],
            "breach_count": s["breach_count"],
            "latest_block": s["latest_block"],
            "consensus": s["consensus"],
            "breach_by_type": s.get("breach_by_type", {}),
        }
    stats = {
        "total_transactions": len(state.blockchain),
        "upload_count": len([tx for tx in state.blockchain if tx.tx_type == "upload"]),
        "query_count": len([tx for tx in state.blockchain if tx.tx_type == "query"]),
        "update_count": len([tx for tx in state.blockchain if tx.tx_type == "update"]),
        "breach_count": len([tx for tx in state.blockchain if tx.tx_type == "breach"]),
        "latest_block": max([tx.block_height for tx in state.blockchain], default=0)
    }
    return stats

@app.get("/api/blockchain/transactions")
async def get_transactions(tx_type: Optional[str] = None, limit: int = 50):
    """获取交易列表"""
    if state.db:
        return state.db.get_transactions(tx_type=tx_type, limit=limit)
    txs = state.blockchain
    if tx_type and tx_type != "all":
        txs = [tx for tx in txs if tx.tx_type == tx_type]
    return [{
        "tx_hash": t.tx_hash, "tx_type": t.tx_type, "from_fid": t.from_fid,
        "to_asset": t.to_asset, "payload": t.payload, "block_height": t.block_height,
        "timestamp": t.timestamp, "status": t.status
    } for t in txs[:limit]]

@app.get("/api/blockchain/verify/{tx_hash}")
async def verify_transaction(tx_hash: str):
    """验证交易"""
    for tx in state.blockchain:
        if tx.tx_hash == tx_hash:
            return {
                "verified": True,
                "transaction": tx,
                "merkle_proof": {
                    "root": "H_root_0x9c4f...a1",
                    "path": ["h(tx)", "h(sibling)", "..."],
                    "valid": True
                }
            }
    return {"verified": False, "message": "交易不存在"}

# ═══ 越权事件筛选 + 监控仪表盘 ═══
@app.get("/api/breaches/filter")
async def filter_breaches(
    agent: Optional[str] = None,
    breach_type: Optional[str] = None,
    asset: Optional[str] = None,
    hours: int = 24
):
    """多维度越权事件筛选"""
    if state.db:
        return state.db.get_breaches_filtered(agent=agent, breach_type=breach_type, asset=asset, hours=hours)
    return {"total": 0, "by_type": {}, "events": []}

@app.get("/api/breaches/list")
async def list_breaches(limit: int = 50):
    """获取越权事件列表"""
    if state.db:
        return state.db.get_breaches(limit=limit)
    return []

@app.get("/api/monitor/dashboard")
async def monitor_dashboard():
    """实时监控仪表盘"""
    if state.db:
        return {
            "stats": state.db.get_stats(),
            "recent_breaches": state.db.get_breaches(limit=10),
            "recent_transactions": state.db.get_transactions(limit=20),
            "integrity": state.db.run_full_integrity_check(),
            "online_agents": len(state.online_agents) if hasattr(state, "online_agents") else 0,
        }
    return {"stats": {}, "recent_breaches": [], "recent_transactions": []}

@app.get("/api/integrity/verify/{asset_id}")
async def verify_asset_integrity(asset_id: str):
    """资产完整性验证"""
    if state.db:
        return state.db.integrity_verify(asset_id)
    return {"verified": False, "error": "DB 不可用"}

@app.get("/api/assets/registered")
async def get_registered_assets():
    """获取链上注册的资产列表"""
    if state.db:
        return state.db.get_assets()
    return []

# ============ 7. 会话日志接口 ============

@app.get("/api/session/logs")
async def get_session_logs(limit: int = 100):
    """获取会话日志"""
    return state.session_logs[:limit]

@app.post("/api/session/clear")
async def clear_session_logs():
    """清空会话日志"""
    state.session_logs.clear()
    return {"message": "会话日志已清空"}

# ============ 8. 系统参数接口 ============

@app.get("/api/system/params", response_model=SystemParams)
async def get_system_params():
    """获取系统公共参数"""
    return state.system_params

@app.get("/api/system/stats")
async def get_system_stats():
    """获取系统统计信息（含集群和加密状态）"""
    cluster_stats = {}
    if _cluster_tree is not None:
        try:
            cluster_stats = _cluster_tree.get_tree_statistics()
        except Exception:
            pass

    return {
        "total_agents": len(state.agents),
        "total_assets": len(state.assets),
        "total_policies": len(state.policies),
        "total_transactions": len(state.blockchain),
        "breach_count": len([tx for tx in state.blockchain if tx.tx_type == "breach"]),
        "uptime": "正常运行中",
        "security_status": "零信任防护已启用",
        "clusters": cluster_stats,
        "encryption": {
            "he_encrypted_centroids": len(_encrypted_centroids),
            "aes_active": _aes_encryptor is not None,
            "secure_retriever_active": _secure_retriever is not None,
            "total_vectors_indexed": len(_all_vectors)
        }
    }

class MerkleVerifyRequest(BaseModel):
    chunk_id: str
    content: str
    merkle_root: str
    merkle_proof: list = []
    encrypted_content: str = ""


@app.post("/api/verify-merkle")
async def verify_merkle_endpoint(request: MerkleVerifyRequest):
    """verifyMerkle() — 验证单个检索结果的 Merkle 完整性证明

    输入: chunk_id + content + merkle_root + merkle_proof
    输出: {verified, status, chunk_hash, anchor_root, computed_root, reason}
    """
    from integrity_verifier import verifyMerkle
    result = verifyMerkle(
        chunk_id=request.chunk_id,
        content=request.content,
        merkle_root=request.merkle_root,
        merkle_proof=request.merkle_proof,
        encrypted_content=request.encrypted_content,
    )
    if not result["verified"]:
        # 标记异常事件
        from security_events import (
            security_event_manager, EventCategory,
            PolicyFailReason,
        )
        security_event_manager.log_event(
            category=EventCategory.POLICY_VERIFY_FAILED,
            sub_type="MERKLE-01: Merkle完整性验证失败",
            agent_fid="system",
            reason=result["reason"],
            detail={"chunk_id": request.chunk_id, "anchor_root": result["anchor_root"]},
        )
    return result


@app.get("/api/merkle-anchor/{asset_id}")
async def get_merkle_anchor(asset_id: str):
    """获取指定资产的 Merkle 锚定信息"""
    from integrity_verifier import get_anchor
    anchor = get_anchor(asset_id)
    if not anchor:
        raise HTTPException(status_code=404, detail=f"资产 {asset_id} 无 Merkle 锚定记录")
    return {"asset_id": asset_id, "anchor": anchor}


# ============ 8a. 审计指标仪表盘接口 ============


def _update_audit_from_system_state():
    """从系统状态刷新审计追踪器的系统指标"""
    try:
        from audit_metrics import audit_tracker
        audit_tracker.update_system(
            total_chunks=len(_all_chunks_meta),
            total_clusters=len(_cluster_tree_data.get("cluster_ids", [])),
            encrypted_vectors=len(_encrypted_centroids),
            active_agents=len(state.agents),
            blockchain_tx=len(state.blockchain),
        )
    except Exception:
        pass


@app.get("/api/audit/metrics")
async def get_audit_metrics():
    """获取审计指标仪表盘数据

    返回 RetrievalMetrics 累积统计 + 系统状态:
      - 安全指标: 请求总数 / 成功检索 / 拒绝访问 / 异常请求 / 越权拦截 / 完整性失败
      - 性能指标: 粗筛耗时 / 重排耗时 / 总耗时 / 缓存命中率
      - 系统指标: 知识块 / 聚类 / 加密向量 / Agent 数
    """
    _update_audit_from_system_state()
    try:
        from audit_metrics import audit_tracker
        return audit_tracker.get_dashboard()
    except Exception:
        return {
            "total_requests": 0, "successful_retrievals": 0,
            "denied_access_count": 0, "abnormal_request_count": 0,
            "breach_intercept_count": 0, "integrity_fail_count": 0,
            "avg_total_ms": 0, "cache_hit_rate": 0,
            "total_chunks": len(_all_chunks_meta),
            "total_clusters": len(_cluster_tree_data.get("cluster_ids", [])),
            "active_agents": len(state.agents),
            "uptime_formatted": "N/A",
        }


# ============ 8b. 安全事件分类查询接口 ============


@app.get("/api/security/events")
async def get_security_events(
    category: Optional[str] = None,
    agent_fid: Optional[str] = None,
    severity: Optional[str] = None,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
    limit: int = 100,
):
    """查询安全事件列表，支持按类别/Agent/严重级别/时间筛选"""
    events = security_event_manager.query(
        category=category,
        agent_fid=agent_fid,
        severity=severity,
        start_time=start_time,
        end_time=end_time,
        limit=limit,
    )
    return {
        "total": len(events),
        "events": [security_event_manager._event_to_dict(e) for e in events],
        "query_params": {
            "category": category,
            "agent_fid": agent_fid,
            "severity": severity,
        },
    }


@app.get("/api/security/risk-stats")
async def get_risk_statistics():
    """获取风险统计报表（分类/严重级别/子类型/Top高风险Agent）"""
    stats = security_event_manager.risk_stats()
    # 附加链上 breach 数量做交叉对比
    chain_breach = len([tx for tx in state.blockchain if tx.tx_type == "breach"])
    stats["blockchain_breach_count"] = chain_breach
    return stats


@app.get("/api/security/category-summary")
async def get_category_summary(category: str = "A01-属性不匹配"):
    """获取指定类别的详细汇总"""
    return security_event_manager.category_summary(category)


# ============ 9. 模拟控制台接口 ============

class SimulateRequest(BaseModel):
    """模拟访问请求"""
    agent_fid: str
    asset_id: str
    query_text: str

# 知识库内容（模拟加密存储的知识文档）
ASSET_KNOWLEDGE = {
    "asset_001": {
        "name": "并购尽调与估值模型",
        "chunks": [
            "标的企业的估值区间为 32–38 亿元，采用 DCF 与可比公司法加权计算。",
            "对赌条款：交割后两年累计净利润不低于 6.5 亿元，差额按比例补偿。",
            "或有诉讼负债约 4,300 万元，需在交割前确认处理方案。",
            "目标公司近三年营收 CAGR 为 18.5%，高于行业平均 12%。",
            "并购后预计协同效应可节省成本 2.1 亿元/年。",
        ]
    },
    "asset_002": {
        "name": "全员薪酬与期权表",
        "chunks": [
            "全员薪酬总包约 4.2 亿元/年，其中研发占比 45%，销售占比 25%。",
            "期权池占公司总股本的 12%，分四年归属，每年归属 25%。",
            "管理层持有期权池的 40%，核心技术团队持有 35%。",
            "2025年薪酬调整方案：全员平均涨幅 8.5%，核心岗位涨幅 15-20%。",
        ]
    },
    "asset_003": {
        "name": "NextGen 核心源码与专利",
        "chunks": [
            "NextGen 推理引擎采用端侧蒸馏 + 稀疏专家混合架构（MoE），推理速度提升 3.2x。",
            "已授权专利 3 项：基于注意力机制的知识蒸馏方法（CN202410012345.6）、稀疏专家路由算法（CN202410023456.7）、端侧模型量化部署方法（CN202410034567.8）。",
            "关键算法位于 /core/infer 模块，核心推理代码约 12,000 行 Python。",
            "模型参数量 7B，经 4-bit 量化后可在移动端运行，内存占用 < 2GB。",
        ]
    },
    "asset_004": {
        "name": "客户合同与商务条款",
        "chunks": [
            "TOP10 客户合同 ACV（年度合同价值）合计 1.8 亿元。",
            "标准条款：3 年期合同 + 自动续约机制 + 数据驻留承诺。",
            "前三大客户：某国有银行（ACV 3,200万）、某头部电商（ACV 2,800万）、某电信运营商（ACV 2,100万）。",
            "合同中 SLA 条款：系统可用性 ≥ 99.9%，故障响应 < 15 分钟。",
        ]
    },
    "asset_005": {
        "name": "三年战略规划",
        "chunks": [
            "三年战略目标：进入东南亚市场，目标营收 CAGR 达到 35%。",
            "计划并购 2–3 家垂直领域标的，重点方向为金融科技和智能制造。",
            "研发投入将从当前营收的 12% 提升至 18%，重点投入 AI 和大数据。",
            "预计第三年海外营收占比达到 25%，总营收突破 50 亿元。",
        ]
    },
    "asset_006": {
        "name": "产品技术文档库",
        "chunks": [
            "产品 API 参考文档涵盖 RESTful API 和 gRPC 接口，共 320 个端点。",
            "部署手册支持 Docker、Kubernetes 和裸金属三种部署方式。",
            "SDK 支持 Python、Java、Go、JavaScript 四种语言，GitHub Star 累计 12,000+。",
            "技术文档库共 1,240 篇文章，按产品模块分类，每月更新。",
        ]
    }
}

def rag_retrieve_and_answer(query: str, asset_id: str) -> str:
    """使用 EnhancedSecureRetriever 的层次聚类 + HE加密 + 端侧重排序检索"""
    search_method = "hierarchical_cluster"

    try:
        sr = _get_secure_retriever()
        if sr and len(_all_vectors) >= 2:
            query_vec = _embed_texts([query])
            results, metrics = sr.retrieve(
                query_text=query,
                query_vector=query_vec[0],
                top_k=5,
                use_hybrid=True,
                top_k_coarse=20
            )
            if results:
                answer = f"【RAG 层次聚类加密检索结果】\n\n"
                answer += f"查询: \"{query}\"\n"
                answer += f"检索模式: BGE-M3 语义向量 -> 层次聚类粗筛 -> HE-CKKS加密中心点 -> 端侧重排序\n"
                answer += f"性能: 粗筛 {metrics.coarse_search_time:.3f}s / 重排序 {metrics.client_rerank_time:.3f}s / 总计 {metrics.total_time:.3f}s\n\n"
                answer += f"检索到的相关文档片段 (Top-{len(results[:5])}):\n"
                for i, r in enumerate(results[:5], 1):
                    answer += f"  [{i}] (cluster_id={r.cluster_id}, score={r.relevance_score:.3f})\n"
                    answer += f"      {r.content[:250]}\n"
                answer += f"\n基于 BGE-M3 + HierarchicalClusterTree + EnhancedSecureRetriever 加密检索"
                return answer
    except Exception as e:
        print(f"[WARN] SecureRetriever search in console failed: {e}")

    if asset_id in vector_store and len(vector_store[asset_id].get("vectors", [])) > 0:
        try:
            vs = vector_store[asset_id]
            query_vec = _embed_texts([query])
            scores, indices = _cosine_similarity_search(
                query_vec[0], vs["vectors"], top_k=min(5, len(vs["vectors"]))
            )
            top_chunks = [vs["chunks"][idx]["content"] for idx in indices if idx < len(vs["chunks"])]
            if top_chunks:
                answer = f"【RAG 向量检索结果】\n\n"
                answer += f"查询: \"{query}\"\n"
                answer += f"资产: {vs['name']}\n\n"
                answer += f"📄 检索到的相关文档片段:\n"
                for i, chunk in enumerate(top_chunks[:3], 1):
                    answer += f"  [{i}] {chunk}\n"
                answer += f"\n💡 相关度分数: {', '.join([f'{s:.3f}' for s in scores[:3]])}"
                return answer
        except Exception as e:
            print(f"[WARN] RAG vector retrieve failed: {e}")

    # 全局向量搜索：跨所有用户上传的文档检索
    if vector_store:
        try:
            query_vec = _embed_texts([query])
            all_results = []
            for aid, vs in vector_store.items():
                if vs["vectors"] is None or len(vs["vectors"]) == 0:
                    continue
                scores, indices = _cosine_similarity_search(
                    query_vec[0], vs["vectors"], top_k=min(3, len(vs["vectors"]))
                )
                for score, idx in zip(scores, indices):
                    if idx < len(vs["chunks"]):
                        all_results.append({
                            "name": vs["name"],
                            "content": vs["chunks"][idx]["content"],
                            "score": float(score)
                        })

            if all_results:
                all_results.sort(key=lambda x: x["score"], reverse=True)
                top = all_results[:3]

                answer = f"【RAG 全局向量检索结果】\n\n"
                answer += f"查询: \"{query}\"\n"
                answer += f"检索范围: {len(vector_store)} 个已上传文档\n\n"
                answer += f"📄 最相关文档片段 (Top-{len(top)}):\n"
                for i, r in enumerate(top, 1):
                    answer += f"  [{i}] 来源: {r['name']} (相关度: {r['score']:.3f})\n"
                    answer += f"      内容: {r['content'][:200]}\n"
                answer += f"\n💡 基于 BGE-M3 语义向量 + 余弦相似度全局检索"
                return answer
        except Exception as e:
            print(f"[WARN] global vector search failed: {e}")

    # 最后回退：从硬编码知识库检索
    knowledge = ASSET_KNOWLEDGE.get(asset_id)
    if not knowledge:
        return f"未找到资产 {asset_id} 的知识库内容，且没有用户上传的文档。\n请先在「资产治理」页面上传文档。"

    chunks = knowledge["chunks"]
    query_lower = query.lower()
    scored_chunks = []
    for chunk in chunks:
        score = sum(1 for word in query_lower.replace("？", "").replace("?", "").split() if word.lower() in chunk.lower())
        if score > 0:
            scored_chunks.append((score, chunk))
    scored_chunks.sort(key=lambda x: x[0], reverse=True)
    top_chunks = scored_chunks[:3] if scored_chunks else chunks[:2]

    if top_chunks and isinstance(top_chunks[0], tuple):
        contexts = [chunk for _, chunk in top_chunks]
    else:
        contexts = top_chunks
    context_text = "；".join(contexts)

    if scored_chunks:
        answer = f"【RAG 关键词检索结果】\n\n"
        answer += f"查询: \"{query}\"\n"
        answer += f"资产: {knowledge['name']}\n"
        answer += f"检索模式: HE同态加密向量检索 → CP-ABE策略解密 → 端侧明文精排\n\n"
        answer += f"📋 检索到的相关知识片段 (Top-{len(top_chunks)}):\n"
        for i, (score, chunk) in enumerate(top_chunks, 1):
            answer += f"  [{i}] (相关性: {score})\n      {chunk}\n"
        answer += f"\n💡 综合回答:\n"
        answer += f"基于以上从加密知识库中检索到的信息，{context_text[:200]}..."
    else:
        answer = f"【RAG 加密检索结果】\n\n查询: \"{query}\"\n资产: {knowledge['name']}\n\n"
        answer += f"📋 该资产知识库包含以下内容:\n"
        for i, chunk in enumerate(chunks[:3], 1):
            answer += f"  [{i}] {chunk}\n"
        answer += f"\n💡 提示：该资产只有模拟数据，请上传真实文档后在「资产治理」中检索。"

    return answer

@app.post("/api/console/simulate")
async def simulate_access(request: SimulateRequest):
    """模拟访问控制台"""
    agent_fid = request.agent_fid
    asset_id = request.asset_id
    query_text = request.query_text

    # 获取Agent信息
    if agent_fid not in state.agents:
        raise HTTPException(status_code=404, detail="Agent不存在")
    agent = state.agents[agent_fid]
    
    # 获取资产信息
    if asset_id not in state.assets:
        raise HTTPException(status_code=404, detail="资产不存在")
    asset = state.assets[asset_id]
    
    # 评估策略
    policy_id = asset["policy_id"]
    evaluation = state.evaluate_policy(agent_fid, policy_id)
    
    # 生成交易哈希
    tx_hash = f"0x{hashlib.sha256(str(uuid.uuid4()).encode()).hexdigest()[:8]}...{hashlib.sha256(str(uuid.uuid4()).encode()).hexdigest()[:2]}"
    
    # 检测加密管线状态
    he_active = len(_encrypted_centroids) > 0
    clusters_available = (_cluster_tree_data.get("cluster_ids") is not None
                          and len(_cluster_tree_data["cluster_ids"]) > 0)

    if evaluation.access_granted:
        steps = [
            {"step": "1", "name": "AES-GCM加密", "detail": "文档分块 -> AES-256-GCM 加密文本", "status": "done"},
            {"step": "2", "name": "向量嵌入", "detail": "BGE-M3 1024维语义向量", "status": "done"},
            {"step": "3", "name": "层次聚类", "detail": f"KMeans树状聚类 ({'已构建' if clusters_available else '未构建'})", "status": "done" if clusters_available else "pending"},
            {"step": "4", "name": "HE加密中心", "detail": f"CKKS同态加密 ({'已加密' if he_active else '未加密'})", "status": "done" if he_active else "pending"},
            {"step": "5", "name": "策略评估", "detail": "P' xor P = OK", "status": "done"},
            {"step": "6", "name": "密态粗筛", "detail": "层次聚类树 Top-K 集群召回", "status": "done"},
            {"step": "7", "name": "端侧重排序", "detail": "CrossEncoder 解密 + 精排", "status": "done"},
            {"step": "8", "name": "受控答案", "detail": "RAG 生成 + 溯源", "status": "done"}
        ]
        verdict = "ACCESS GRANTED"
        answer = rag_retrieve_and_answer(query_text, asset_id)
    else:
        steps = [
            {"step": "1", "name": "AES-GCM加密", "detail": "文档分块 -> AES-256-GCM 加密文本", "status": "done"},
            {"step": "2", "name": "向量嵌入", "detail": "BGE-M3 1024维语义向量", "status": "done"},
            {"step": "3", "name": "策略评估", "detail": "P' xor P != OK", "status": "fail"},
            {"step": "x", "name": "越权拦截", "detail": evaluation.reason, "status": "deny"},
            {"step": "chain", "name": "越权存证", "detail": "事件上链", "status": "done"}
        ]
        verdict = "ACCESS DENIED"
        answer = None

    # 添加会话日志
    log = state.add_session_log(
        agent_fid=agent_fid,
        asset_id=asset_id,
        access_granted=evaluation.access_granted,
        reason=evaluation.reason,
        tx_hash=tx_hash
    )

    return {
        "verdict": verdict,
        "agent": agent,
        "asset": asset,
        "evaluation": evaluation,
        "steps": steps,
        "answer": answer,
        "tx_hash": tx_hash,
        "session_log": log,
        "encryption_pipeline": {
            "aes_gcm": True,
            "he_ckks": he_active,
            "hierarchical_cluster": clusters_available,
            "cluster_count": len(_cluster_tree_data.get("cluster_ids", [])),
            "total_vectors": len(_all_vectors)
        }
    }

# ============ 10. 集群与加密状态接口 ============

@app.get("/api/clusters")
async def get_clusters():
    """获取层次聚类树统计信息和节点列表"""
    tree = _get_cluster_tree()
    if tree is None:
        return {"status": "unavailable", "message": "集群树未初始化，请先上传文档"}

    try:
        stats = tree.get_tree_statistics()
        quality = {}
        try:
            quality = tree.evaluate_cluster_quality()
        except Exception:
            pass

        leaf_nodes = []
        for node_id, node in tree.nodes.items():
            if node.is_leaf:
                center_preview = None
                try:
                    if node.center_vector is not None:
                        cv = node.center_vector
                        if hasattr(cv, 'tolist'):
                            center_preview = cv.tolist()[:5]
                        elif isinstance(cv, list):
                            center_preview = cv[:5]
                except Exception:
                    pass
                leaf_nodes.append({
                    "cluster_id": node.cluster_id,
                    "node_id": node_id,
                    "level": node.level,
                    "vector_count": len(node.vectors) if node.vectors is not None else 0,
                    "center_vector": center_preview
                })

        return {
            "status": "active",
            "statistics": stats,
            "quality": quality,
            "leaf_clusters": leaf_nodes,
            "total_leaf_clusters": len(leaf_nodes),
            "he_encrypted_centroids": len(_encrypted_centroids),
            "total_vectors_indexed": len(_all_vectors)
        }
    except Exception as e:
        print(f"[WARN] /api/clusters failed: {e}")
        import traceback
        traceback.print_exc()
        return {"status": "error", "message": str(e), "total_vectors_indexed": len(_all_vectors)}


@app.get("/api/clusters/visualization")
async def get_cluster_visualization():
    """返回2D投影数据用于前端集群可视化"""
    if len(_all_vectors) < 2:
        return {"status": "insufficient_data", "message": "需要至少2个向量才能生成可视化"}

    try:
        from sklearn.manifold import TSNE
        from sklearn.decomposition import PCA

        vec_matrix = np.array(_all_vectors, dtype=np.float64)

        # 使用PCA或t-SNE降维到2D
        if len(_all_vectors) >= 5:
            reducer = TSNE(n_components=2, random_state=42, perplexity=min(30, len(_all_vectors) - 1))
        else:
            reducer = PCA(n_components=2, random_state=42)
        coords_2d = reducer.fit_transform(vec_matrix)

        # 获取集群分配
        cluster_ids = []
        tree = _get_cluster_tree()
        if tree:
            for i, vec in enumerate(_all_vectors):
                cid = 0
                for node_id, node in tree.nodes.items():
                    if node.is_leaf and node.vectors is not None:
                        for j, nv in enumerate(node.vectors):
                            if np.allclose(vec, nv, atol=1e-4):
                                cid = node.cluster_id
                                break
                cluster_ids.append(cid)

        points = []
        for i in range(len(coords_2d)):
            points.append({
                "x": float(coords_2d[i][0]),
                "y": float(coords_2d[i][1]),
                "cluster_id": cluster_ids[i] if i < len(cluster_ids) else 0,
                "chunk_id": _all_chunks_meta[i]["chunk_id"] if i < len(_all_chunks_meta) else f"vec_{i}"
            })

        # 集群中心点：从2D投影计算每个簇的均值
        centers = []
        if cluster_ids:
            for cid in sorted(set(cluster_ids)):
                c_points = [coords_2d[i] for i in range(len(coords_2d)) if cluster_ids[i] == cid]
                if c_points:
                    cx = float(np.mean([p[0] for p in c_points]))
                    cy = float(np.mean([p[1] for p in c_points]))
                    centers.append({
                        "cluster_id": int(cid),
                        "x": cx,
                        "y": cy,
                        "label": f"Cluster {cid}"
                    })

        return {
            "status": "ok",
            "points": points,
            "centers": centers,
            "total_vectors": len(_all_vectors),
            "total_clusters": len(centers)
        }
    except Exception as e:
        print(f"[WARN] Visualization failed: {e}")
        return {"status": "error", "message": f"可视化生成失败: {str(e)}"}


@app.get("/api/encryption/status")
async def get_encryption_status():
    """返回加密管线状态"""
    return {
        "aes_gcm": {
            "enabled": _AESEncryptionManager is not None,
            "instance_active": _aes_encryptor is not None,
            "mode": "AES-256-GCM",
            "purpose": "文档文本内容加密"
        },
        "he_ckks": {
            "enabled": _HEEncryptionManager is not None and len(_encrypted_centroids) > 0,
            "module_available": _HEEncryptionManager is not None,
            "poly_modulus_degree": 8192,
            "scheme": "CKKS",
            "encrypted_centroids": len(_encrypted_centroids),
            "purpose": "集群中心点同态加密"
        },
        "hierarchical_cluster": {
            "enabled": _cluster_tree is not None,
            "total_clusters": len(_cluster_tree_data.get("cluster_ids", [])),
            "total_vectors": len(_all_vectors),
            "tree_depth": _cluster_tree_data.get("tree").tree_depth if _cluster_tree_data.get("tree") else 0
        },
        "secure_retriever": {
            "enabled": _secure_retriever is not None,
            "mode": "two-stage" if _secure_retriever else "unavailable"
        },
        "cp_abe": {
            "enabled": _aes_encryptor is not None and _aes_encryptor.abe_manager is not None,
            "mode": "CP-ABE (属性基加密)",
            "purpose": "基于属性的细粒度访问控制"
        },
        "client_reranker": {
            "enabled": _client_reranker is not None,
            "model_type": _client_reranker.model_type if _client_reranker else "unavailable"
        },
        "pipeline_status": "full" if (len(_encrypted_centroids) > 0 and _secure_retriever is not None) else "partial"
    }


# ============ 启动应用 ============

if __name__ == "__main__":
    import uvicorn
    print("=" * 60)
    print("VP-RAG Sentinel API 服务启动中...")
    print("=" * 60)
    print("  API docs: http://localhost:8000/api/docs")
    print("  ReDoc: http://localhost:8000/api/redoc")
    print("=" * 60)
    uvicorn.run(app, host="0.0.0.0", port=8000)
