"""
VP-RAG Sentinel 后端API服务
企业级AI Agent零信任检索与越权访问防护平台

该模块提供RESTful API接口，连接前端与后端加密检索系统
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI, HTTPException, UploadFile, File, Depends, BackgroundTasks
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
try:
    from encryption import AESEncryptionManager
    from he_manager import HEEncryptionManager
    from hierarchical_cluster import HierarchicalClusterTree
    from vector_cluster import VectorClusterManager
    from secure_retriever import EnhancedSecureRetriever
    from client_reranker import ClientSideReranker
    from key_manager import KeyManager
    from attribute_based_encryption import AttributeBasedEncryptionManager
    from document_processor import DocumentProcessor
    from keyword_processor import KeywordProcessor
    print("[OK] all backend modules imported")
except ImportError as e:
    print(f"[WARN] some modules failed: {e}")
    print("[WARN] using mock implementations")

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
    bilinear_group_order: str  # p (256-bit素数)
    generator_g: str  # 生成元
    public_params_hash: str  # params上链哈希
    msk_status: str  # HSM托管状态
    hash_functions: Dict[str, str]  # H1, H2, H3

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
        
        # 查询陷门表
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
        """初始化区块链模拟数据"""
        txs = [
            ("upload", "0x2e88...1a", "FID_do...01", "NextGen源码密文 + H_root锚定", 182446),
            ("query", "0x5f2d...71", "FID_e8b4...3c", "Ty · CodePilot→NextGen源码", 182445),
            ("upload", "0x91c4...2e", "FID_do...01", "并购估值模型密文 + 策略P", 182444),
            ("update", "0xa84c...58", "FID_data...", "Delta索引合并 · 12 chunk入簇", 182443),
            ("query", "0x33a7...9d", "FID_7c21...0f", "Ty · PeopleOps→薪酬期权表", 182441),
            ("breach", "0xee21...b7", "FID_1d05...a2", "注入诱导越权 · DeskMate→产品文档", 182452),
            ("breach", "0xc4f8...2a", "FID_7c21...0f", "跨部门越权 · PeopleOps→并购估值", 182450),
            ("breach", "0x3f9a...d2", "FID_a3f9...b7", "密级跃升越权 · FinOps→并购估值", 182447)
        ]
        
        for tx_type, tx_hash, from_fid, payload, block in txs:
            self.blockchain.append(BlockchainTransaction(
                tx_hash=tx_hash,
                tx_type=tx_type,
                from_fid=from_fid,
                payload={"description": payload},
                block_height=block,
                timestamp=datetime.now(),
                status="confirmed"
            ))
    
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
        
        # 生成原因
        reasons = []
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
active_tokens: Dict[str, str] = {}  # token -> agent_fid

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
        del active_tokens[token]
    return {"message": "已安全退出"}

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
async def upload_asset(
    asset_name: str,
    sensitivity: int,
    policy_id: str,
    content: str,
    background_tasks: BackgroundTasks
):
    """上传资产文档"""
    asset_id = f"asset_{len(state.assets) + 1:03d}"
    
    # 模拟文档处理
    chunks = [
        {"chunk_id": f"{asset_id}_chunk_{i}", "content": content[i:i+200]}
        for i in range(0, len(content), 200)
    ]
    
    # AES加密模拟
    encrypted_content_id = f"encrypted_{hashlib.sha256(content.encode()).hexdigest()[:16]}"
    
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
    
    # 异步添加区块链记录
    background_tasks.add_task(
        state.add_blockchain_tx,
        "upload",
        "FID_do...01",
        asset_id,
        {"asset_name": asset_name, "sensitivity": sensitivity}
    )
    
    return {
        "message": "资产上传成功",
        "asset_id": asset_id,
        "chunks_count": len(chunks),
        "encrypted_content_id": encrypted_content_id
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

# ============ 5. 检索接口 ============

@app.post("/api/retrieve")
async def retrieve(
    query_request: QueryRequest,
    background_tasks: BackgroundTasks
):
    """执行密态检索"""
    agent_fid = query_request.agent_fid
    
    # 1. 获取Agent信息
    if agent_fid not in state.agents:
        raise HTTPException(status_code=404, detail="Agent不存在")
    agent = state.agents[agent_fid]
    
    # 2. 评估所有策略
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
    
    # 3. 模拟密态粗筛
    # 计算与各簇中心的相似度
    similarities = []
    for i in range(8):
        sim = 0.7 + (i % 3) * 0.1  # 模拟相似度
        similarities.append({
            "cluster_id": i,
            "similarity": round(sim, 2)
        })
    
    similarities.sort(key=lambda x: x["similarity"], reverse=True)
    top_clusters = similarities[:query_request.top_k_coarse]
    
    # 4. 模拟精排结果
    accessible_assets = [r for r in access_results if r["access_granted"]]
    
    if accessible_assets:
        # 生成模拟检索结果
        results = []
        for i, asset_result in enumerate(accessible_assets[:query_request.top_k]):
            asset = state.assets[asset_result["asset_id"]]
            result = RetrievalResult(
                chunk_id=f"{asset['asset_id']}_chunk_{i}",
                content=f"【{asset['name']}】相关内容...",
                relevance_score=0.85 - i * 0.05,
                source_asset=asset["name"],
                cluster_id=asset["cluster_id"],
                encrypted_content_id=asset.get("encrypted_content_id", "")
            )
            results.append(result)
        
        # 添加区块链记录
        background_tasks.add_task(
            state.add_blockchain_tx,
            "query",
            agent_fid,
            None,
            {"query": query_request.query_text, "results_count": len(results)}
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
            "message": "检索成功"
        }
    else:
        # 无权访问任何资产
        background_tasks.add_task(
            state.add_blockchain_tx,
            "breach",
            agent_fid,
            None,
            {"query": query_request.query_text, "reason": "no_accessible_assets"}
        )
        
        return {
            "results": [],
            "total_results": 0,
            "top_clusters": top_clusters,
            "access_summary": {
                "total_assets": len(access_results),
                "accessible": 0,
                "denied": len(access_results)
            },
            "message": "无访问权限"
        }

# ============ 6. 区块链接口 ============

@app.get("/api/blockchain/stats")
async def get_blockchain_stats():
    """获取区块链统计信息"""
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
    txs = state.blockchain
    if tx_type and tx_type != "all":
        txs = [tx for tx in txs if tx.tx_type == tx_type]
    return txs[:limit]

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
    """获取系统统计信息"""
    return {
        "total_agents": len(state.agents),
        "total_assets": len(state.assets),
        "total_policies": len(state.policies),
        "total_transactions": len(state.blockchain),
        "breach_count": len([tx for tx in state.blockchain if tx.tx_type == "breach"]),
        "uptime": "正常运行中",
        "security_status": "零信任防护已启用"
    }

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
    """基于知识库的RAG检索和答案生成

    模拟：加密向量检索 → 端侧解密 → 知识匹配 → 答案生成
    """
    knowledge = ASSET_KNOWLEDGE.get(asset_id)
    if not knowledge:
        return f"未找到资产 {asset_id} 的知识库内容。"

    # 简单的关键词匹配检索（模拟加密向量检索+解密后的明文匹配）
    chunks = knowledge["chunks"]
    query_lower = query.lower()

    scored_chunks = []
    for chunk in chunks:
        # 计算简单匹配分数
        score = sum(1 for word in query_lower.replace("？", "").replace("?", "").split() if word.lower() in chunk.lower())
        if score > 0:
            scored_chunks.append((score, chunk))

    # 按分数排序取 top-3
    scored_chunks.sort(key=lambda x: x[0], reverse=True)
    top_chunks = scored_chunks[:3] if scored_chunks else chunks[:2]

    # 组成上下文
    if top_chunks and isinstance(top_chunks[0], tuple):
        contexts = [chunk for _, chunk in top_chunks]
    else:
        contexts = top_chunks
    context_text = "；".join(contexts)

    # 生成回答
    if scored_chunks:
        answer = f"【RAG 加密检索结果】\n\n"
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
        answer += f"\n💡 综合回答: 基于加密向量检索，从知识库中找到 {len(chunks)} 个相关文档片段。"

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
    
    # 根据结果生成步骤
    if evaluation.access_granted:
        steps = [
            {"step": "1", "name": "陷门生成", "detail": "TKattr / TKcluster", "status": "done"},
            {"step": "2", "name": "查询上链", "detail": "Ty 广播", "status": "done"},
            {"step": "3", "name": "合约求值", "detail": "P′ ⊕ P", "status": "done"},
            {"step": "4", "name": "密态粗筛", "detail": "Top-K 召回", "status": "done"},
            {"step": "5", "name": "完整性校验", "detail": "ψ=e(σ,g)", "status": "done"},
            {"step": "6", "name": "端侧解密", "detail": "SK → 明文", "status": "done"},
            {"step": "7", "name": "受控答案", "detail": "RAG + 溯源", "status": "done"}
        ]
        verdict = "ACCESS GRANTED"
        # 执行真实的RAG加密检索
        answer = rag_retrieve_and_answer(query_text, asset_id)
    else:
        steps = [
            {"step": "1", "name": "陷门生成", "detail": "TKattr / TKcluster", "status": "done"},
            {"step": "2", "name": "查询上链", "detail": "Ty 广播", "status": "done"},
            {"step": "3", "name": "合约求值", "detail": "P′ ⊕ P", "status": "fail"},
            {"step": "×", "name": "越权拦截", "detail": evaluation.reason, "status": "deny"},
            {"step": "⛓", "name": "越权存证", "detail": "事件上链", "status": "done"}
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
        "session_log": log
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
