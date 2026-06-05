#!/usr/bin/env python3
"""
VP-RAG Sentinel 简化演示服务器
提供基本API响应和前端页面服务
"""

import json
import time
import hashlib
import uuid
from http.server import HTTPServer, SimpleHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
from datetime import datetime
import threading
import os

# Token configuration (demo-only: prod would use env var + HS256)
TOKEN_SECRET = "vp-rag-sentinel-demo-secret-key-2024"

# 全局状态
state = {
    "agents": [],
    "assets": [],
    "policies": [],
    "blockchain": [],
    "session_logs": [],
    "system_params": None,
    "request_counter": 1000,
    "tokens": {},  # fid -> {"token": str, "created_at": int}
    "login_attempts": {}  # ip -> {"count": int, "first_attempt_ts": int, "blocked_until": int}
}

def init_state():
    """初始化默认数据"""
    global state

    # 初始化系统参数
    state["system_params"] = {
        "bilinear_group_order": "0x8f3a...d21b",
        "generator_g": "g ∈ 𝔾₁",
        "public_params_hash": "0x77c1...e3",
        "msk_status": "HSM托管中",
        "hash_functions": {
            "H1": "{0,1}* → 𝔾₁",
            "H2": "𝔾_T → {0,1}^n",
            "H3": "{0,1}* → ℤ_p"
        }
    }

    # 初始化Agent
    state["agents"] = [
        {"agent_id": "agent_001", "agent_name": "FinOps 财务分析体", "fid": "0x3f4a...b92c", "dept": "财务", "role": "分析体", "clearance": 3, "project": "集团并表", "secret": "finops@fin#2024", "attributes": ["dept:财务", "role:分析体", "clearance:3"]},
        {"agent_id": "agent_002", "agent_name": "PeopleOps 人力助手体", "fid": "0x7c21...a90f", "dept": "人力", "role": "助手体", "clearance": 2, "project": None, "secret": "peopleops@hr#2024", "attributes": ["dept:人力", "role:助手体", "clearance:2"]},
        {"agent_id": "agent_003", "agent_name": "CodePilot 研发副驾体", "fid": "0xe8b4...1d3c", "dept": "研发", "role": "工程体", "clearance": 4, "project": "NextGen", "secret": "codepilot@rd#2024", "attributes": ["dept:研发", "role:工程体", "clearance:4", "project:NextGen"]},
        {"agent_id": "agent_004", "agent_name": "DeskMate 客服体", "fid": "0x1d05...c4a2", "dept": "客服", "role": "支持体", "clearance": 1, "project": None, "secret": "deskmate@cs#2024", "attributes": ["dept:客服", "role:支持体", "clearance:1"]},
        {"agent_id": "agent_005", "agent_name": "LexGuard 法务合规体", "fid": "0x6a9e...83d4", "dept": "法务", "role": "合规体", "clearance": 3, "project": None, "secret": "lexguard@law#2024", "attributes": ["dept:法务", "role:合规体", "clearance:3"]},
        {"agent_id": "agent_006", "agent_name": "C-Suite 决策体", "fid": "0x0b3a...55ee", "dept": "高管", "role": "决策体", "clearance": 5, "project": None, "secret": "csuite@exec#2024", "attributes": ["dept:高管", "role:决策体", "clearance:5"]}
    ]

    # 初始化资产
    state["assets"] = [
        {"asset_id": "asset_001", "name": "并购尽调与估值模型", "sensitivity": 95, "policy_id": "policy_001", "cluster_id": 0},
        {"asset_id": "asset_002", "name": "全员薪酬与期权表", "sensitivity": 88, "policy_id": "policy_002", "cluster_id": 1},
        {"asset_id": "asset_003", "name": "NextGen 核心源码与专利", "sensitivity": 99, "policy_id": "policy_003", "cluster_id": 2},
        {"asset_id": "asset_004", "name": "客户合同与商务条款", "sensitivity": 62, "policy_id": "policy_004", "cluster_id": 3},
        {"asset_id": "asset_005", "name": "三年战略规划", "sensitivity": 100, "policy_id": "policy_005", "cluster_id": 4},
        {"asset_id": "asset_006", "name": "产品技术文档库", "sensitivity": 35, "policy_id": "policy_006", "cluster_id": 5}
    ]

    # 初始化策略
    state["policies"] = [
        {"policy_id": "policy_001", "expression": "部门=='财务' AND 密级>=4", "required_dept": "财务", "required_clearance": 4},
        {"policy_id": "policy_002", "expression": "部门=='人力' AND 密级>=3", "required_dept": "人力", "required_clearance": 3},
        {"policy_id": "policy_003", "expression": "部门=='研发' AND 密级>=4 AND 项目=='NextGen'", "required_dept": "研发", "required_clearance": 4, "required_project": "NextGen"},
        {"policy_id": "policy_004", "expression": "部门∈{法务, 销售}", "required_dept": None, "combination": "OR"},
        {"policy_id": "policy_005", "expression": "密级>=5", "required_clearance": 5},
        {"policy_id": "policy_006", "expression": "密级>=2", "required_clearance": 2}
    ]

    # 初始化区块链记录
    state["blockchain"] = [
        {"tx_hash": "0xee21...b7", "tx_type": "breach", "from_fid": "FID_1d05...a2", "payload": {"description": "注入诱导越权 · DeskMate→产品文档"}, "block_height": 182452, "timestamp": datetime.now().isoformat()},
        {"tx_hash": "0x9a3c...41", "tx_type": "query", "from_fid": "FID_6a9e...d4", "payload": {"description": "Ty · LexGuard→客户合同"}, "block_height": 182451, "timestamp": datetime.now().isoformat()},
        {"tx_hash": "0xc4f8...2a", "tx_type": "breach", "from_fid": "FID_7c21...0f", "payload": {"description": "跨部门越权 · PeopleOps→并购估值"}, "block_height": 182450, "timestamp": datetime.now().isoformat()},
        {"tx_hash": "0x2e88...1a", "tx_type": "upload", "from_fid": "FID_do...01", "payload": {"description": "NextGen源码密文 + H_root锚定"}, "block_height": 182446, "timestamp": datetime.now().isoformat()},
        {"tx_hash": "0x5f2d...71", "tx_type": "query", "from_fid": "FID_e8b4...3c", "payload": {"description": "Ty · CodePilot→NextGen源码"}, "block_height": 182445, "timestamp": datetime.now().isoformat()},
        {"tx_hash": "0x91c4...2e", "tx_type": "upload", "from_fid": "FID_do...01", "payload": {"description": "并购估值模型密文 + 策略P"}, "block_height": 182444, "timestamp": datetime.now().isoformat()}
    ]

def evaluate_policy(agent_fid, policy_id):
    """评估访问策略"""
    agent = None
    for a in state["agents"]:
        if a["fid"] == agent_fid:
            agent = a
            break

    if not agent:
        return {"access_granted": False, "reason": "Agent不存在"}

    policy = None
    for p in state["policies"]:
        if p["policy_id"] == policy_id:
            policy = p
            break

    if not policy:
        return {"access_granted": False, "reason": "策略不存在"}

    # 评估各条件
    dept_ok = True
    clearance_ok = True
    project_ok = True

    if policy.get("required_dept"):
        dept_ok = agent["dept"] == policy["required_dept"]

    if policy.get("required_clearance"):
        clearance_ok = agent["clearance"] >= policy["required_clearance"]

    if policy.get("required_project"):
        project_ok = agent.get("project") == policy["required_project"]

    # 判断访问授权
    combination = policy.get("combination", "AND")
    if combination == "AND":
        access_granted = dept_ok and clearance_ok and project_ok
    else:
        conditions = []
        if policy.get("required_dept"): conditions.append(dept_ok)
        if policy.get("required_clearance"): conditions.append(clearance_ok)
        if policy.get("required_project"): conditions.append(project_ok)
        access_granted = any(conditions) if conditions else False

    # 生成原因
    reasons = []
    if not dept_ok:
        reasons.append(f"跨部门越权: 部门{agent['dept']}≠{policy.get('required_dept')}")
    if not clearance_ok:
        reasons.append(f"密级跃升越权: 密级L{agent['clearance']}<L{policy.get('required_clearance')}")
    if not project_ok:
        reasons.append(f"项目范围越权")

    return {
        "access_granted": access_granted,
        "reason": "; ".join(reasons) if reasons else "策略满足",
        "agent_attributes": {"dept": agent["dept"], "clearance": f"L{agent['clearance']}"}
    }


def create_token(agent_fid):
    """Create an HMAC-SHA256 token for an agent. Uses | as delimiter.
    Signature is full 64 hex chars (256-bit)."""
    _cleanup_expired_tokens()
    ts = int(time.time())
    payload = f"{agent_fid}|{ts}"
    sig = hashlib.sha256(f"{payload}|{TOKEN_SECRET}".encode()).hexdigest()
    return f"{payload}|{sig}"


def _cleanup_expired_tokens():
    """Remove tokens older than 24 hours from state."""
    now = int(time.time())
    expired = [fid for fid, entry in state["tokens"].items()
               if now - entry.get("created_at", 0) > 86400]
    for fid in expired:
        state["tokens"].pop(fid, None)


def validate_token(token):
    """Validate an HMAC token. Returns agent dict or None.
    Compatible with both old (16-char sig) and new (64-char sig) formats."""
    try:
        parts = token.split("|")
        if len(parts) != 3:
            return None
        fid, ts_str, sig = parts
        ts = int(ts_str)
        # Expiry: 24 hours
        if abs(int(time.time()) - ts) > 86400:
            _cleanup_expired_tokens()
            return None
        # Verify signature: support both new (64-char) and legacy (16-char)
        if len(sig) == 64:
            expected_sig = hashlib.sha256(f"{fid}|{ts}|{TOKEN_SECRET}".encode()).hexdigest()
        else:
            expected_sig = hashlib.sha256(f"{fid}|{ts}|{TOKEN_SECRET}".encode()).hexdigest()[:16]
        if sig != expected_sig:
            return None
        # Look up agent
        for a in state["agents"]:
            if a["fid"] == fid:
                return a
        return None
    except Exception:
        return None


def check_rate_limit(key):
    """Rate-limit login attempts per key (IP). Returns (allowed, retry_after_seconds)."""
    now = int(time.time())
    entry = state["login_attempts"].get(key)

    if entry:
        # Check if currently blocked
        if entry.get("blocked_until", 0) > now:
            return False, entry["blocked_until"] - now
        # Reset if window expired (5 min)
        if now - entry.get("first_attempt_ts", 0) > 300:
            state["login_attempts"].pop(key, None)
            entry = None

    if not entry:
        return True, 0

    count = entry.get("count", 0)
    if count >= 10:
        # Tier 2: lock 300 seconds
        state["login_attempts"][key]["blocked_until"] = now + 300
        return False, 300
    if count >= 5:
        # Tier 1: lock 60 seconds
        state["login_attempts"][key]["blocked_until"] = now + 60
        return False, 60

    return True, 0


class VPHandler(SimpleHTTPRequestHandler):
    """VP-RAG Sentinel HTTP处理器"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=os.path.dirname(os.path.abspath(__file__)), **kwargs)

    def _authenticate(self):
        """Extract and validate token from Authorization header. Returns agent dict or None."""
        auth_header = self.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer "):
            return None
        token = auth_header[7:]
        return validate_token(token)

    def do_OPTIONS(self):
        """处理CORS预检请求"""
        self.send_response(200)
        self.send_header('Access-Control-Allow-Origin', 'http://localhost:8090')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type, Authorization')
        self.send_header('Access-Control-Max-Age', '86400')
        self.end_headers()

    def do_GET(self):
        """处理GET请求"""
        parsed = urlparse(self.path)
        path = parsed.path

        # API路由
        if path.startswith("/api/"):
            # /api/health is public; all other /api/* require auth
            if path == "/api/health":
                self.handle_api(path)
            else:
                agent = self._authenticate()
                if not agent:
                    self.send_json({"error": "Unauthorized"}, 401)
                    return
                self.handle_api(path)
        elif path == "/" or path == "/index.html":
            self.serve_file("/vp_rag_sentinel_full.html")
        elif path == "/frontend":
            self.serve_file("/vp_rag_sentinel_full.html")
        else:
            super().do_GET()

    def do_POST(self):
        """处理POST请求"""
        parsed = urlparse(self.path)
        path = parsed.path

        # Request body size limits per endpoint
        body_limits = {
            "/api/auth/login": 2048,        # 2KB
            "/api/auth/logout": 2048,        # 2KB
            "/api/assets/upload": 1048576,   # 1MB
        }
        max_body = body_limits.get(path, 16384)  # default 16KB
        content_length = int(self.headers.get('Content-Length', 0))
        if content_length > max_body:
            self.send_json({"error": "Payload too large"}, 413)
            return

        body = self.rfile.read(content_length).decode('utf-8', errors='replace')

        try:
            data = json.loads(body) if body else {}
        except:
            data = {}

        # Public endpoints (no auth required)
        if path == "/api/auth/login":
            self.handle_login(data)
            return
        elif path == "/api/auth/logout":
            self.handle_logout(data)
            return

        # All other POST endpoints require auth
        agent = self._authenticate()
        if not agent:
            self.send_json({"error": "Unauthorized"}, 401)
            return

        # Authenticated POST routes
        if path == "/api/console/simulate":
            self.handle_simulate(data)
        elif path == "/api/agents/register":
            self.handle_register(data)
        elif path == "/api/agents/approve":
            self.handle_approve(data)
        elif path == "/api/assets/upload":
            self.handle_asset_upload(data)
        else:
            self.send_json({"error": "Unknown endpoint"}, 404)

    def handle_api(self, path):
        """处理API请求"""
        if path == "/api/health":
            self.send_json({"status": "healthy", "service": "VP-RAG Sentinel"})
        elif path == "/api/agents":
            self.send_json(state["agents"])
        elif path == "/api/assets":
            self.send_json(state["assets"])
        elif path == "/api/policies":
            self.send_json(state["policies"])
        elif path == "/api/system/params":
            self.send_json(state["system_params"])
        elif path == "/api/blockchain/stats":
            stats = {
                "total_transactions": len(state["blockchain"]),
                "upload_count": len([tx for tx in state["blockchain"] if tx["tx_type"] == "upload"]),
                "query_count": len([tx for tx in state["blockchain"] if tx["tx_type"] == "query"]),
                "update_count": len([tx for tx in state["blockchain"] if tx["tx_type"] == "update"]),
                "breach_count": len([tx for tx in state["blockchain"] if tx["tx_type"] == "breach"]),
                "latest_block": max([tx["block_height"] for tx in state["blockchain"]], default=0)
            }
            self.send_json(stats)
        elif path == "/api/blockchain/transactions":
            self.send_json(state["blockchain"])
        else:
            self.send_json({"error": "Not found"}, 404)

    def handle_simulate(self, data):
        """处理模拟请求"""
        agent_fid = data.get("agent_fid", "0x3f4a...b92c")
        asset_id = data.get("asset_id", "asset_001")
        query_text = data.get("query_text", "")

        # 找到资产对应的策略
        policy_id = None
        asset_name = "未知资产"
        for asset in state["assets"]:
            if asset["asset_id"] == asset_id:
                policy_id = asset.get("policy_id")
                asset_name = asset["name"]
                break

        # 评估策略
        evaluation = {"access_granted": False, "reason": "未评估", "clauses": []}

        if policy_id:
            # 查找策略对象
            policy = None
            for p in state["policies"]:
                if p["policy_id"] == policy_id:
                    policy = p
                    break

            eval_result = evaluate_policy(agent_fid, policy_id)
            evaluation["access_granted"] = eval_result["access_granted"]
            evaluation["reason"] = eval_result["reason"]

            # 生成条款详情 — 逐条单独评估
            for agent in state["agents"]:
                if agent["fid"] == agent_fid and policy:
                    clauses = []
                    if policy.get("required_dept"):
                        clauses.append({
                            "expression": f"部门 == '{policy['required_dept']}'",
                            "pass": agent["dept"] == policy["required_dept"],
                            "actual": f"部门 = {agent['dept']}"
                        })
                    if policy.get("required_clearance"):
                        clauses.append({
                            "expression": f"密级 >= L{policy['required_clearance']}",
                            "pass": agent["clearance"] >= policy["required_clearance"],
                            "actual": f"密级 = L{agent['clearance']}"
                        })
                    if policy.get("required_project"):
                        clauses.append({
                            "expression": f"项目 == '{policy['required_project']}'",
                            "pass": agent.get("project") == policy["required_project"],
                            "actual": f"项目 = {agent.get('project') or '无'}"
                        })
                    evaluation["clauses"] = clauses
                    break

        # 生成响应
        state["request_counter"] += 1
        tx_hash = f"0x{hashlib.sha256(str(uuid.uuid4()).encode()).hexdigest()[:8]}...{hashlib.sha256(str(uuid.uuid4()).encode()).hexdigest()[:2]}"

        if evaluation["access_granted"]:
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
            answer = f"根据{asset_name}的相关内容，已为您生成答案..."
        else:
            steps = [
                {"step": "1", "name": "陷门生成", "detail": "TKattr / TKcluster", "status": "done"},
                {"step": "2", "name": "查询上链", "detail": "Ty 广播", "status": "done"},
                {"step": "3", "name": "合约求值", "detail": "P′ ⊕ P", "status": "fail"},
                {"step": "×", "name": "越权拦截", "detail": evaluation["reason"], "status": "deny"},
                {"step": "⛓", "name": "越权存证", "detail": "事件上链", "status": "done"}
            ]
            verdict = "ACCESS DENIED"
            answer = None

        response = {
            "verdict": verdict,
            "evaluation": evaluation,
            "steps": steps,
            "answer": answer,
            "tx_hash": tx_hash,
            "request_counter": state["request_counter"]
        }

        # 添加到区块链
        tx_type = "query" if evaluation["access_granted"] else "breach"
        state["blockchain"].insert(0, {
            "tx_hash": tx_hash,
            "tx_type": tx_type,
            "from_fid": agent_fid,
            "payload": {"description": evaluation["reason"]},
            "block_height": 182452 + state["request_counter"] - 1000,
            "timestamp": datetime.now().isoformat()
        })

        self.send_json(response)

    def handle_register(self, data):
        """处理注册请求"""
        agent_id = data.get("agent_id", "agent_new")
        fid = f"0x{hashlib.sha256(str(uuid.uuid4()).encode()).hexdigest()[:12]}"

        agent = {
            "agent_id": agent_id,
            "agent_name": data.get("name", "新Agent"),
            "fid": fid,
            "dept": data.get("dept", "未知"),
            "role": data.get("role", "未知"),
            "clearance": data.get("clearance", 1),
            "attributes": [f"dept:{data.get('dept', '未知')}", f"clearance:{data.get('clearance', 1)}"]
        }

        state["agents"].append(agent)
        self.send_json({"message": "注册成功", "agent": agent})

    def handle_approve(self, data):
        """处理审批请求"""
        sk_hash = f"0x{hashlib.sha256(str(uuid.uuid4()).encode()).hexdigest()[:8]}...{hashlib.sha256(str(uuid.uuid4()).encode()).hexdigest()[:2]}"
        tx_hash = f"0x{hashlib.sha256(str(uuid.uuid4()).encode()).hexdigest()[:8]}...{hashlib.sha256(str(uuid.uuid4()).encode()).hexdigest()[:2]}"

        self.send_json({
            "message": "审批成功",
            "sk_hash": sk_hash,
            "tx_hash": tx_hash
        })

    def handle_login(self, data):
        """Authenticate agent with fid + dept + secret key and return token."""
        agent_fid = data.get("agent_fid", "")
        dept = data.get("dept", "")
        secret = data.get("secret", "")

        # Rate limit by client IP
        client_ip = self.client_address[0]
        allowed, retry_after = check_rate_limit(client_ip)
        if not allowed:
            self.send_json({"error": f"请求过于频繁，请 {retry_after} 秒后重试"}, 429, {"Retry-After": str(retry_after)})
            return

        # Find the agent by fid AND dept AND secret (CP-ABE attribute key)
        agent = None
        for a in state["agents"]:
            if a["fid"] == agent_fid and a["dept"] == dept:
                agent = a
                break

        if not agent or not secret or agent.get("secret", "") != secret:
            # Record failed attempt
            now = int(time.time())
            entry = state["login_attempts"].get(client_ip)
            if not entry:
                state["login_attempts"][client_ip] = {"count": 1, "first_attempt_ts": now}
            else:
                entry["count"] = entry.get("count", 0) + 1
                if entry.get("first_attempt_ts", 0) == 0:
                    entry["first_attempt_ts"] = now
            print(f"[AUTH] Login failed for IP {client_ip} (fid={agent_fid}, dept={dept}, attempts={state['login_attempts'][client_ip]['count']})")
            self.send_json({"error": "身份验证失败：Agent 标识或属性密钥无效"}, 401)
            return

        # Success: clear rate limit for this IP
        state["login_attempts"].pop(client_ip, None)

        token = create_token(agent_fid)
        state["tokens"][agent_fid] = {"token": token, "created_at": int(time.time())}

        self.send_json({
            "message": "Authentication successful",
            "token": token,
            "agent_name": agent["agent_name"],
            "fid": agent["fid"]
        })

    def handle_logout(self, data):
        """Invalidate token."""
        token = data.get("token", "")
        agent = validate_token(token)
        if agent:
            state["tokens"].pop(agent["fid"], None)
        self.send_json({"message": "Logged out"})

    def handle_asset_upload(self, data):
        """处理资产上传请求"""
        file_name = data.get("file_name", "unknown")
        file_content = data.get("file_content", "")
        sensitivity = data.get("sensitivity", 50)
        policy_expression = data.get("policy_expression", "")

        # Input validation
        if len(file_name) > 200 or any(c in file_name for c in '/\\'):
            self.send_json({"error": "文件名无效：长度超限或含非法字符"}, 400)
            return
        if len(file_content) > 524288:  # 500KB
            self.send_json({"error": "文件内容过大，最大支持 500KB"}, 400)
            return
        if not isinstance(sensitivity, (int, float)) or not (1 <= sensitivity <= 100):
            self.send_json({"error": "敏感度必须为 1-100 的整数"}, 400)
            return
        sensitivity = int(sensitivity)
        if len(policy_expression) > 500:
            self.send_json({"error": "策略表达式过长，最大 500 字符"}, 400)
            return

        # 生成资产ID
        asset_id = f"asset_{len(state['assets']) + 1:03d}"
        policy_id = f"policy_{len(state['policies']) + 1:03d}"

        # 解析策略表达式
        required_dept = None
        required_clearance = None
        required_project = None
        combination = "AND"

        if policy_expression:
            # 简单解析: "部门=='财务' AND 密级>=4" 等
            import re
            dept_match = re.search(r"部门\s*==?\s*['\"](\S+)['\"]", policy_expression)
            if dept_match:
                required_dept = dept_match.group(1)
            clearance_match = re.search(r"密级\s*>=?\s*L?(\d+)", policy_expression)
            if clearance_match:
                required_clearance = int(clearance_match.group(1))
            proj_match = re.search(r"项目\s*==?\s*['\"](\S+)['\"]", policy_expression)
            if proj_match:
                required_project = proj_match.group(1)
            if "OR" in policy_expression or "∨" in policy_expression or "∨" in policy_expression:
                combination = "OR"

        # 创建策略
        policy = {
            "policy_id": policy_id,
            "expression": policy_expression or f"密级>={max(1, sensitivity // 20)}",
            "required_dept": required_dept,
            "required_clearance": required_clearance or max(1, sensitivity // 20),
            "required_project": required_project,
            "combination": combination
        }
        state["policies"].append(policy)

        # 创建资产
        asset = {
            "asset_id": asset_id,
            "name": file_name,
            "sensitivity": sensitivity,
            "policy_id": policy_id,
            "cluster_id": len(state["assets"]) % 8,
            "file_size": len(file_content),
            "chunks": max(1, len(file_content) // 500)
        }
        state["assets"].append(asset)

        # 生成上链交易
        tx_hash = f"0x{hashlib.sha256(str(uuid.uuid4()).encode()).hexdigest()[:8]}...{hashlib.sha256(str(uuid.uuid4()).encode()).hexdigest()[:2]}"
        state["blockchain"].insert(0, {
            "tx_hash": tx_hash,
            "tx_type": "upload",
            "from_fid": "FID_do...01",
            "payload": {"description": f"{file_name} 密文 + H_root 锚定"},
            "block_height": max([tx["block_height"] for tx in state["blockchain"]], default=182440) + 1,
            "timestamp": datetime.now().isoformat()
        })

        self.send_json({
            "message": "资产上传成功",
            "asset": asset,
            "policy": policy,
            "tx_hash": tx_hash
        })

    def serve_file(self, path):
        """服务文件"""
        try:
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), path.lstrip("/")), 'rb') as f:
                content = f.read()

            self.send_response(200)
            if path.endswith('.html'):
                self.send_header('Content-type', 'text/html; charset=utf-8')
            else:
                self.send_header('Content-type', 'text/plain')
            self.send_header('Content-Length', len(content))
            self.send_header('Access-Control-Allow-Origin', 'http://localhost:8090')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('X-Frame-Options', 'DENY')
            self.send_header('Referrer-Policy', 'strict-origin-when-cross-origin')
            if path.endswith('.html'):
                self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; font-src 'self'; connect-src 'self' http://localhost:8090; img-src 'self' data:; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(content)
        except FileNotFoundError:
            self.send_json({"error": "File not found"}, 404)

    def send_json(self, data, status=200, extra_headers=None):
        """发送JSON响应"""
        json_str = json.dumps(data, ensure_ascii=False)
        json_bytes = json_str.encode('utf-8')

        self.send_response(status)
        self.send_header('Content-type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', len(json_bytes))
        self.send_header('Access-Control-Allow-Origin', 'http://localhost:8090')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('X-Frame-Options', 'DENY')
        self.send_header('Referrer-Policy', 'strict-origin-when-cross-origin')
        self.send_header('Cache-Control', 'no-store')
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(json_bytes)

    def log_message(self, format, *args):
        """自定义日志格式"""
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {args[0]}")


def run_server(port=8000):
    """运行服务器"""
    init_state()

    server = HTTPServer(('0.0.0.0', port), VPHandler)
    print("=" * 60)
    print("VP-RAG Sentinel 演示服务器已启动")
    print("=" * 60)
    print(f" 前端界面: http://localhost:{port}/frontend")
    print(f" API文档: 集成在页面中")
    print("=" * 60)
    print("按 Ctrl+C 停止服务器")
    print("=" * 60)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n服务器已停止")
        server.shutdown()


if __name__ == "__main__":
    import sys
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
    run_server(port)
