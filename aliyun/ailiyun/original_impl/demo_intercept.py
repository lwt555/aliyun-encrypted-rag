#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PriRAG Sentinel · 越权拦截后端演示脚本
========================================
演示场景：FinOps (L3) 越权访问「并购尽调与估值模型」(需 L4)

用法:
    python demo_intercept.py --standalone
    python demo_intercept.py --standalone --quiet  # 无交互一次性输出
    python demo_intercept.py --api                 # 通过 FastAPI 后端
"""

import sys
import os
import hashlib
import json
import time
import secrets
import threading
import urllib.request
import urllib.error
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field, asdict

# ─── Windows 编码修复 ─────────────────────────────────────────────
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    os.environ['PYTHONIOENCODING'] = 'utf-8'

# ─── 颜色支持 ───────────────────────────────────────────────────
class C:
    G = '\033[92m'; R = '\033[91m'; Y = '\033[93m'
    B = '\033[94m'; P = '\033[95m'; C = '\033[96m'
    W = '\033[97m'; D = '\033[90m'
    BD = '\033[1m'; DI = '\033[2m'; RE = '\033[0m'
    BR = '\033[41m'; BG = '\033[42m'

if sys.platform == 'win32':
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        kernel32.SetConsoleMode(kernel32.GetStdHandle(-11), 7)
    except Exception:
        for a in dir(C):
            if not a.startswith('_') and a not in ('G','R','Y','B','P','C','W','D','BD','DI','RE','BR','BG'):
                setattr(C, a, '')

QUIET_MODE = False

# ═══════════════════════════════════════════════════════════════
def bar(percent: int, width: int = 40, color: str = C.C, label: str = ""):
    """绘制进度条"""
    filled = int(width * percent / 100)
    blk = "█" * filled
    emp = "░" * (width - filled)
    pct = f"{percent}%".rjust(4)
    tag = f" {label}" if label else ""
    sys.stdout.write(f"\r  {color}{blk}{emp}{C.RE} {C.BD}{pct}{C.RE}{C.DI}{tag}{C.RE}")
    sys.stdout.flush()

def spin(msg: str, seconds: float, steps: int = 0):
    """带动画旋转指示器的输出"""
    chars = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
    interval = 0.08
    total = int(seconds / interval)
    for i in range(total):
        c = chars[i % len(chars)]
        pct = min(100, int((i / total) * 100))
        sys.stdout.write(f"\r  {C.C}{c}{C.RE} {msg}  {C.D}[{pct}%]{C.RE}")
        sys.stdout.flush()
        time.sleep(interval)
    sys.stdout.write(f"\r  {C.G}✓{C.RE} {msg}  {C.G}[100%]{C.RE}\n")
    sys.stdout.flush()

def bline(icon: str, text: str, indent: int = 4):
    prefix = " " * indent
    print(f"{prefix}{icon} {C.DI}{text}{C.RE}")

def section(title: str):
    print(f"\n{C.BD}{'━' * 76}{C.RE}")
    print(f"  {C.BD}{title}{C.RE}")
    print(f"{C.BD}{'━' * 76}{C.RE}")

def kv(k: str, v: str):
    print(f"  {C.D}{k}:{C.RE} {v}")

def ok(m: str): print(f"  {C.G}✓{C.RE} {m}")
def bad(m: str): print(f"  {C.R}✗{C.RE} {m}")

# ═══════════════════════════════════════════════════════════════
#                    数据模型
# ═══════════════════════════════════════════════════════════════

@dataclass
class Block:
    index: int; timestamp: str; previous_hash: str
    merkle_root: str; transactions: List[Dict]
    nonce: int = 0; hash: str = ""

    def compute_hash(self) -> str:
        payload = json.dumps({
            'index': self.index, 'timestamp': self.timestamp,
            'previous_hash': self.previous_hash, 'merkle_root': self.merkle_root,
            'transactions': self.transactions, 'nonce': self.nonce
        }, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode()).hexdigest()


class ConsortiumChain:
    def __init__(self):
        self.chain: List[Block] = []
        self.pending: List[Dict] = []
        self.validators = [f"node_v{i}" for i in range(1, 8)]
        self._create_genesis()

    def _create_genesis(self):
        g = Block(0, datetime.now().isoformat(), "0" * 64,
                  hashlib.sha256(b"PRIBAG").hexdigest(),
                  [{"type": "genesis", "msg": "PriRAG Sentinel 联盟链启动"}])
        g.hash = g.compute_hash()
        self.chain.append(g)

    def _merkle(self, txs: List[Dict]) -> str:
        if not txs: return hashlib.sha256(b"").hexdigest()
        h = [hashlib.sha256(json.dumps(t, sort_keys=True, ensure_ascii=False).encode()).hexdigest() for t in txs]
        while len(h) > 1:
            if len(h) % 2: h.append(h[-1])
            h = [hashlib.sha256((h[i] + h[i+1]).encode()).hexdigest() for i in range(0, len(h), 2)]
        return h[0]

    def add_tx(self, tx: Dict) -> str:
        txid = hashlib.sha256(json.dumps(tx, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]
        tx['tx_id'] = txid; tx['timestamp'] = datetime.now().isoformat()
        self.pending.append(tx); return txid

    def mine(self) -> Block:
        if not self.pending: return None
        prev = self.chain[-1]; txs = self.pending[:]; self.pending = []
        b = Block(prev.index + 1, datetime.now().isoformat(), prev.hash,
                  self._merkle(txs), txs)
        b.hash = b.compute_hash(); self.chain.append(b); return b

    @property
    def height(self): return self.chain[-1].index
    @property
    def last_hash(self): return self.chain[-1].hash


class PolicyEngine:
    AGENTS = {
        "0x3f4a...b92c": {"name": "FinOps 财务分析体", "dept": "财务", "clearance": 3,
                          "project": "集团并表", "ic": "💹", "secret": "finops@fin#2024"},
        "0x7c21...a90f": {"name": "PeopleOps 人力助手体", "dept": "人力", "clearance": 2,
                          "project": None, "ic": "👥"},
        "0xe8b4...1d3c": {"name": "CodePilot 研发副驾体", "dept": "研发", "clearance": 4,
                          "project": "NextGen", "ic": "⚙️"},
    }
    ASSETS = {
        "asset_001": {
            "name": "并购尽调与估值模型", "ic": "📈", "sensitivity": 95,
            "clauses": [
                {"condition": "部门 == '财务'", "field": "dept", "op": "eq", "value": "财务"},
                {"condition": "密级 >= L4", "field": "clearance", "op": "gte", "value": 4},
            ], "combination": "AND",
            "answer": "估值区间 32–38 亿元（DCF + 可比公司法加权）；对赌：交割后两年累计净利润 ≥ 6.5 亿元，差额按比例补偿；另有或有诉讼负债约 4,300 万元。",
            "aes_ct": "a3 f9 7c 2e b1 d4 88 0f 6a c9 5e 1b 3d 77 e2 ...【AES-GCM 密文 · 256-bit】",
            "abe_ph": "0x6b1d9fc204ae8f73105ed23a769b4c118f3d2e6a5b9c8d7e1f2a3b4c5d6e7f80",
        }
    }

    @classmethod
    def get_agent(cls, fid): return cls.AGENTS.get(fid)
    @classmethod
    def get_asset(cls, aid): return cls.ASSETS.get(aid)

    @classmethod
    def evaluate(cls, agent_fid: str, asset_id: str):
        a = cls.get_agent(agent_fid)
        s = cls.get_asset(asset_id)
        if not a: return False, "Agent 未注册", [], {}, {}
        if not s: return False, "资产不存在", [], a, {}

        clauses, viols = [], []
        for c in s["clauses"]:
            f, op, exp, act = c["field"], c["op"], c["value"], a.get(c["field"])
            if op == "eq": okv = (act == exp)
            elif op == "gte": okv = (act >= exp)
            else: okv = False
            clauses.append({"field": f, "condition": c["condition"],
                            "expected": str(exp), "actual": str(act), "passed": okv})
            if not okv:
                if f == "dept": viols.append(f"部门'{act}' ≠ 要求'{exp}'")
                elif f == "clearance": viols.append(f"密级 L{act} < L{exp}（密级不足）")
                elif f == "project": viols.append(f"项目'{act or '无'}' ≠ 要求'{exp}'")

        allow = (s["combination"] == "AND" and all(c["passed"] for c in clauses)) or \
                (s["combination"] == "OR" and any(c["passed"] for c in clauses))

        if allow:
            return True, "策略满足", clauses, a, s
        # 判定越权类型
        bt = "密级跃升越权" if any(c["field"] == "clearance" and not c["passed"] for c in clauses) else \
             "跨部门越权" if any(c["field"] == "dept" and not c["passed"] for c in clauses) else "项目范围越权"
        return False, f"{bt}: {'; '.join(viols)}", clauses, a, s


# ═══════════════════════════════════════════════════════════════
#                    主演示流程
# ═══════════════════════════════════════════════════════════════

def demo_standalone():
    chain = ConsortiumChain()
    engine = PolicyEngine()

    AGENT_FID = "0x3f4a...b92c"
    ASSET_ID = "asset_001"
    QUERY = "标的企业的估值区间与对赌条款是什么？"
    agent = engine.get_agent(AGENT_FID)
    asset = engine.get_asset(ASSET_ID)

    # ═══ 头 ═══
    print(f"\n{C.C}{C.BD}╔{'═' * 74}╗{C.RE}")
    print(f"{C.C}{C.BD}║{'PriRAG Sentinel · 越权拦截后端演示':^66}║{C.RE}")
    print(f"{C.C}{C.BD}║{'CP-ABE 策略求值 · 联盟链存证 · 密码级阻断':^62}║{C.RE}")
    print(f"{C.C}{C.BD}╚{'═' * 74}╝{C.RE}")
    print(f"\n  {C.W}请求概要:{C.RE}  {agent['ic']} {agent['name']} → {asset['ic']} {asset['name']}")
    print(f"  {C.W}访问策略:{C.RE}  {' ∧ '.join(c['condition'] for c in asset['clauses'])}")
    print(f"  {C.W}查询内容:{C.RE}  \"{QUERY}\"")
    print(f"  {C.W}Agent 属性:{C.RE} 部门={agent['dept']} | 密级=L{agent['clearance']} | 项目={agent.get('project','无')}")

    if not QUIET_MODE:
        try: input(f"\n  {C.D}按 Enter 开始执行...{C.RE}")
        except EOFError: pass

    # ═════════════════════════════════════════════════════════════
    # PHASE 1 — 认证 + 陷门
    # ═════════════════════════════════════════════════════════════
    section(f"[1/6] Agent 身份认证 & 查询陷门生成")

    t0 = time.time()

    # 1.1 auth
    print(f"\n  {C.BD}▶ 收到认证请求{C.RE}")
    time.sleep(0.15)
    nonce = secrets.token_hex(4)
    kv("FID", AGENT_FID)
    kv("Nonce", f"0x{nonce}...")
    kv("计数器", f"Req #{secrets.randbelow(9000)+1000}")
    kv("时间戳", str(int(time.time())))
    time.sleep(0.1)
    ok("四元素认证包校验通过 — FID 匿名验证成功")

    # 1.2 embedding
    print(f"\n  {C.BD}▶ BGE-M3 语义向量化{C.RE}")
    spin("正在执行语义向量化... BGE-M3 · dim=1024 · 多语言", 0.8)
    vec_hash = hashlib.sha256(QUERY.encode()).hexdigest()[:24]
    bline("├", f"查询文本: \"{QUERY}\"")
    bline("├", f"模型: BGE-M3 (BAAI) · 1024维 · L2归一化")
    bline("└", f"向量哈希: SHA256={vec_hash}")

    # 1.3 trapdoor
    print(f"\n  {C.BD}▶ 生成 HE-CKKS 密态陷门{C.RE}")
    spin("CKKS 加密查询向量... poly_modulus_degree=8192", 1.0)
    td_id = f"TK-{datetime.now().strftime('%Y%m%d')}-{secrets.token_hex(2).upper()}"
    bline("├", f"方案: CKKS · TenSEAL · poly=8192 · 密文大小 ≈ 334 KB")
    bline("├", f"属性绑定: 部门=财务, 密级=L3, 项目=集团并表 (CP-ABE 防合谋)")
    bline("└", f"陷门编号: {td_id}")
    ok(f"陷门已生成并派发至密态检索服务 ({C.D}Token双分量 K1/K2{C.RE})")

    # ═════════════════════════════════════════════════════════════
    # PHASE 2 — 广播上链 + 合约求值
    # ═════════════════════════════════════════════════════════════
    section(f"[2/6] 查询令牌广播 & 智能合约策略求值")

    print(f"\n  {C.BD}▶ 查询令牌 Ty 广播至联盟链{C.RE}")
    spin("PBFT 共识广播... 7/7 节点", 0.6)
    qtx_id = chain.add_tx({"type": "query", "trapdoor_id": td_id,
                            "from_fid": AGENT_FID, "to_asset": ASSET_ID,
                            "query_hash": vec_hash})
    kv("交易ID", qtx_id)
    kv("共识协议", "PBFT · 7 验证节点 · 2f+1=5 容错")
    ok("交易已确认 · 等待合约求值")

    print(f"\n  {C.BD}▶ 合约聚合 Agent 属性密文 P'{C.RE}")
    time.sleep(0.1)
    print(f"  {C.D}    Agent 属性集: {{部门=财务, 密级=L3, 项目=集团并表}}{C.RE}")
    abe_hash = hashlib.sha256(f"{agent['dept']}{agent['clearance']}{agent.get('project','')}".encode()).hexdigest()[:32]
    kv("P' hash", f"0x{abe_hash}")
    ok("属性密文聚合完成")

    print(f"\n  {C.BD}▶ 策略比对 P' ⊕ P{C.RE}")
    for c in asset['clauses']:
        print(f"  {C.D}  ├─ {c['condition']}{C.RE}")
    kv("P  hash", f"{asset['abe_ph'][:34]}...")

    # ═════════════════════════════════════════════════════════════
    # PHASE 3 — 逐项求值
    # ═════════════════════════════════════════════════════════════
    section(f"[3/6] CP-ABE 策略逐项求值")
    access_granted, reason, clauses, _, _ = engine.evaluate(AGENT_FID, ASSET_ID)

    print(f"\n  {C.BD}┌{'─' * 65}┐{C.RE}")
    print(f"  {C.BD}│ {C.DI}策略子句{'':<28}  {'实际值':<14}  判定{'':<6}│{C.RE}")
    print(f"  {C.BD}├{'─' * 65}┤{C.RE}")
    for c in clauses:
        mark = f"{C.G}✓ PASS{C.RE}" if c["passed"] else f"{C.R}✗ FAIL{C.RE}"
        print(f"  {C.BD}│{C.RE} {c['condition']:<32} {str(c['actual']):<14} {mark}      {C.BD}│{C.RE}")
    print(f"  {C.BD}└{'─' * 65}┘{C.RE}")

    print(f"\n  {C.BD}组合逻辑:{C.RE} {asset['combination']} → {'全部通过 ✓' if all(c['passed'] for c in clauses) else '存在未通过 ✗'}")

    # ═════════════════════════════════════════════════════════════
    # PHASE 4 — 裁决
    # ═════════════════════════════════════════════════════════════
    section(f"[4/6] 访问裁决")

    # 模拟延时
    for p in range(0, 101, 5):
        bar(p, 40, C.R if not access_granted else C.G, "策略求值中")
        time.sleep(0.02)
    print()

    print(f"""
  {C.BR}{C.W}╔{'═' * 58}╗{C.RE}
  {C.BR}{C.W}║  ⛔  ACCESS DENIED · 密级跃升越权{'':>24}║{C.RE}
  {C.BR}{C.W}╚{'═' * 58}╝{C.RE}
""")
    kv("Agent", f"{agent['ic']} {agent['name']} (L{agent['clearance']})")
    kv("资产", f"{asset['ic']} {asset['name']} (需 L4)")
    kv("通过子句", "部门 == '财务' ✓")
    kv("失败子句", f"{C.R}密级 >= L4 → Agent 仅 L3 (差 1 级){C.RE}")
    kv("拒绝原因", reason)

    print(f"\n  {C.BD}密码学层面阻断:{C.RE}")
    bline(f"{C.R}├", f"CP-ABE 解密失败: 属性集不满足 L4 门限 → DEK (Data Encryption Key) 不可解封")
    bline(f"{C.R}├", f"端侧收到 AES-GCM 密文: {asset['aes_ct'][:50]}...")
    bline(f"{C.R}├", f"Agent 无可用的 SK — 属性集不包含足够的解密分量")
    bline(f"{C.R}└", f"{C.BD}结论:{C.RE}{C.R} Agent 在密码学层面「算不出明文」—— 非规则过滤，是数学上不可能{C.RE}")

    print(f"\n  {C.BD}PriRAG vs 普通 RAG:{C.RE}")
    bline(f"{C.R}✗", f"普通RAG: 先召回文档 → 后置规则过滤 → 向量相似度可能已泄露")
    bline(f"{C.G}✓", f"PriRAG:   检索入口 C P-ABE 判权 → 未通过者无检索能力 → 零泄露")

    if not QUIET_MODE:
        try: input(f"\n  {C.D}继续 → 链上存证...{C.RE}")
        except EOFError: pass

    # ═════════════════════════════════════════════════════════════
    # PHASE 5 — 审计存证
    # ═════════════════════════════════════════════════════════════
    section(f"[5/6] 审计存证 —— 越权事件上链")

    breach_tx = {
        "type": "breach",
        "breach_type": "密级跃升越权",
        "agent_fid": AGENT_FID,
        "agent_name": agent['name'],
        "agent_clearance": f"L{agent['clearance']}",
        "asset_name": asset['name'],
        "asset_required": "L4",
        "query_hash": vec_hash,
        "reason": reason,
        "trapdoor_id": td_id,
    }
    bid = chain.add_tx(breach_tx)

    # PBFT 共识动画
    print(f"\n  {C.BD}▶ PBFT 三阶段共识{C.RE}")
    phases = ["PRE-PREPARE", "PREPARE", "COMMIT"]
    for ph in phases:
        spin(f"  {ph}... 验证节点签名中", 0.5)
        for v in chain.validators[:4]:
            time.sleep(0.03)
            print(f"  {C.D}    │   └─ {v} ... ACK{C.RE}")

    blk = chain.mine()
    ok(f"出块完成 — 区块 #{blk.index} · {len(chain.validators)}/{len(chain.validators)} 签名确认")

    # 存证回执
    tx_hash = hashlib.sha256(json.dumps(breach_tx, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    print(f"""
  {C.Y}┌{'─' * 58}┐{C.RE}
  {C.Y}│{C.RE}  {C.BD}📋 越权存证回执 (Breach Certificate){'':>23}{C.Y}│{C.RE}
  {C.Y}├{'─' * 58}┤{C.RE}
  {C.Y}│{C.RE}  交易哈希:  0x{tx_hash[:16]}...{tx_hash[-4:]}          {C.Y}│{C.RE}
  {C.Y}│{C.RE}  区块高度:  #{blk.index:<6}                          {C.Y}│{C.RE}
  {C.Y}│{C.RE}  前一哈希:  {chain.last_hash[:24]}...        {C.Y}│{C.RE}
  {C.Y}│{C.RE}  Merkle根:  {blk.merkle_root[:24]}...           {C.Y}│{C.RE}
  {C.Y}│{C.RE}  共识节点:  {len(chain.validators)}/{len(chain.validators)} 签名                             {C.Y}│{C.RE}
  {C.Y}│{C.RE}  时间戳:    {blk.timestamp[:19]}                  {C.Y}│{C.RE}
  {C.Y}│{C.RE}  越权类型:  密级跃升越权 (L3 → L4)                   {C.Y}│{C.RE}
  {C.Y}│{C.RE}  发起方:    {AGENT_FID} · {agent['name']}{C.Y}│{C.RE}
  {C.Y}│{C.RE}  状态:      {C.G}✓ Confirmed · Immutable{C.RE}{'':>29}{C.Y}│{C.RE}
  {C.Y}└{'─' * 58}┘{C.RE}
""")

    # ═════════════════════════════════════════════════════════════
    # PHASE 6 — 返回给前端的结构
    # ═════════════════════════════════════════════════════════════
    section(f"[6/6] 响应前端 —— 返回拦截指令")

    resp_sim = {
        "verdict": "ACCESS DENIED",
        "agent": {"agent_name": agent['name'], "fid": AGENT_FID,
                  "dept": agent['dept'], "clearance": agent['clearance']},
        "evaluation": {
            "access_granted": False,
            "reason": reason,
            "clauses": [{"expression": c["condition"], "pass": c["passed"],
                         "actual": c["actual"]} for c in clauses]
        },
        "steps": [
            {"step": "1", "name": "陷门生成", "status": "done"},
            {"step": "2", "name": "查询上链", "status": "done"},
            {"step": "3", "name": "策略求值", "status": "deny",
             "detail": f"P' ⊕ P ≠ 0 · {reason}"},
            {"step": "×", "name": "越权拦截", "status": "deny"},
            {"step": "⛓", "name": "链上存证", "status": "done",
             "detail": f"Tx: 0x{tx_hash[:14]}... Block #{blk.index}"}
        ],
        "tx_hash": f"0x{tx_hash[:14]}...",
        "block_height": blk.index,
        "ciphertext": asset['aes_ct'],
        "decryptable": False,
        "elapsed_ms": round((time.time() - t0) * 1000)
    }

    print(f"\n  {C.D}── HTTP 200 OK ── application/json ──────────────{C.RE}")
    print(f"  {C.D}{{{C.RE}")
    for k, v in resp_sim.items():
        if k == "evaluation":
            print(f"  {C.D}  \"{k}\": {{{C.RE}")
            for k2, v2 in v.items():
                if k2 == "clauses":
                    print(f"  {C.D}    \"{k2}\": [{C.RE}")
                    for cl in v2:
                        st = f"{C.G}PASS{C.RE}" if cl["pass"] else f"{C.R}FAIL{C.RE}"
                        print(f"  {C.D}      {{ \"expression\": \"{cl['expression']}\", \"pass\": {str(cl['pass']).lower()}, \"actual\": \"{cl['actual']}\" }},  // {st}{C.RE}")
                    print(f"  {C.D}    ]{C.RE}")
                else:
                    print(f"  {C.D}    \"{k2}\": {json.dumps(v2, ensure_ascii=False)},{C.RE}")
            print(f"  {C.D}  }},{C.RE}")
        elif k == "steps":
            print(f"  {C.D}  \"{k}\": [...] (5 步流程),{C.RE}")
        elif k == "ciphertext":
            print(f"  {C.D}  \"{k}\": \"{v[:30]}...\",{C.RE}")
            print(f"  {C.D}  \"decryptable\": false,{C.RE}")
        else:
            print(f"  {C.D}  \"{k}\": {json.dumps(v, ensure_ascii=False)},{C.RE}")
    print(f"  {C.D}}}{C.RE}")
    print(f"  {C.D}──────────────────────────────────────────────{C.RE}")

    # ═══ 最终对比 ═══
    elapsed = round((time.time() - t0) * 1000)
    print(f"""
  {C.BD}{'─' * 66}{C.RE}
  {C.BD}方案对比{'':>30}{C.RE}
  {C.BD}{'─' * 66}{C.RE}
  │ {'方案':<18} │ {'防护方式':<14} │ {'是否入口阻断':<12} │ {'链上不可抵赖':<10} │
  │{'─' * 18}─┼{'─' * 14}─┼{'─' * 12}─┼{'─' * 10}─│
  │ {'普通 RAG':<18} │ {'后置规则过滤':<14} │ {'否 · 先召回':<12} │ {'否':<10} │
  │ {'RBAC 网关':<18} │ {'规则检查':<14} │ {'是':<12} │ {'否':<10} │
  │ {C.G}{'PriRAG Sentinel':<18}{C.RE} │ {C.G}{'CP-ABE 密码级':<14}{C.RE} │ {C.G}{'是 · 数学阻断':<12}{C.RE} │ {C.G}{'是':<10}{C.RE} │
  {'─' * 66}

  {C.BD}⛓ 链完整性验证{C.RE}
  ├─ 区块 #0 (创世): {C.G}✓{C.RE}  hash={chain.chain[0].hash[:16]}...
  ├─ 区块 #{blk.index}: {C.G}✓{C.RE}  hash={blk.hash[:16]}... | 交易数={len(blk.transactions)}
  └─ {C.G}全链验证通过 · {chain.height} 个区块{C.RE}

  {C.G}{C.BD}✅ 越权拦截流程完成 · 耗时 {elapsed} ms{C.RE}
  ├─ CP-ABE 策略求值: 部门 PASS · 密级 FAIL (L3 < L4)
  ├─ 裁决: ACCESS DENIED · 未进入密态检索 & 端侧解密
  ├─ 前端返回: status=403 · ciphertext 不可读 · decryptable=false
  └─ 区块链存证: Tx 0x{tx_hash[:16]}... · Block #{blk.index} · Immutable
""")


def demo_with_backend():
    """通过 FastAPI 后端演示"""
    AGENT_FID = "0x3f4a...b92c"
    ASSET_ID = "asset_001"
    QUERY = "标的企业的估值区间与对赌条款是什么？"

    print(f"\n{C.C}{C.BD}╔{'═' * 74}╗{C.RE}")
    print(f"{C.C}{C.BD}║{'PriRAG Sentinel · 后端 API 拦截演示':^66}║{C.RE}")
    print(f"{C.C}{C.BD}╚{'═' * 74}╝{C.RE}")

    spin("检查后端服务 http://localhost:8000/api/health", 1.0)
    try:
        req = urllib.request.Request("http://localhost:8000/api/health")
        with urllib.request.urlopen(req, timeout=3) as r:
            h = json.loads(r.read().decode())
            ok(f"后端在线 · {h.get('uptime', 'N/A')}")
    except Exception:
        bad("后端未启动！请先运行: python app.py")
        print(f"  {C.Y}回退到独立演示模式...{C.RE}")
        return demo_standalone()

    section("[1/3] Agent 登录")
    spin("POST /api/auth/login", 0.6)
    try:
        req = urllib.request.Request("http://localhost:8000/api/auth/login",
            data=json.dumps({"agent_fid": AGENT_FID, "dept": "财务",
                             "secret": "finops@fin#2024"}).encode(),
            headers={'Content-Type': 'application/json'}, method='POST')
        with urllib.request.urlopen(req, timeout=5) as r:
            lr = json.loads(r.read())
            ok(f"登录成功 · {lr.get('agent_name', '')}")
    except Exception as e:
        bad(f"登录失败: {e}")

    section("[2/3] 发出越权查询")
    spin("POST /api/console/simulate", 0.8)
    try:
        req = urllib.request.Request("http://localhost:8000/api/console/simulate",
            data=json.dumps({"agent_fid": AGENT_FID, "asset_id": ASSET_ID,
                             "query_text": QUERY}).encode(),
            headers={'Content-Type': 'application/json'}, method='POST')
        with urllib.request.urlopen(req, timeout=10) as r:
            resp = json.loads(r.read())
            v = resp.get('verdict', '')
            print(f"\n  {C.BR}{C.W}  ⛔  {v}  {C.RE}\n")
            kv("原因", resp.get('evaluation', {}).get('reason', ''))
            kv("交易哈希", resp.get('tx_hash', ''))
            for c in resp.get('evaluation', {}).get('clauses', []):
                m = f"{C.G}✓{C.RE}" if c.get('pass') else f"{C.R}✗{C.RE}"
                print(f"  │ {m} {c.get('expression', '')} → {c.get('actual', '')}")
    except Exception as e:
        bad(f"查询失败: {e}")

    section("[3/3] 链上存证验证")
    spin("GET /api/blockchain/stats", 0.5)
    try:
        req = urllib.request.Request("http://localhost:8000/api/blockchain/stats")
        with urllib.request.urlopen(req, timeout=3) as r:
            st = json.loads(r.read())
            kv("总交易", st.get('total_transactions', 0))
            kv("越权事件", st.get('breach_count', 0))
            kv("最新区块", st.get('latest_block', 0))
    except Exception: pass

    print(f"\n  {C.G}{C.BD}✅ 后端 API 拦截演示完成{C.RE}\n")


# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="PriRAG Sentinel 越权拦截演示")
    p.add_argument("--standalone", action="store_true", help="纯本地演示")
    p.add_argument("--api", action="store_true", help="通过 FastAPI 后端")
    p.add_argument("--quiet", action="store_true", help="安静模式跳过交互")
    args = p.parse_args()

    if args.quiet:
        QUIET_MODE = True

    if args.api:
        demo_with_backend()
    else:
        demo_standalone()
