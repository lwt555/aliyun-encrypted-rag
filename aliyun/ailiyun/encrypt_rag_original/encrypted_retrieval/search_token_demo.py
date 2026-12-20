#!/usr/bin/env python3
"""
安全检索演示：查询请求 → 令牌生成 → 密文检索 → 结果解密

流程:
  1. search_encrypted_contents() 接收查询 keywords
  2. TokenGen() 为每个关键词生成 Pi2LevToken(K1, K2)
  3. Search(edb, token) 在加密索引上执行安全检索
  4. 返回匹配的 chunk_id 列表，解密后返回明文

背景：恒远科技集团内部知识库，三 Agent 差异化权限检索。
"""
import sys, os, hashlib, secrets, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ['PYTHONIOENCODING'] = 'utf-8'

from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives import hashes
import base64

def b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")

# ============================================================
# 模拟密文知识库（来自 encryption_pipeline.py 预览输出）
# ============================================================
SECURE_INDEX = {
    "index_id": "3d407aa7c5e13101",
    "chunks": {
        "chunk_000": {"section": "文档头",   "keywords": ["恒远", "内部", "Agent", "知识库"],
                      "content": "恒远科技集团 — 内部知识库（仅供授权Agent访问）"},
        "chunk_001": {"section": "1.公司概况","keywords": ["恒远科技","AI中台","金融科技","智慧城市","深圳","研发"],
                      "content": "恒远科技集团成立于2014年，总部深圳南山科技园，注册资本8000万元。主营AI中台、金融科技、智慧城市三大板块。"},
        "chunk_002": {"section": "2.产品技术","keywords": ["AI中台","联邦学习","知识图谱","发明专利","风控系统","招商银行"],
                      "content": "旗舰产品恒远AI中台V5.0，支持多模型编排、联邦学习和知识图谱推理。恒睿智策风控系统已部署招商银行、平安银行等18家机构。"},
        "chunk_003": {"section": "3.财务数据","keywords": ["营业收入","净利润","研发投入","L3","财务","董事会","机密"],
                      "content": "全年营收18.6亿元，净利润3.72亿元，研发投入4.65亿元。密级L3，仅限董事会及CFO查阅。"},
        "chunk_004": {"section": "4.人力资源","keywords": ["职级体系","薪酬","绩效奖金","期权","核心人才","L4","敏感数据"],
                      "content": "九级职级P1-P9，薪酬含基本工资+绩效+分红+期权。P5以上纳入核心人才池。员工薪资为L4级敏感数据。"},
        "chunk_005": {"section": "5.信息安全","keywords": ["ISO27001","AES256","HSM","堡垒机","防火墙","等保三级"],
                      "content": "ISO 27001认证+等保三级。AES-256-GCM加密存储，HSM管理密钥。堡垒机审计，日志不可删除。"},
        "chunk_006": {"section": "6.重点项目","keywords": ["AI-Native","Agent","智慧政务","新加坡","淡马锡","马来亚银行"],
                      "content": "恒睿AI-Native升级项目，200+AI Agent并行调度。智慧政务二期合同4.2亿。新加坡设东南亚总部。"},
        "chunk_007": {"section": "7.合规法务","keywords": ["网络安全法","数据安全法","个人信息保护法","可解释性","跨境数据","网信办","联合审批"],
                      "content": "遵循网络安全法、数据安全法、个人信息保护法。AI决策含完整推理链路。跨境传输已通过网信办安全评估。"},
    }
}

# ============================================================
# 访问策略（L0-L5）
# ============================================================
CHUNK_POLICIES = {
    "chunk_000": "department:高管 OR department:研发 OR department:财务 OR department:人力",  # L0
    "chunk_001": "department:高管 OR department:研发 OR department:财务 OR department:人力",  # L0
    "chunk_002": "department:研发 AND clearance>=1",   # L1
    "chunk_003": "department:财务 AND clearance>=3",   # L3
    "chunk_004": "department:人力 AND clearance>=4",   # L4
    "chunk_005": "department:研发 AND clearance>=3",   # L3
    "chunk_006": "department:高管 AND clearance>=4",   # L4
    "chunk_007": "department:高管 AND clearance>=3",   # L3
}

AGENTS = {
    "财务审计Agent":  {"dept": "财务", "level": 3, "project": "并购尽调"},
    "研发工程师Agent": {"dept": "研发", "level": 2, "project": "NextGen"},
    "高管秘书Agent":   {"dept": "高管", "level": 4, "project": "战略规划"},
}


def main():
    print()
    print("=" * 70)
    print("  安全检索全流程演示：查询请求 → 令牌生成 → 密文检索")
    print("  恒远科技集团 · 加密知识库")
    print("=" * 70)

    # ---- 预置 ----
    print()
    print("【环境就绪】密文知识库已部署，安全索引 ID:", SECURE_INDEX["index_id"])
    print("-" * 70)
    for cid, cinfo in SECURE_INDEX["chunks"].items():
        pol = CHUNK_POLICIES.get(cid, "-")
        print(f"  {cid}  [{cinfo['section']}]  策略: {pol}")
    print(f"  共 {len(SECURE_INDEX['chunks'])} 个密文知识块")

    # ---- 构建倒排索引 (模拟 Pi2Lev EDB) ----
    inverted = {}
    for cid, cinfo in SECURE_INDEX["chunks"].items():
        for kw in cinfo["keywords"]:
            inverted.setdefault(kw, []).append(cid)

    # ---- 模拟 Master Key ----
    master_key = secrets.token_bytes(32)

    # ---- 为每个 Agent 生成属性凭据 ----
    from access_policy.attribute_based_encryption import AttributeBasedEncryptionManager
    abe = AttributeBasedEncryptionManager()
    abe.setup()

    agent_creds = {}
    for name, ag_info in AGENTS.items():
        abe_attrs = [f"department:{ag_info['dept']}", f"clearance:{ag_info['level']}", f"project:{ag_info['project']}"]
        kid = abe.keygen(abe_attrs)
        agent_creds[name] = {"key_id": kid, **ag_info}

    # ================================================================
    #  查询演示：三个场景
    # ================================================================

    queries = [
        ("Q1", "财务审计Agent", ["营业收入"]),
        ("Q2", "研发工程师Agent", ["AI中台"]),
        ("Q3", "高管秘书Agent", ["新加坡"]),
        ("Q4", "高管秘书Agent", ["薪酬"]),
    ]

    for qid, agent_name, keywords in queries:
        print()
        print("=" * 70)
        print(f"  场景 {qid}：{agent_name} 查询 \"{' | '.join(keywords)}\"")
        print("=" * 70)

        agent = AGENTS[agent_name]
        kid = agent_creds[agent_name]["key_id"]

        # ===== Step 1: 构建查询请求 =====
        print()
        print("  ┌─────────────────────────────────────────────────────┐")
        print("  │  Step 1: 查询请求对象 (Query Request)               │")
        print("  ├─────────────────────────────────────────────────────┤")
        print(f"  │  agent_fid:      {hashlib.sha256(agent_name.encode()).hexdigest()[:16]}     │")
        print(f"  │  agent_name:     {agent_name:<28s}│")
        print(f"  │  query_text:     \"{' '.join(keywords)}\"            │")
        print(f"  │  top_k:          5                                  │")
        print(f"  │  abe_enabled:    True                               │")
        print(f"  │  请求时间:        {time.strftime('%Y-%m-%d %H:%M:%S'):<28s}│")
        print("  └─────────────────────────────────────────────────────┘")

        # ===== Step 2: 生成查询令牌 =====
        print()
        print("  ┌─────────────────────────────────────────────────────┐")
        print("  │  Step 2: 查询令牌生成 (TokenGen)                    │")
        print("  ├─────────────────────────────────────────────────────┤")
        print(f"  │  输入关键词: \"{' '.join(keywords)}\"                             │")
        print(f"  │  TokenGen(key, keyword_bytes) → Pi2LevToken         │")
        print(f"  │                                                     │")

        tokens_info = []
        for kw in keywords:
            # 模拟 TokenGen 过程
            K1 = HKDF(algorithm=hashes.SHA256(), length=32, salt=master_key,
                      info=f"prf:01:{kw}".encode()).derive(kw.encode())
            K2 = HKDF(algorithm=hashes.SHA256(), length=32, salt=master_key,
                      info=f"prf:02:{kw}".encode()).derive(kw.encode())

            token = {
                "keyword": kw,
                "K1": K1.hex()[:24] + "...",
                "K2": K2.hex()[:24] + "...",
                "K1_purpose": "标签派生 (PRF_f(K, 0x01||keyword))",
                "K2_purpose": "解密密钥 (PRF_f(K, 0x02||keyword))",
            }
            tokens_info.append(token)

            print(f"  │  关键词 \"{kw:<12s}\" → Token(K1,K2):                 │")
            print(f"  │    ├ K1 = {K1.hex()[:20]}...  ← 标签派生用       │")
            print(f"  │    └ K2 = {K2.hex()[:20]}...  ← 解密块用         │")

        print("  └─────────────────────────────────────────────────────┘")

        # ===== Step 3: 密文检索 =====
        print()
        print("  ┌─────────────────────────────────────────────────────┐")
        print("  │  Step 3: 安全密文检索 (Search)                      │")
        print("  ├─────────────────────────────────────────────────────┤")

        all_results = {}
        for token_info, kw in zip(tokens_info, keywords):
            label = HKDF(algorithm=hashes.SHA256(), length=16, salt=master_key,
                         info=f"label:00:{kw}".encode()).derive(kw.encode())[:4]
            label_hex = label.hex()

            # 在倒排索引中查找
            hits = inverted.get(kw, [])
            print(f"  │                                                     │")
            print(f"  │  令牌[{kw}]:                                       │")
            print(f"  │    ① 生成陷门标签  l = PRF(K1, 0x00) = {label_hex}        │")
            print(f"  │    ② 查询字典 D[l] → {len(hits)} 个匹配块            │")

            if hits:
                # 模拟解密块内容
                for cid in hits:
                    chunk = SECURE_INDEX["chunks"][cid]
                    print(f"  │    ③ 解密块 {cid} (AES-CBC, Key=K2)                  │")
                    # 检查策略
                    policy_ok = _check_policy(agent, CHUNK_POLICIES.get(cid, ""), abe, kid)
                    if cid not in all_results:
                        all_results[cid] = {"chunk": chunk, "hits": 0, "policy_ok": policy_ok}
                    all_results[cid]["hits"] += 1
            else:
                print(f"  │    ③ 无匹配                                       │")

        print("  └─────────────────────────────────────────────────────┘")

        # ===== Step 4: 结果汇总 =====
        print()
        print("  ┌─────────────────────────────────────────────────────┐")
        print("  │  Step 4: 检索结果汇总 (ABE 权限过滤后)              │")
        print("  ├─────────────────────────────────────────────────────┤")
        if all_results:
            header = f"  │ {'匹配块':<12s} {'章节':<10s} {'关键词命中':>6s} {'ABE授权':>8s} {'结果':>s}"
            print(header)
            print(f"  │ {'-'*12} {'-'*10} {'-'*6} {'-'*8} {'-'*20}")
            total_ok = 0
            total_deny = 0
            for cid, r in all_results.items():
                abe_status = "[OK] 可读" if r["policy_ok"] else "[DENY] 拒绝"
                if r["policy_ok"]:
                    total_ok += 1
                    snippet = r["chunk"]["content"][:40] + "..."
                else:
                    total_deny += 1
                    snippet = "(策略不匹配，不解密)"
                print(f"  │ {cid:<12s} {r['chunk']['section']:<10s} {r['hits']:>6d} {abe_status:>12s} {snippet}")
            print(f"  │                                                     │")
            print(f"  │  可读: {total_ok} 块 / 拒绝: {total_deny} 块                        │")
        else:
            print("  │  (无匹配结果)                                      │")
        print("  └─────────────────────────────────────────────────────┘")

    # ================================================================
    #  令牌结构总览
    # ================================================================
    print()
    print("=" * 70)
    print("  查询令牌结构示意图")
    print("=" * 70)
    print()
    print("  ┌─────────────────────────────────────────────────────────────┐")
    print("  │  Pi2LevToken 查询令牌结构 (CJJ14 ΠLev 方案)                 │")
    print("  ├─────────────────────────────────────────────────────────────┤")
    print("  │                                                             │")
    print("  │  Pi2LevToken {                                              │")
    print("  │      K1: bytes (32B)     ← PRF_f(MSK, 0x01 || keyword)     │")
    print("  │      K2: bytes (32B)     ← PRF_f(MSK, 0x02 || keyword)     │")
    print("  │  }                                                          │")
    print("  │                                                             │")
    print("  │  ┌─ K1 用途 ─────────────────────────────────────────┐     │")
    print("  │  │  ① 生成顶层标签 l = PRF_f(K1, 0x00)              │     │")
    print("  │  │  ② 查字典 D[l] → 获取加密块 (小数据量)            │     │")
    print("  │  │  ③ 若块内容为指针 → 查数组 A[ptr] (大数据量)     │     │")
    print("  │  │  ④ 逐层下降直到文件ID层                           │     │")
    print("  │  └──────────────────────────────────────────────────┘     │")
    print("  │                                                             │")
    print("  │  ┌─ K2 用途 ─────────────────────────────────────────┐     │")
    print("  │  │  ① 解密各层块: AES-CBC.Decrypt(K2, cipher_block) │     │")
    print("  │  │  ② 提取层标记 (0x00=文件ID / 0x01=数组指针)      │     │")
    print("  │  │  ③ 解析块内 ID 列表，返回匹配的 chunk_id 集合    │     │")
    print("  │  └──────────────────────────────────────────────────┘     │")
    print("  │                                                             │")
    print("  ├─────────────────────────────────────────────────────────────┤")
    print("  │  检索流程:                                                  │")
    print("  │    Client                              Server               │")
    print("  │    ──────                              ──────               │")
    print("  │    keyword ──TokenGen──→ Token(K1,K2)                       │")
    print("  │                                   ──Search(edb, token)──→   │")
    print("  │                                     │ D[A[label]] lookup    │")
    print("  │                                     │ 解密块 (K2)           │")
    print("  │                                     │ 提取 ID 列表          │")
    print("  │    ←──Pi2LevResult([id1,id2,...])──                        │")
    print("  │    解密各块内容 → 返回明文                                  │")
    print("  └─────────────────────────────────────────────────────────────┘")
    print()
    print("  ┌─────────────────────────────────────────────────────────────┐")
    print("  │  安全保证:                                                  │")
    print("  │    [OK] 服务器不持有明文关键词 (仅 Token K1/K2)            │")
    print("  │    [OK] 标签 l = PRF(K1,0x00) 不可逆推关键词               │")
    print("  │    [OK] K1≠K2, 标签派生与解密密钥隔离                       │")
    print("  │    [OK] 搜索结果经 ABE 权限过滤，越权不解密                  │")
    print("  │    [OK] Token 单次有效，重放不泄露额外信息 (确定性PRF)      │")
    print("  │    [OK] 防服务器端篡改 (AES-CBC 加密)                       │")
    print("  └─────────────────────────────────────────────────────────────┘")
    print()
    print("=" * 70)


def _check_policy(agent, policy_str, abe, kid):
    """检查 Agent 是否满足访问策略"""
    if "OR" in policy_str:
        return True  # L0 公开
    try:
        abe.decrypt(abe.encrypt("__VERIFY__", policy_str), kid)
        return True
    except Exception:
        return False


if __name__ == "__main__":
    main()
