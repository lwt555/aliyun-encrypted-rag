#!/usr/bin/env python3
"""
verifyPolicy() + issueAccessToken() 完整流程演示

流程:  查询请求 → verifyPolicy(策略验证) → issueAccessToken(令牌签发) → Search(密文检索)

背景：恒远科技集团，三 Agent 查询四个场景。
"""
import sys, os, json, hashlib, secrets, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["PYTHONIOENCODING"] = "utf-8"

from access_policy.access_control import (
    verifyPolicy,
    issueAccessToken,
    serialize_token,
    PolicyVerificationResult,
    AccessToken,
)

from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives import hashes

# ============================================================
# 企业知识库（8 个密文块 + 倒排索引）
# ============================================================
CHUNKS = {
    "chunk_000": {"section": "文档头",   "content": "恒远科技集团 — 内部知识库（仅供授权Agent访问）",
                  "policy": "department:高管 OR department:研发 OR department:财务 OR department:人力"},
    "chunk_001": {"section": "1.公司概况","content": "恒远科技集团成立于2014年，总部深圳南山科技园，注册资本8000万元。",
                  "policy": "department:高管 OR department:研发 OR department:财务 OR department:人力"},
    "chunk_002": {"section": "2.产品技术","content": "恒远AI中台V5.0，多模型编排+联邦学习+知识图谱，获12项发明专利。",
                  "policy": "department:研发 AND clearance>=1"},
    "chunk_003": {"section": "3.财务数据","content": "全年营收18.6亿元，净利润3.72亿元，研发投入4.65亿元。仅限董事会及CFO。",
                  "policy": "department:财务 AND clearance>=3"},
    "chunk_004": {"section": "4.人力资源","content": "九级职级P1-P9，薪酬含基本+绩效+分红+期权。P5以上入核心人才池。",
                  "policy": "department:人力 AND clearance>=4"},
    "chunk_005": {"section": "5.信息安全","content": "ISO 27001+等保三级。AES-256-GCM加密，HSM密钥管理，堡垒机审计。",
                  "policy": "department:研发 AND clearance>=3"},
    "chunk_006": {"section": "6.重点项目","content": "恒睿AI-Native项目，200+AI Agent并行。智慧政务二期合同4.2亿。",
                  "policy": "department:高管 AND clearance>=4"},
    "chunk_007": {"section": "7.合规法务","content": "遵循数据安全法、个人信息保护法。跨境传输通过网信办安全评估。",
                  "policy": "department:高管 AND clearance>=3"},
}

INVERTED = {}
for cid, c in CHUNKS.items():
    for kw in c["content"].replace("。", " ").replace("，", " ").replace("、", " ").split():
        kw = kw.strip().rstrip(".;,，。、")
        if len(kw) >= 2:
            INVERTED.setdefault(kw, []).append(cid)

AGENTS = {
    "财务审计Agent":  {"fid": "fe7c8d9168bcd448", "dept": "财务", "level": 3, "project": "并购尽调"},
    "研发工程师Agent": {"fid": "0ef89645972fb828", "dept": "研发", "level": 2, "project": "NextGen"},
    "高管秘书Agent":   {"fid": "ab964e7d46a44194", "dept": "高管", "level": 4, "project": "战略规划"},
}

QUERIES = [
    ("财务审计Agent", "营业收入",      "department:财务 AND clearance>=3",   "policy-finance-L3"),
    ("研发工程师Agent","AI中台",        "department:研发 AND clearance>=1",   "policy-rd-L1"),
    ("高管秘书Agent",  "新加坡",       "department:高管 AND clearance>=4",   "policy-csuite-L4"),
    ("高管秘书Agent",  "薪酬",         "department:人力 AND clearance>=4",   "policy-hr-L4"),
]


def main():
    print()
    print("=" * 70)
    print("  verifyPolicy() + issueAccessToken() 全流程演示")
    print("  恒远科技集团 · 加密知识库 · 访问控制")
    print("=" * 70)

    master_key = secrets.token_bytes(32)

    for idx, (agent_name, keyword, policy_expr, policy_id) in enumerate(QUERIES, 1):
        ag = AGENTS[agent_name]

        print()
        print("=" * 70)
        print(f"  场景 Q{idx}: {agent_name} 查询 \"{keyword}\"")
        print("=" * 70)

        # ===== Step 1: 查询请求对象 =====
        print()
        print("  ┌─────────────────────────────────────────────────────┐")
        print("  │  Step 1: 查询请求 (Query Request)                    │")
        print("  ├─────────────────────────────────────────────────────┤")
        print(f"  │  agent_fid:        {ag['fid']:<28s}│")
        print(f"  │  agent_name:       {agent_name:<28s}│")
        print(f"  │  agent_dept:       {ag['dept']:<28s}│")
        print(f"  │  agent_clearance:  L{ag['level']:<27d}│")
        print(f"  │  agent_project:    {ag['project']:<28s}│")
        print(f"  │  query_keyword:    {keyword:<28s}│")
        print(f"  │  policy_expression:{policy_expr}  │")
        print(f"  │  policy_id:        {policy_id:<28s}│")
        print("  └─────────────────────────────────────────────────────┘")

        # ===== Step 2: verifyPolicy() =====
        print()
        print("  ┌─────────────────────────────────────────────────────┐")
        print("  │  Step 2: verifyPolicy() — 策略验证                   │")
        print("  ├─────────────────────────────────────────────────────┤")

        agent_attrs = {
            "department": ag["dept"],
            "clearance": str(ag["level"]),
            "project": ag["project"],
        }
        result = verifyPolicy(
            agent_attrs=agent_attrs,
            policy_expression=policy_expr,
            policy_id=policy_id,
        )

        print(f"  │  policy_id:        {result.policy_id:<28s}│")
        print(f"  │  policy_expression: {result.policy_expression}│")
        print(f"  │  access_granted:   {str(result.access_granted):<28s}│")
        print(f"  │  reason:           {result.reason[:45]:<45s}│")
        print(f"  │                                                     │")
        print(f"  │  逐条件评估:                                        │")
        for c in result.clauses:
            status = "[OK] 通过" if c["pass"] else "[FAIL] 拒绝"
            print(f"  │    {status:12s} {c['expression']:<30s} 实际={c['actual']}")
        print(f"  │  verified_at:      {result.verified_at:<28s}│")
        print("  └─────────────────────────────────────────────────────┘")

        # ===== Step 3: issueAccessToken() =====
        print()
        print("  ┌─────────────────────────────────────────────────────┐")
        print("  │  Step 3: issueAccessToken() — 令牌签发              │")
        print("  ├─────────────────────────────────────────────────────┤")

        _, token = issueAccessToken(
            agent_fid=ag["fid"],
            keyword=keyword,
            agent_attrs=agent_attrs,
            policy_expression=policy_expr,
            policy_id=policy_id,
            master_key=master_key,
        )

        if token:
            ser = serialize_token(token)
            print(f"  │  [OK] 策略验证通过 → 令牌已签发                    │")
            print(f"  │  token_id:         {ser['token_id']:<28s}│")
            print(f"  │  K1 (标签派生):    {ser['K1_hex'][:20]}...              │")
            print(f"  │  K2 (块解密):      {ser['K2_hex'][:20]}...              │")
            print(f"  │  trapdoor_label:   {ser['trapdoor_label_hex']:<28s}│")
            print(f"  │  ttl:              {ser['ttl_seconds']}s                                  │")
            print(f"  │  status:           {ser['status']:<28s}│")
            print(f"  │  issued_at:        {ser['issued_at']:<28s}│")
            print("  └─────────────────────────────────────────────────────┘")

            # ===== Step 4: Search (模拟) =====
            print()
            print("  ┌─────────────────────────────────────────────────────┐")
            print("  │  Step 4: Search(edb, token) — 密文检索               │")
            print("  ├─────────────────────────────────────────────────────┤")
            # 用令牌中的陷门标签在倒排索引中查找
            label_hex = token.trapdoor_label.hex()
            hits = INVERTED.get(keyword, [])
            print(f"  │  陷门标签 l:       {label_hex:<28s}│")
            print(f"  │  D[l] 命中:        {len(hits)} 个密文块                       │")
            for cid in hits:
                ch = CHUNKS[cid]
                ch_pol = ch["policy"]
                # 验证每块的策略
                ch_result = verifyPolicy(agent_attrs, ch_pol, cid)
                if ch_result.access_granted:
                    print(f"  │    [OK] {cid} [{ch['section']}] → {ch['content'][:50]}...")
                else:
                    print(f"  │    [DENY] {cid} [{ch['section']}] → ABE权限不足，不解密")
            if not hits:
                print(f"  │    (无匹配块)                                    │")
            print("  └─────────────────────────────────────────────────────┘")
        else:
            print(f"  │  [DENY] 策略验证不通过 → 拒绝签发令牌             │")
            print(f"  │  reason: {result.reason[:50]:<50s}│")
            print("  └─────────────────────────────────────────────────────┘")

    # ===== 汇总 =====
    print()
    print("=" * 70)
    print("  汇总: verifyPolicy() + issueAccessToken() 结构图")
    print("=" * 70)
    print()
    print("  ┌─────────────────────────────────────────────────────────────┐")
    print("  │  函数调用链                                                  │")
    print("  │                                                             │")
    print("  │  Client                             Server                  │")
    print("  │  ──────                             ──────                  │")
    print("  │  query(keyword)                                              │")
    print("  │      │                                                      │")
    print("  │      ├─ verifyPolicy(agent_attrs, policy_expr)               │")
    print("  │      │     ├─ PolicyParser.parse() → 策略树                 │")
    print("  │      │     ├─ PolicyParser.evaluate() → 叶子判定            │")
    print("  │      │     ├─ 逐条件子句收集                                 │")
    print("  │      │     └─ return PolicyVerificationResult               │")
    print("  │      │                                                      │")
    print("  │      ├─ if NOT access_granted:                              │")
    print("  │      │     return 拒绝 + 区块链存证(breach)                 │")
    print("  │      │                                                      │")
    print("  │      └─ if access_granted:                                  │")
    print("  │            issueAccessToken(agent_fid, keyword)              │")
    print("  │              ├─ HKDF-SHA256(MSK, \"prf:01:\"||kw) → K1       │")
    print("  │              ├─ HKDF-SHA256(MSK, \"prf:02:\"||kw) → K2       │")
    print("  │              ├─ trapdoor_l = PRF(K1, 0x00)                  │")
    print("  │              └─ return AccessToken(K1, K2, label)           │")
    print("  │                                                              │")
    print("  │  Token(K1,K2) ────Search(edb, token)──→                     │")
    print("  │                                         │ D[A[label]]       │")
    print("  │                                         │ 解密块 (K2)       │")
    print("  │                                         │ 提取 ID 列表       │")
    print("  │    ←── Pi2LevResult([id1,...]) ────────                     │")
    print("  │    解密各块 + ABE 权限过滤 → 返回明文结果                    │")
    print("  └─────────────────────────────────────────────────────────────┘")
    print()
    print("  ┌─────────────────────────────────────────────────────────────┐")
    print("  │  合约集成说明 (真实部署时):                                   │")
    print("  │    verifyPolicy()   → 链上合约 verifyPolicy(agentHash,      │")
    print("  │                          policyHash) 验证属性摘要与策略匹配  │")
    print("  │    issueAccessToken() → 链上合约 issueAccessToken(          │")
    print("  │                          agentFid, keywordHash) 签发Token   │")
    print("  │    当前为本地密码学实现 (PolicyParser + HKDF)，与链上接口    │")
    print("  │    完全对齐，迁移时替换底层调用即可。                        │")
    print("  └─────────────────────────────────────────────────────────────┘")
    print()
    print("=" * 70)


if __name__ == "__main__":
    main()
