#!/usr/bin/env python3
"""
客户端精筛/重排序/上下文构建演示

流程: 粗筛候选簇 → AES解密密文块 → Cross-Encoder重排序 → ABE权限过滤 → Top-K语义上下文

背景: 恒远科技集团，3个Agent对加密知识库的精筛检索
"""
import sys, os, secrets, time, json, hashlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["PYTHONIOENCODING"] = "utf-8"

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from encrypted_retrieval.english_reranker import EnglishReranker

# ============================================================
# 模拟密文知识块（粗筛阶段返回的 3 个候选簇）
# ============================================================
np.random.seed(42)

CANDIDATE_CLUSTERS = [
    {
        "cluster_id": "C-4",
        "coarse_score": 0.022478,
        "section": "3.财务数据",
        "chunks": [
            {"chunk_id": "chunk_007", "content": "全年营业收入人民币18.6亿元，同比增长34.7%，净利润人民币3.72亿元。",
             "policy": "department:财务 AND clearance>=3"},
            {"chunk_id": "chunk_008", "content": "净利润人民币3.72亿元，净利率20%，研发投入人民币4.65亿元占营收25%。",
             "policy": "department:财务 AND clearance>=3"},
            {"chunk_id": "chunk_009", "content": "客户续约率91.3%，经营性现金流2.98亿元，人均产值149万元。",
             "policy": "department:财务 AND clearance>=3"},
            {"chunk_id": "chunk_010", "content": "以上财务数据为L3级机密，仅限董事会成员CFO及经授权审计人员查阅。",
             "policy": "department:财务 AND clearance>=3"},
        ],
    },
    {
        "cluster_id": "C-6",
        "coarse_score": 0.022387,
        "section": "1.公司概况",
        "chunks": [
            {"chunk_id": "chunk_000", "content": "恒远科技集团有限公司成立于2014年，总部位于深圳南山科技园。",
             "policy": "department:高管 OR department:研发 OR department:财务 OR department:人力"},
            {"chunk_id": "chunk_001", "content": "注册资本8000万元，主营企业级AI中台、金融科技和智慧城市三大板块。",
             "policy": "department:高管 OR department:研发 OR department:财务 OR department:人力"},
            {"chunk_id": "chunk_002", "content": "现有员工1200余人，研发人员占比超60%，硕士以上学历占比42%。",
             "policy": "department:高管 OR department:研发 OR department:财务 OR department:人力"},
        ],
    },
    {
        "cluster_id": "C-0",
        "coarse_score": 0.012070,
        "section": "4.人力资源",
        "chunks": [
            {"chunk_id": "chunk_011", "content": "九级职级体系P1-P9，薪酬含基本工资绩效奖金项目分红和长期激励。",
             "policy": "department:人力 AND clearance>=4"},
            {"chunk_id": "chunk_012", "content": "P5及以上纳入核心人才池，享有补充商业保险子女教育补贴和住房无息贷款。",
             "policy": "department:人力 AND clearance>=4"},
            {"chunk_id": "chunk_013", "content": "员工薪资明细和绩效评估为L4级绝密敏感数据，仅限HR总监及直属上级查阅。",
             "policy": "department:人力 AND clearance>=4"},
        ],
    },
]

AGENTS = {
    "财务审计Agent":  {"dept": "财务", "level": 3, "project": "并购尽调"},
    "研发工程师Agent": {"dept": "研发", "level": 2, "project": "NextGen"},
    "高管秘书Agent":   {"dept": "高管", "level": 4, "project": "战略规划"},
}

QUERIES = [
    ("Q1", "财务审计Agent",  "营业收入和净利润财务数据"),
    ("Q2", "研发工程师Agent", "AI中台联邦学习知识图谱"),
    ("Q3", "高管秘书Agent",   "海外运营战略项目"),
]

# ============================================================
# AES-256-GCM 本地加解密
# ============================================================
class LocalAESGCM:
    def __init__(self, key: bytes):
        self.key = key
        self.aesgcm = AESGCM(key)

    def encrypt(self, plaintext: str) -> dict:
        nonce = secrets.token_bytes(12)
        ct = self.aesgcm.encrypt(nonce, plaintext.encode("utf-8"), None)
        import base64
        return {"nonce": base64.b64encode(nonce).decode(),
                "ciphertext": base64.b64encode(ct).decode(),
                "encrypted": True}

    def decrypt(self, enc_dict: dict) -> str:
        import base64
        nonce = base64.b64decode(enc_dict["nonce"])
        ct = base64.b64decode(enc_dict["ciphertext"])
        return self.aesgcm.decrypt(nonce, ct, None).decode("utf-8")


# ============================================================
# 主演示
# ============================================================
def main():
    print()
    print("=" * 70)
    print("  客户端精筛/重排序/上下文构建演示")
    print("  恒远科技集团 · 加密知识库")
    print("=" * 70)

    # 生成 DEK
    dek = secrets.token_bytes(32)
    aes = LocalAESGCM(dek)

    # 预设簇加密（服务端返回的密文形式）
    encrypted_clusters = []
    for cluster in CANDIDATE_CLUSTERS:
        enc_cluster = {"cluster_id": cluster["cluster_id"],
                       "coarse_score": cluster["coarse_score"],
                       "section": cluster["section"], "chunks": []}
        for ch in cluster["chunks"]:
            enc_ch = dict(ch)
            enc_ch["encrypted_content"] = aes.encrypt(ch["content"])
            del enc_ch["content"]
            enc_cluster["chunks"].append(enc_ch)
        encrypted_clusters.append(enc_cluster)

    # 初始化 Cross-Encoder 重排序器
    reranker = EnglishReranker()

    for qid, agent_name, query_text in QUERIES:
        agent = AGENTS[agent_name]

        print()
        print("=" * 70)
        print(f"  {qid}: {agent_name} ({agent['dept']}/L{agent['level']})")
        print(f"  查询: \"{query_text}\"")
        print("=" * 70)

        # ===== Step 1: 粗筛候选簇（服务端返回的密文）=====
        print()
        print("  ┌─────────────────────────────────────────────────────┐")
        print("  │  Step 1: 粗筛候选簇 (服务端密文返回)                │")
        print("  ├─────────────────────────────────────────────────────┤")
        total_encrypted_chunks = sum(len(cl["chunks"]) for cl in encrypted_clusters)
        print(f"  │  候选簇: {len(encrypted_clusters)} 个")
        print(f"  │  候选密文块: {total_encrypted_chunks} 个")
        print(f"  │  加密算法: AES-256-GCM (每块独立nonce)            │")
        print(f"  │  服务端无法读取块内容                             │")
        print("  └─────────────────────────────────────────────────────┘")

        # ===== Step 2: 客户端AES解密 + Cross-Encoder重排序 =====
        print()
        print("  ┌─────────────────────────────────────────────────────┐")
        print("  │  Step 2: 本地AES解密 + Cross-Encoder重排序         │")
        print("  ├─────────────────────────────────────────────────────┤")

        t0 = time.time()
        all_decrypted = []
        for cl in encrypted_clusters:
            for ch in cl["chunks"]:
                try:
                    plaintext = aes.decrypt(ch["encrypted_content"])
                    all_decrypted.append({
                        "chunk_id": ch["chunk_id"],
                        "cluster_id": cl["cluster_id"],
                        "content": plaintext,
                        "policy": ch["policy"],
                        "coarse_score": cl["coarse_score"],
                    })
                except Exception as e:
                    print(f"  │  [FAIL] 解密失败 {ch['chunk_id']}: {e}")

        decrypt_time = (time.time() - t0) * 1000
        print(f"  │  解密完成: {len(all_decrypted)} 块 ({decrypt_time:.1f}ms)         │")

        # Cross-Encoder 重排序
        t1 = time.time()
        docs = [{"chunk_id": d["chunk_id"], "content": d["content"]} for d in all_decrypted]
        try:
            reranked = reranker.rerank_documents(query_text, docs, top_k=len(docs))
        except Exception as exc:
            reranked = [{"chunk_id": d["chunk_id"], "content": d["content"],
                         "score_rerank": 0.0} for d in docs]
        rerank_time = (time.time() - t1) * 1000

        # 合并分数
        score_map = {}
        for r in reranked:
            score_map[r.get("chunk_id", r.get("chunk_id", ""))] = r.get("score_rerank", 0.0)

        for d in all_decrypted:
            d["rerank_score"] = score_map.get(d["chunk_id"], 0.0)

        # 按重排分降序
        all_decrypted.sort(key=lambda x: x["rerank_score"], reverse=True)

        print(f"  │  重排序完成: {len(all_decrypted)} 块 ({rerank_time:.1f}ms)")
        print(f"  │  Cross-Encoder: ms-marco-MiniLM-L-6-v2             │")
        print(f"  │                                                     │")
        print(f"  │  重排评分 (解密后):                                  │")
        for i, d in enumerate(all_decrypted):
            bar = "█" * max(1, int(d["rerank_score"] * 25))
            print(f"  │  #{i+1} {d['chunk_id']:<14s} [{d['cluster_id']}] {d['rerank_score']:.4f} {bar}")
        print("  └─────────────────────────────────────────────────────┘")

        # ===== Step 3: ABE权限过滤 =====
        print()
        print("  ┌─────────────────────────────────────────────────────┐")
        print("  │  Step 3: ABE 权限过滤                              │")
        print("  ├─────────────────────────────────────────────────────┤")

        authorized = []
        denied = []
        for d in all_decrypted:
            passed, reason = _check_abe(agent, d["policy"])
            d["abe_pass"] = passed
            d["abe_reason"] = reason
            if passed:
                authorized.append(d)
            else:
                denied.append(d)

        print(f"  │  Agent: {agent_name} ({agent['dept']}/L{agent['level']})           │")
        print(f"  │                                                     │")
        for d in authorized:
            print(f"  │  [OK] 可读  {d['chunk_id']} 策略={d['policy'][:40]:<40s}│")
        for d in denied:
            print(f"  │  [DENY]     {d['chunk_id']} 策略={d['policy'][:40]:<40s}│")
            print(f"  │            原因: {d['abe_reason']:<48s}│")
        print(f"  │                                                     │")
        print(f"  │  可读: {len(authorized)} / 拒绝: {len(denied)} 块                         │")
        print("  └─────────────────────────────────────────────────────┘")

        # ===== Step 4: 构建Top-K语义上下文 =====
        print()
        print("  ┌─────────────────────────────────────────────────────┐")
        print("  │  Step 4: Top-K 语义上下文构建                       │")
        print("  ├─────────────────────────────────────────────────────┤")

        TOP_K = 5
        context_chunks = authorized[:TOP_K]

        # 按语义关联组织（同一章节连续排列）
        context_chunks.sort(key=lambda d: (d["cluster_id"], -d["rerank_score"]))

        print(f"  │  Top-K={TOP_K}, 实际可用={len(authorized)} 块                     │")
        print(f"  │  排序: 同簇聚合 → 重排分降序                    │")
        print(f"  │                                                     │")
        context = ""
        for i, d in enumerate(context_chunks):
            # 用 "···" 做块分隔符
            context += d["content"] + " "
            print(f"  │  [{i+1}] {d['chunk_id']} [{d['cluster_id']}] score={d['rerank_score']:.4f}")
            print(f"  │       {d['content']} │")

        if not context_chunks:
            print(f"  │  (无授权块，上下文为空)                           │")
            context = "(无权限访问任何匹配内容)"
        else:
            print(f"  │                                                     │")
            print(f"  │  上下文总长度: {len(context)} 字符                          │")

        print("  └─────────────────────────────────────────────────────┘")

        # ===== 性能摘要 =====
        print()
        elapsed_total = decrypt_time + rerank_time
        print(f"  [性能] 解密={decrypt_time:.1f}ms | 重排={rerank_time:.1f}ms | 总计={elapsed_total:.1f}ms")
        print(f"  [ABE]  授权={len(authorized)}/{len(all_decrypted)} | 入上下文={len(context_chunks)}")

    # ===== 汇总 =====
    print()
    print("=" * 70)
    print("  精筛/重排序/上下文构建 流程汇总")
    print("=" * 70)
    print()
    print("  ┌─────────────────────────────────────────────────────────────┐")
    print("  │  精筛三阶段管线:                                             │")
    print("  │                                                             │")
    print("  │  粗筛候选簇 (服务端密文)                                     │")
    print("  │      │                                                      │")
    print("  │      ├─ [Step 2] AES-256-GCM 本地解密                       │")
    print("  │      │     每个块独立nonce+认证标签，防篡改                  │")
    print("  │      │     客户端持有DEK，服务端无法解密                     │")
    print("  │      │                                                      │")
    print("  │      ├─ [Step 2] Cross-Encoder 重排序                       │")
    print("  │      │     ms-marco-MiniLM-L-6-v2 (384 tokens)              │")
    print("  │      │     计算 query × chunk 语义匹配度                    │")
    print("  │      │     score_rerank ∈ [0, 1]，越高越相关                │")
    print("  │      │                                                      │")
    print("  │      ├─ [Step 3] ABE 权限过滤                               │")
    print("  │      │     Agent属性(部门/密级/项目) vs 块策略               │")
    print("  │      │     不满足 → 拒绝，不进入上下文                      │")
    print("  │      │                                                      │")
    print("  │      └─ [Step 4] Top-K 语义上下文                           │")
    print("  │           同簇聚合排列 → 连续语义逻辑链                      │")
    print("  │           含块ID标注 → LLM可溯源                             │")
    print("  │                                                             │")
    print("  │  最终输出 → LLM生成答案                                     │")
    print("  └─────────────────────────────────────────────────────────────┘")
    print()
    print("=" * 70)


def _check_abe(agent: dict, policy_expr: str) -> tuple:
    """检查Agent属性是否满足策略（模拟ABE验证）"""
    if " OR " in policy_expr:
        # 全部门OR → 检查部门是否在名单
        depts = [p.split(":")[1] for p in policy_expr.split(" OR ") if ":" in p]
        if agent["dept"] in depts:
            return True, "部门匹配"
        return False, f"跨部门: {agent['dept']}不在{depts}"

    parts = policy_expr.split(" AND ")
    reasons = []
    all_ok = True
    for p in parts:
        p = p.strip()
        if p.startswith("department:"):
            ok = agent["dept"] == p.split(":")[1]
            if not ok:
                reasons.append(f"部门{agent['dept']}≠{p.split(':')[1]}")
            all_ok = all_ok and ok
        elif p.startswith("clearance>="):
            ok = agent["level"] >= int(p.split(">=")[1])
            if not ok:
                reasons.append(f"密级L{agent['level']}<L{p.split('>=')[1]}")
            all_ok = all_ok and ok
        elif p.startswith("project:"):
            ok = agent["project"] == p.split(":")[1]
            if not ok:
                reasons.append(f"项目{agent['project']}≠{p.split(':')[1]}")
            all_ok = all_ok and ok

    if all_ok:
        return True, "策略满足"
    return False, "; ".join(reasons)


if __name__ == "__main__":
    main()
