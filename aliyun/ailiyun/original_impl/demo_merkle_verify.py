#!/usr/bin/env python3
"""
verifyMerkle() 检索结果完整性验证演示

流程:
  1. 上传 8 个企业知识块 → 构建 Merkle 树 → 锚定根哈希
  2. 模拟检索返回 3 个 chunk → 附带 Merkle 证明
  3. verifyMerkle() 逐块验证 → CONFIRMED / UNVERIFIED
  4. 模拟篡改攻击 → 验证失败场景
"""
import sys, os, json, hashlib, secrets
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ['PYTHONIOENCODING'] = 'utf-8'

from blockchain_audit.integrity_verifier import (
    build_chunk_merkle_tree,
    verifyMerkle,
    verify_retrieval_results,
    chunk_content_hash,
)

# ============================================================
# 8 个企业知识块 (恒远科技集团)
# ============================================================
CHUNKS = [
    {"chunk_id": "chunk_000", "content": "恒远科技集团内部知识库仅供授权Agent访问",
     "encrypted_content": "AES_enc_00...ab", "section": "文档头"},
    {"chunk_id": "chunk_001", "content": "恒远科技集团成立于2014年总部深圳南山科技园注册资本8000万",
     "encrypted_content": "AES_enc_01...cd", "section": "1.公司概况"},
    {"chunk_id": "chunk_002", "content": "主营企业级AI中台金融科技和智慧城市三大板块员工1200余人",
     "encrypted_content": "AES_enc_02...ef", "section": "1.公司概况"},
    {"chunk_id": "chunk_003", "content": "全年营业收入18.6亿元净利润3.72亿元研发投入4.65亿元",
     "encrypted_content": "AES_enc_03...12", "section": "3.财务数据"},
    {"chunk_id": "chunk_004", "content": "九级职级体系P1-P9薪酬含基本绩效分红期权P5以上核心人才池",
     "encrypted_content": "AES_enc_04...34", "section": "4.人力资源"},
    {"chunk_id": "chunk_005", "content": "ISO27001认证等保三级AES-256-GCM加密HSM密钥管理堡垒机审计",
     "encrypted_content": "AES_enc_05...56", "section": "5.信息安全"},
    {"chunk_id": "chunk_006", "content": "恒睿AI-Native升级项目200+AI Agent并行调度智慧政务4.2亿",
     "encrypted_content": "AES_enc_06...78", "section": "6.重点项目"},
    {"chunk_id": "chunk_007", "content": "遵循数据安全法个人信息保护法跨境传输网信办安全评估联合审批",
     "encrypted_content": "AES_enc_07...90", "section": "7.合规法务"},
]


def main():
    print()
    print("=" * 72)
    print("  verifyMerkle() 检索结果完整性验证演示")
    print("  恒远科技集团 . Merkle 树锚定 . 防篡改验证")
    print("=" * 72)

    # ================================================================
    # Step 1: 上载 → 构建 Merkle 树
    # ================================================================
    print()
    print("  [Step 1] 知识块上载 → 构建 Merkle 树")
    print("  " + "-" * 68)

    anchor = build_chunk_merkle_tree(CHUNKS, asset_id="asset_001", block_height=182450)
    print(f"  Merkle 根哈希:  {anchor['root']}")
    print(f"  叶子节点 (chunks): {anchor['chunk_count']} 个")
    print(f"  锚定时间:       {anchor['anchored_at']}")
    print(f"  锚定区块高度:   #{anchor['block_height']}")

    # 展示每个 chunk 的哈希
    print()
    print(f"  各知识块哈希 (SHA256):")
    for c in CHUNKS:
        h = chunk_content_hash(c["chunk_id"], c["content"], c["encrypted_content"])
        print(f"    {c['chunk_id']:<12s} [{c['section']:<8s}] {h[:16]}...")

    # ================================================================
    # Step 2: 模拟检索 + Merkle 证明
    # ================================================================
    print()
    print("  [Step 2] 模拟检索 3 个结果 + 附带 Merkle 证明")
    print("  " + "-" * 68)

    # 模拟检索命中了 3 个 chunk (002, 003, 005)
    retrieval_results = [
        {"chunk_id": "chunk_002", "content": CHUNKS[2]["content"],
         "relevance_score": 0.9123, "source_asset": "公司概况"},
        {"chunk_id": "chunk_003", "content": CHUNKS[3]["content"],
         "relevance_score": 0.8754, "source_asset": "财务数据"},
        {"chunk_id": "chunk_005", "content": CHUNKS[5]["content"],
         "relevance_score": 0.7891, "source_asset": "信息安全"},
    ]

    for r in retrieval_results:
        cid = r["chunk_id"]
        proof = anchor["proofs"].get(cid, [])
        proof_str = " → ".join(f"{s[:8]}..({d})" for s, d in proof) if proof else "无证明"
        print(f"  {cid} score={r['relevance_score']:.4f}")
        print(f"    内容: {r['content'][:60]}...")
        print(f"    证明: {proof_str}")

    # ================================================================
    # Step 3: verifyMerkle() 逐块验证
    # ================================================================
    print()
    print("  [Step 3] verifyMerkle() 逐块验证")
    print("  " + "-" * 68)

    verified_count = 0
    tainted_count = 0
    for r in retrieval_results:
        cid = r["chunk_id"]
        proof = anchor["proofs"].get(cid, [])
        result = verifyMerkle(
            chunk_id=cid,
            content=r["content"],
            merkle_root=anchor["root"],
            merkle_proof=proof,
            encrypted_content=CHUNKS[[c["chunk_id"] for c in CHUNKS].index(cid)].get("encrypted_content", ""),
        )
        icon = "[OK]" if result["verified"] else "[FAIL]"
        print(f"  {icon} {cid:<14s} status={result['status']:<10s} "
              f"hash={result['chunk_hash']}  {result['reason']}")
        if result["verified"]:
            verified_count += 1
        else:
            tainted_count += 1

    print(f"\n  验证通过: {verified_count} | 未通过: {tainted_count} | 总计: {verified_count + tainted_count}")

    # ================================================================
    # Step 4: 模拟攻击场景
    # ================================================================
    print()
    print("  [Step 4] 模拟篡改攻击 → Merkle 验证检出")
    print("  " + "-" * 68)

    attack_scenarios = [
        ("内容替换", "chunk_003", {
            "chunk_id": "chunk_003",
            "content": "全年营业收入0.01亿元净利润-5亿元这是被篡改后的数据",  # ← 篡改
            "relevance_score": 0.8754, "source_asset": "财务数据",
        }),
        ("证明缺失", "chunk_005", {
            "chunk_id": "chunk_005",
            "content": CHUNKS[5]["content"],  # 内容正确
            "relevance_score": 0.7891, "source_asset": "信息安全",
        }),
        ("ID伪造", "chunk_999", {
            "chunk_id": "chunk_999",         # ← 不存在的 chunk
            "content": "伪造的攻击内容注入系统漏洞",
            "relevance_score": 0.9999, "source_asset": "未知",
        }),
    ]

    for attack_name, cid, fake_result in attack_scenarios:
        proof = anchor["proofs"].get(cid, [])  # chunk_999 无证明
        result = verifyMerkle(
            chunk_id=fake_result["chunk_id"],
            content=fake_result["content"],
            merkle_root=anchor["root"],
            merkle_proof=proof,
            encrypted_content="",
        )
        icon = "[OK]" if result["verified"] else "[FAIL]"
        print(f"  [{attack_name}] {icon} {cid:<14s} {result['status']:<10s}  {result['reason']}")

    # ================================================================
    # Step 5: 批量验证 API 调用格式
    # ================================================================
    print()
    print("  [Step 5] 批量验证输出 (API response 中新增字段)")
    print("  " + "-" * 68)

    # 将所有检索结果注入完整 encrypted_content 以便验证
    enriched_results = []
    for r in retrieval_results:
        cid = r["chunk_id"]
        ec = ""
        for c in CHUNKS:
            if c["chunk_id"] == cid:
                ec = c.get("encrypted_content", "")
                break
        enriched_results.append({**r, "encrypted_content": ec})

    # 同时加入攻击场景中的篡改数据
    enriched_results.extend([
        {"chunk_id": "chunk_003",
         "content": "全年营业收入0.01亿元这是被篡改后的数据",
         "relevance_score": 0.8754, "source_asset": "财务数据",
         "encrypted_content": "AES_enc_fake"},
    ])

    verified = verify_retrieval_results(enriched_results, asset_id="asset_001")

    for r in verified:
        icon = "[OK]" if r.get("merkle_verified") else "[FAIL]"
        print(f"  {icon} {r['chunk_id']:<14s} integrity={r.get('integrity', '?'):<10s} "
              f"verified={r.get('merkle_verified')}  {r.get('merkle_reason', '')}")

    # ================================================================
    # Step 6: Merkle 树可视化
    # ================================================================
    print()
    print("  [Step 6] Merkle 树结构示意")
    print("  " + "-" * 68)

    # 计算各层哈希
    leaf_hashes = []
    for c in CHUNKS:
        h = chunk_content_hash(c["chunk_id"], c["content"], c["encrypted_content"])
        leaf_hashes.append(h)

    # 构建树并打印
    print(f"  Merkle Root = {anchor['root']}")
    print()
    print(f"  L0 (leaves): 8 chunks")
    for i, h in enumerate(leaf_hashes):
        print(f"    [{i}] {h[:12]}...  ({CHUNKS[i]['chunk_id']})")
    print(f"           │                                       │")
    print(f"  L1:   H(L0[0]+L0[1]) = ...  H(L0[6]+L0[7]) = ...")
    print(f"           │                    │")
    print(f"  L2:   H(L1[0]+L1[1]) = ...   ...")
    print(f"           │")
    print(f"  L3:   Root = {anchor['root'][:16]}...  (锚定于 Block #{anchor['block_height']})")

    # ================================================================
    # 总结
    # ================================================================
    print()
    print("=" * 72)
    print("  verifyMerkle() 完整调用链")
    print("=" * 72)
    print()
    print("  上载时:")
    print("    chunks → build_chunk_merkle_tree()")
    print("      → SHA256(chunk_id+content+encrypted_content) per chunk")
    print("      → MerkleTree.build() → root hex")
    print("      → 存储 proofs[chunk_id] = [(sibling, dir), ...]")
    print("      → 锚定 root 到区块链 (block_height)")
    print()
    print("  检索时:")
    print("    retrieval_results → verify_retrieval_results(results, asset_id)")
    print("      → for each result:")
    print("          verifyMerkle(chunk_id, content, root, proof, enc_content)")
    print("            → SHA256(chunk_id+content+enc) → leaf_bytes")
    print("            → 沿 Merkle 路径计算 intermediate hashes")
    print("            → 比对 computed_root vs anchor_root")
    print("            → CONFIRMED / UNVERIFIED")
    print()
    print("  API:")
    print("    POST /api/verify-merkle")
    print("      输入: {chunk_id, content, merkle_root, merkle_proof}")
    print("      输出: {verified, status, chunk_hash, anchor_root, reason}")
    print("    POST /api/retrieve  → results[] 带 integrity/merkle_verified 字段")
    print("=" * 72)


if __name__ == "__main__":
    main()
