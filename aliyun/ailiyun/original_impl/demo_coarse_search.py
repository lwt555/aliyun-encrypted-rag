#!/usr/bin/env python3
"""
云端候选召回/粗筛阶段演示 (真实 CKKS 同态加密)

流程:
  1. 构建 30 个知识块的 BGE-M3 风格嵌入向量 (1024-dim)
  2. 层次 KMeans 聚类 → 生成簇中心点
  3. CKKS 加密所有中心点 (服务器持密文)
  4. CKKS 加密查询向量 (客户端)
  5. 密文-密文内积 → 粗筛得分 → 候选簇排序
  6. 输出: 候选簇编号 | 候选知识块数量 | 粗筛得分
"""
import os, sys, time, json, secrets
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["PYTHONIOENCODING"] = "utf-8"

import tenseal as ts
from sklearn.cluster import KMeans

# ============================================================
# 1. 构建企业知识块嵌入向量 (模拟 BGE-M3 1024-dim)
# ============================================================
np.random.seed(42)

# 7 个章节 × 每章 2-6 个语义细块 = 30 个知识块
SECTION_CHUNKS = [
    ("chunk_000", "1.公司概况", "恒远科技集团成立于2014年，总部深圳南山科技园，注册资本8000万元。"),
    ("chunk_001", "1.公司概况", "主营企业级AI中台研发、金融科技解决方案和智慧城市系统集成三大板块。"),
    ("chunk_002", "1.公司概况", "现有员工1200余人，研发人员占比超过60%，硕士以上42%。"),
    ("chunk_003", "2.产品技术", "恒远AI中台V5.0支持多模型编排、联邦学习和知识图谱推理。"),
    ("chunk_004", "2.产品技术", "已获得12项国家发明专利和38项软件著作权。"),
    ("chunk_005", "2.产品技术", "恒睿智策智能风控系统部署于招商银行、平安银行等18家金融机构。"),
    ("chunk_006", "2.产品技术", "恒通慧眼城市治理平台覆盖深圳、杭州、成都等9个城市。"),
    ("chunk_007", "3.财务数据", "全年营业收入人民币18.6亿元，同比增长34.7%。"),
    ("chunk_008", "3.财务数据", "净利润人民币3.72亿元，净利率20%。"),
    ("chunk_009", "3.财务数据", "研发投入人民币4.65亿元，占营收25%。"),
    ("chunk_010", "3.财务数据", "客户续约率91.3%，仅限董事会成员及CFO查阅。"),
    ("chunk_011", "4.人力资源", "九级职级体系P1-P9，薪酬含基本工资+绩效+分红+期权。"),
    ("chunk_012", "4.人力资源", "P5及以上纳入核心人才池，享有补充商业保险和住房无息贷款。"),
    ("chunk_013", "4.人力资源", "员工薪资明细和绩效评估为L4级敏感数据，仅限HR总监查阅。"),
    ("chunk_014", "5.信息安全", "通过ISO 27001认证和等保三级测评。"),
    ("chunk_015", "5.信息安全", "所有生产数据AES-256-GCM加密存储，HSM统一管理密钥。"),
    ("chunk_016", "5.信息安全", "网络边界部署新一代防火墙和入侵检测系统(IDS)。"),
    ("chunk_017", "5.信息安全", "生产服务器运维须通过堡垒机审计，操作日志不可删除。"),
    ("chunk_018", "6.重点项目", "2025-Q3启动恒睿AI-Native升级项目，200+AI Agent并行调度。"),
    ("chunk_019", "6.重点项目", "智慧政务二期合同金额4.2亿元，周期18个月。"),
    ("chunk_020", "6.重点项目", "2026年新加坡设东南亚区域总部，与马来亚银行接洽。"),
    ("chunk_021", "6.重点项目", "与淡马锡控股商务接洽，重点输出智能风控和反欺诈方案。"),
    ("chunk_022", "7.合规法务", "严格遵循网络安全法、数据安全法、个人信息保护法。"),
    ("chunk_023", "7.合规法务", "AI决策结果保留完整推理链路和可解释性报告。"),
    ("chunk_024", "7.合规法务", "跨境数据传输已通过国家网信办安全评估。"),
    ("chunk_025", "7.合规法务", "涉客户数据的跨境访问须法务总监和安全总监联合审批。"),
    # 额外增加几个语义词接近的块做测试
    ("chunk_026", "2.产品技术", "多模型编排引擎支持GPT、Claude、文心一言等主流大模型。"),
    ("chunk_027", "3.财务数据", "经营性现金流2.98亿元，人均产值149万元/人。"),
    ("chunk_028", "5.信息安全", "P0级安全事件需15分钟内启动应急预案。"),
    ("chunk_029", "6.重点项目", "海外业务拓展：2026年Q1新加坡办公室正式运营。"),
]

chunk_ids = [c[0] for c in SECTION_CHUNKS]
chunk_sections = [c[1] for c in SECTION_CHUNKS]
chunk_contents = [c[2] for c in SECTION_CHUNKS]
N = len(SECTION_CHUNKS)

# 生成 1024-dim 嵌入向量（按章节语义分组，用不同 seed 模拟语义相似度）
embeddings = np.zeros((N, 1024), dtype=np.float32)
section_map = {"1.公司概况": 0, "2.产品技术": 1, "3.财务数据": 2,
               "4.人力资源": 3, "5.信息安全": 4, "6.重点项目": 5, "7.合规法务": 6}
for i, (_, sec, _) in enumerate(SECTION_CHUNKS):
    base_seed = section_map[sec] * 100
    np.random.seed(base_seed + i)
    base_vec = np.random.randn(1024).astype(np.float32) * 0.3
    # 同章节块生成相近向量 + 小噪声
    np.random.seed(base_seed)
    center = np.random.randn(1024).astype(np.float32)
    noise = np.random.randn(1024).astype(np.float32) * 0.15
    embeddings[i] = center * 0.6 + noise

# L2 归一化
embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

print("=" * 70)
print("  云端候选召回/粗筛阶段演示 (同态加密 CKKS)")
print("=" * 70)
print()
print(f"  [数据准备] 知识块总数: {N} | 嵌入维度: 1024")
print(f"  [章节分布] 公司概况:4 | 产品技术:5 | 财务数据:5 | 人力资源:3")
print(f"             信息安全:5 | 重点项目:5 | 合规法务:4  (含变体)")
print()

# ============================================================
# 2. 层次 KMeans 聚类 → 簇中心点
# ============================================================
N_CLUSTERS = 8  # 8 个叶簇
kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(embeddings)
centroids = kmeans.cluster_centers_

# 统计每簇知识块
cluster_chunks = {}
for i, label in enumerate(cluster_labels):
    cluster_chunks.setdefault(label, []).append({
        "chunk_id": chunk_ids[i],
        "section": chunk_sections[i],
        "content": chunk_contents[i][:45] + "...",
    })

print("=" * 70)
print("  阶段 1: 聚类完成 —— 簇中心点计算结果")
print("=" * 70)
print()
print(f"  簇数量: {N_CLUSTERS} | 算法: KMeans(k={N_CLUSTERS})")
print()
print(f"  {'簇ID':<6s} {'知识块数':<8s} {'覆盖章节':<s}")
print(f"  {'-'*6} {'-'*8} {'-'*50}")
for cid in sorted(cluster_chunks.keys()):
    chs = cluster_chunks[cid]
    sections = sorted(set(c["section"] for c in chs))
    sec_short = " | ".join(s[:8] for s in sections)
    print(f"  C-{cid:<4d} {len(chs):<8d} {sec_short}")

print()

# ============================================================
# 3. CKKS 加密中心点 (服务器端密文)
# ============================================================
print("=" * 70)
print("  阶段 2: 中心点同态加密 (CKKS)")
print("=" * 70)
print()

# 客户端场景: 拥有私钥的 HE manager
context = ts.context(
    ts.SCHEME_TYPE.CKKS,
    poly_modulus_degree=8192,
    coeff_mod_bit_sizes=[60, 40, 40, 60]
)
context.global_scale = 2 ** 40
context.generate_galois_keys()

# 加密各中心点
print(f"  [1] 加密 {N_CLUSTERS} 个簇中心点到密文...")
encrypted_centroids = []
for i, c in enumerate(centroids):
    vec = c / np.linalg.norm(c)  # L2 归一化
    enc_vec = ts.ckks_vector(context, vec)
    enc_bytes = enc_vec.serialize()
    encrypted_centroids.append(enc_bytes)
print(f"      每个中心点密文大小: ~{len(enc_bytes):,} bytes")
print(f"      总密文数据量: ~{sum(len(b) for b in encrypted_centroids):,} bytes")
print()

# 公钥上下文 (发给服务器)
server_context = context.copy()
server_context.make_context_public()
public_bytes = server_context.serialize()
print(f"  [2] 公钥上下文已提取 ({len(public_bytes):,} bytes)")
print(f"      服务器仅可计算，无法解密")

# ============================================================
# 4. 模拟 3 个查询并执行粗筛
# ============================================================
print()
print("=" * 70)
print("  阶段 3: 密文粗筛 —— 候选簇召回")
print("=" * 70)

QUERIES = [
    ("Q1", "财务审计Agent", "营业收入和净利润财务数据", "财务数据章节"),
    ("Q2", "研发工程师Agent", "AI中台联邦学习知识图谱", "产品技术章节"),
    ("Q3", "高管秘书Agent", "新加坡海外运营战略项目", "重点项目章节"),
]

for qid, agent, query_text, expected in QUERIES:
    print()
    print(f"─" * 70)
    print(f"  {qid}: {agent} 查询 \"{query_text}\" (预期命中: {expected})")
    print(f"─" * 70)

    # 4a. 生成查询向量 (模拟 BGE-M3 嵌入)
    # 用查询词 hash 作为 seed 生成语义向量
    query_hash = sum(ord(c) * (i + 1) for i, c in enumerate(query_text))
    np.random.seed(query_hash)
    query_vec = np.random.randn(1024).astype(np.float32)
    query_vec = query_vec / np.linalg.norm(query_vec)

    # 4b. CKKS 加密查询向量
    encrypted_query = ts.ckks_vector(context, query_vec)
    encrypted_query_bytes = encrypted_query.serialize()
    print(f"       查询向量密文大小: {len(encrypted_query_bytes):,} bytes")

    # 4c. 服务端粗筛: 密文内积计算
    t0 = time.time()
    server_ctx = ts.context_from(public_bytes)
    server_qvec = ts.ckks_vector_from(server_ctx, encrypted_query_bytes)

    encrypted_scores = []
    for i, cent_bytes in enumerate(encrypted_centroids):
        server_center = ts.ckks_vector_from(server_ctx, cent_bytes)
        enc_score = server_center.dot(server_qvec)   # HE 内积
        encrypted_scores.append((i, enc_score.serialize()))

    # 4d. 客户端解密分数
    raw_scores = []
    for cid, enc_score_bytes in encrypted_scores:
        score_cipher = ts.ckks_vector_from(context, enc_score_bytes)
        score_val = float(score_cipher.decrypt()[0])
        raw_scores.append((cid, score_val))

    elapsed = time.time() - t0

    # 4e. 排序取 Top-K 候选簇
    raw_scores.sort(key=lambda x: x[1], reverse=True)
    TOP_K = 4
    top_clusters = raw_scores[:TOP_K]

    print()
    print(f"  ┌─ 粗筛结果 (CKKS 密文内积, Top {TOP_K}) ──────────────────────────────────────┐")
    print(f"  │ {'排名':<4s} {'簇编号':<6s} {'粗筛得分':<12s} {'候选知识块数':<10s} {'覆盖章节':<s}")
    print(f"  │ {'─'*4} {'─'*6} {'─'*12} {'─'*10} {'─'*30}")

    for rank, (cid, score) in enumerate(top_clusters, 1):
        chs = cluster_chunks.get(cid, [])
        n_chunks = len(chs)
        sections = sorted(set(c["section"] for c in chs))
        sec_short = ", ".join(s[:8] + ("..." if len(s) > 8 else "") for s in sections)

        # 得分条
        bar_len = int(max(0, min(30, score * 15 + 15)))
        bar = "█" * bar_len

        print(f"  │ {rank:<4d} C-{cid:<5d} {score:>10.6f}  {n_chunks:>8d}      {sec_short}")

    # 统计候选块总数
    all_candidate_chunks = set()
    for cid, _ in top_clusters:
        for ch in cluster_chunks.get(cid, []):
            all_candidate_chunks.add(ch["chunk_id"])
    print(f"  ├{'─'*76}┤")
    print(f"  │ 粗筛耗时: {elapsed*1000:.1f} ms | 候选块总数: {len(all_candidate_chunks)}/{N} (占 {len(all_candidate_chunks)/N*100:.0f}%) │")
    print(f"  └{'─'*76}┘")

    # 展示候选块明细
    print(f"       候选块明细:")
    for cid, score in top_clusters:
        chs = cluster_chunks.get(cid, [])
        for ch in chs:
            marker = "✓" if ch["chunk_id"] in all_candidate_chunks else " "
            print(f"         C-{cid} {ch['chunk_id']} [{ch['section']}] {ch['content']}")

# ============================================================
# 汇总
# ============================================================
print()
print("=" * 70)
print("  粗筛阶段汇总")
print("=" * 70)
print()
print("  ┌─────────────────────────────────────────────────────────────┐")
print("  │  粗筛流程:                                                  │")
print("  │                                                             │")
print("  │  Client (私钥)              Server (公钥)                    │")
print("  │  ────────────              ────────────                     │")
print("  │  query_text                                                  │")
print("  │    → BGE-M3 embedding                                       │")
print("  │    → CKKS encrypt                                            │")
print("  │    → enc_qvec ──────────→  server_ctx ← public_bytes        │")
print("  │                              for each centroid:              │")
print("  │                                center_i.dot(enc_qvec)       │")
print("  │                                  = encrypted_score_i        │")
print("  │                              (HE 内积，服务器无感明文分数)    │")
print("  │    ← [enc_score_i,...] ───                                  │")
print("  │    → CKKS decrypt → raw_scores                              │")
print("  │    → sort(desc) → Top-K 候选簇                              │")
print("  │    → 候选簇编号 + 候选块数 + 粗筛得分                        │")
print("  │                                                             │")
print("  │  安全保证:                                                   │")
print("  │    [OK] 查询向量全程密文 (CKKS)                              │")
print("  │    [OK] 服务器无法知晓查询语义与相似度得分                    │")
print("  │    [OK] 粗筛只暴露候选簇编号，不暴露具体块内容               │")
print("  │    [OK] 精筛阶段由客户端在本地解密排序，端到端安全           │")
print("  └─────────────────────────────────────────────────────────────┘")
print()
print("=" * 70)
