#!/usr/bin/env python3
"""
HNSW + CKKS 两阶段粗筛完整演示 (企业背景)

场景: 恒远科技集团 50 个知识块 → KMeans 聚类 15 个簇
     对比: 全量 HE 暴力搜索 vs HNSW+HE 两阶段粗筛
"""
import os, sys, time, json, secrets
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ['PYTHONIOENCODING'] = 'utf-8'

import tenseal as ts
from sklearn.cluster import KMeans
from encrypted_retrieval.hnsw_coarse_search import HNSWCoarseSearcher, brute_force_he_search

# ============================================================
# 50 个企业知识块
# ============================================================
KNOWLEDGE = [
    # 标题 (2)
    ("文档头", "恒远科技集团内部知识库 仅供授权Agent访问"),
    ("文档头", "恒远科技集团 L0-L5 密级体系说明"),
    # 公司概况 (6)
    ("1.公司概况", "恒远科技集团有限公司成立于2014年总部位于深圳南山科技园"),
    ("1.公司概况", "注册资本人民币8000万元主营企业级AI中台金融科技和智慧城市"),
    ("1.公司概况", "现有员工1200余人研发人员占比超过60%硕士以上42%"),
    ("1.公司概况", "集团下设AI研究院产品研发中心金融事业部和政企事业部"),
    ("1.公司概况", "2025年全年营收18.6亿元同比增长34.7%"),
    ("1.公司概况", "公司在深圳北京上海成都杭州设有研发中心"),
    # 产品技术 (8)
    ("2.产品技术", "恒远AI中台V5.0支持多模型编排联邦学习和知识图谱推理"),
    ("2.产品技术", "获得12项国家发明专利和38项软件著作权"),
    ("2.产品技术", "恒睿智策智能风控系统部署于招商银行平安银行等18家金融机构"),
    ("2.产品技术", "恒通慧眼城市治理平台覆盖深圳杭州成都等9个城市"),
    ("2.产品技术", "多模型编排引擎支持GPT Claude 文心一言等主流大模型"),
    ("2.产品技术", "知识图谱推理引擎支持实体识别关系抽取和图谱问答"),
    ("2.产品技术", "联邦学习框架支持跨机构数据协作不共享原始数据"),
    ("2.产品技术", "产品路线图2026年推出AI中台V6.0支持Agent原生架构"),
    # 财务数据 (10)
    ("3.财务数据", "全年营业收入人民币18.6亿元同比增长34.7%"),
    ("3.财务数据", "净利润人民币3.72亿元净利率20%"),
    ("3.财务数据", "研发投入人民币4.65亿元占营收25%"),
    ("3.财务数据", "经营性现金流2.98亿元人均产值149万元"),
    ("3.财务数据", "客户续约率91.3%年度新增客户83家"),
    ("3.财务数据", "毛利率47.2%费用率28.5%EBITDA率18.7%"),
    ("3.财务数据", "Q1营收3.8亿Q2营收4.2亿Q3营收4.9亿Q4营收5.7亿"),
    ("3.财务数据", "前五大客户收入占比35%最大客户占比12%"),
    ("3.财务数据", "2026年营收目标25亿元增速35%以上"),
    ("3.财务数据", "以上财务数据密级L3仅限董事会CFO及授权审计人员查阅"),
    # 人力资源 (7)
    ("4.人力资源", "九级职级体系P1-P9薪酬含基本工资绩效奖金项目分红和期权"),
    ("4.人力资源", "P5及以上纳入核心人才池享有补充商业保险和住房无息贷款"),
    ("4.人力资源", "2025年度员工满意度87.2分主动离职率7.8%"),
    ("4.人力资源", "员工薪资明细和绩效评估为L4级敏感数据仅限HR总监查阅"),
    ("4.人力资源", "数字领航人才培养计划两年内培养200名技术骨干和管理人才"),
    ("4.人力资源", "全员签署保密与竞业限制协议违约赔偿金上限为年度薪酬3倍"),
    ("4.人力资源", "薪酬结构中基本工资占50%绩效奖金占30%期权占20%"),
    # 信息安全 (8)
    ("5.信息安全", "通过ISO 27001认证和等保三级测评"),
    ("5.信息安全", "所有生产数据AES-256-GCM加密存储HSM统一管理密钥"),
    ("5.信息安全", "网络边界部署新一代防火墙和入侵检测系统IDS"),
    ("5.信息安全", "生产服务器运维须通过堡垒机审计操作日志不可删除"),
    ("5.信息安全", "访问权限遵循最小权限原则部门密级项目三维控制"),
    ("5.信息安全", "P0级安全事件15分钟内启动应急预案CTO安全总监联合处置"),
    ("5.信息安全", "研发代码仓库实施双因素认证MFA每月渗透测试"),
    ("5.信息安全", "数据备份策略每日增量每周全量异地灾备RPO小于1小时"),
    # 重点项目 (6)
    ("6.重点项目", "2025Q3启动恒睿AI-Native升级项目支持200+AI Agent并行调度"),
    ("6.重点项目", "智慧政务二期合同金额4.2亿元周期18个月"),
    ("6.重点项目", "2026年新加坡设立东南亚区域总部与马来亚银行接洽"),
    ("6.重点项目", "与淡马锡控股商务接洽重点输出智能风控和反欺诈方案"),
    ("6.重点项目", "2026Q1启动与深圳市大数据局政务数据安全共享项目"),
    ("6.重点项目", "海外业务拓展计划2026年H1新加坡H2吉隆坡首尔"),
    # 合规法务 (3)
    ("7.合规法务", "严格遵循网络安全法数据安全法和个人信息保护法"),
    ("7.合规法务", "AI决策结果保留完整推理链路和可解释性报告"),
    ("7.合规法务", "跨境数据传输已通过国家网信办安全评估联合审批记录永久存档"),
]

section_map = {}
for i, (sec, _) in enumerate(KNOWLEDGE):
    section_map.setdefault(sec, []).append(i)
N = len(KNOWLEDGE)
DIM = 1024


def main():
    print()
    print("=" * 72)
    print("  HNSW 候选索引 + CKKS 密态相似度 两阶段粗筛演示")
    print("  恒远科技集团 . 加密知识库 (50 知识块 → 15 簇)")
    print("=" * 72)

    # ================================================================
    # 1. 生成嵌入向量
    # ================================================================
    np.random.seed(42)
    embeddings = np.zeros((N, DIM), dtype=np.float32)
    for i, (sec, _) in enumerate(KNOWLEDGE):
        sec_id = list(section_map.keys()).index(sec)
        np.random.seed(sec_id * 100)
        center = np.random.randn(DIM).astype(np.float32)
        np.random.seed(sec_id * 100 + i)
        noise = np.random.randn(DIM).astype(np.float32) * 0.2
        embeddings[i] = center * 0.6 + noise
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8

    # ================================================================
    # 2. KMeans 聚类 → 15 个簇中心点
    # ================================================================
    N_CLUSTERS = 15
    kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=10)
    labels = kmeans.fit_predict(embeddings)
    centroids = kmeans.cluster_centers_
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-8

    cluster_chunks = {}
    for i, lbl in enumerate(labels):
        cluster_chunks.setdefault(int(lbl), []).append(i)
    cluster_sizes = [len(cluster_chunks.get(cid, [])) for cid in range(N_CLUSTERS)]

    print()
    print(f"  聚类结果: {N_CLUSTERS} 个簇 | 平均每簇 {N / N_CLUSTERS:.1f} 块")
    print(f"  {'簇ID':<6s} {'块数':<6s} {'覆盖章节范围'}")
    print(f"  {'─'*6} {'─'*6} {'─'*45}")
    for cid in range(N_CLUSTERS):
        chs = cluster_chunks.get(cid, [])
        secs = sorted(set(KNOWLEDGE[i][0] for i in chs))
        print(f"  C-{cid:<4d} {len(chs):<6d} {', '.join(s[:8] for s in secs[:3])}")

    # ================================================================
    # 3. 构建 HNSW 索引
    # ================================================================
    print()
    print("=" * 72)
    print("  阶段 0: HNSW 候选索引构建")
    print("=" * 72)

    searcher = HNSWCoarseSearcher(
        centroids=centroids,
        cluster_ids=list(range(N_CLUSTERS)),
        cluster_sizes=cluster_sizes,
        hnsw_M=16,
        hnsw_ef_construction=100,
    )
    stats = searcher.get_hnsw_stats()
    print(f"  HNSW 节点: {stats['total_nodes']} | 维度: {stats['dim']}")
    print(f"  M={stats['M']} ef_construction={stats['ef_construction']}")
    print(f"  HNSW 分层图已就绪 — 知识资产入库时构建, 查询时复用")

    # ================================================================
    # 4. 三个查询场景
    # ================================================================
    QUERIES = [
        ("Q1", "财务审计Agent", "营业收入和净利润增长情况", 2, "金融章节"),
        ("Q2", "研发工程师Agent", "AI中台联邦学习知识图谱推理", 1, "产品技术章节"),
        ("Q3", "高管秘书Agent", "新加坡海外运营战略国际拓展", 5, "重点项目章节"),
    ]

    ALL_FULL_TIMES = []
    ALL_HNSW_TIMES = []

    for qid, agent, q_text, target_sec, label in QUERIES:
        print()
        print("=" * 72)
        print(f"  {qid}: {agent} 查询 \"{q_text}\"")
        print("=" * 72)

        # 查询向量
        q_hash = sum(ord(c) * (i + 1) for i, c in enumerate(q_text))
        np.random.seed(q_hash)
        query_vec = np.random.randn(DIM).astype(np.float32) * 0.3
        # 偏向目标章节
        query_vec[target_sec * 100: target_sec * 100 + 150] += 0.6
        query_vec /= np.linalg.norm(query_vec) + 1e-8

        # ── 全量 HE 暴力 (基线) ──
        print(f"  [Baseline] 全量 HE 暴力搜索 ({N_CLUSTERS} 个中心点)...")
        bf_results, bf_time = brute_force_he_search(
            centroids, list(range(N_CLUSTERS)), query_vec, top_k=4
        )
        ALL_FULL_TIMES.append(bf_time)

        # 统计全量 HE 的簇命中和块数
        bf_clusters = [r[0] for r in bf_results]
        bf_he_ops = N_CLUSTERS

        # ── HNSW + HE 两阶段 ──
        he_results, metrics = searcher.coarse_search(query_vec, top_k=4)
        he_clusters = [r[0] for r in he_results]

        # 计算排名一致性
        overlap = len(set(bf_clusters[:4]) & set(he_clusters[:4]))

        # ── 对比表格 ──
        print()
        print(f"  +{'─'*68}+")
        print(f"  | {'方法':<22s} {'耗时':>10s} {'HE计算次数':>10s} {'Top-4 簇命中':>14s} {'候选块数':>8s} |")
        print(f"  | {'─'*22} {'─'*10} {'─'*10} {'─'*14} {'─'*8} |")
        bf_chunks = sum(cluster_sizes[c[0]] for c in bf_results[:4])
        speedup = bf_time / max(1, metrics['total_time_ms'])
        he_reduction = (bf_he_ops - metrics['he_computations']) / max(1, bf_he_ops) * 100
        print(f"  | {'全量 HE 暴力 (基线)':<20s} {bf_time:>9.1f}ms {bf_he_ops:>9d} "
              f"{str(bf_clusters[:4]):>14s} {bf_chunks:>8d} |")
        print(f"  | {'HNSW + CKKS 两阶段':<20s} {metrics['total_time_ms']:>9.1f}ms {metrics['he_computations']:>9d} "
              f"{str(he_clusters[:4]):>14s} {metrics['total_candidate_chunks']:>8d} |")
        print(f"  | {'─'*22} {'─'*10} {'─'*10} {'─'*14} {'─'*8} |")
        print(f"  | {'加速比':<22s} {speedup:>9.2f}x {'─':>10s} Top-4重叠: {overlap}/4                                  |")
        print(f"  | {'HE计算降幅':<22s} {'─':>10s} {he_reduction:>9.1f}% {'─':>14s} {'─':>8s} |")
        print(f"  +{'─'*68}+")

        # 详细结果
        print()
        print(f"  HNSW+HE 粗筛详细 (Top-4 候选簇):")
        print(f"  {'排名':<6s} {'簇ID':<6s} {'粗筛得分':<12s} {'候选块数':<8s}")
        print(f"  {'─'*6} {'─'*6} {'─'*12} {'─'*8}")
        for rank, (cid, score, n_chunks) in enumerate(he_results, 1):
            bar = chr(9608) * max(1, int(score * 30 + 15))
            chs = cluster_chunks.get(cid, [])
            secs_short = sorted(set(KNOWLEDGE[i][0][:6] for i in chs))
            print(f"  #{rank:<5d} C-{cid:<4d} {score:>10.6f}  {n_chunks:>8d}    {', '.join(secs_short[:3])}")

        ALL_HNSW_TIMES.append(metrics['total_time_ms'])

    # ================================================================
    # 汇总
    # ================================================================
    print()
    print("=" * 72)
    print("  两阶段粗筛 vs 全量 HE 暴力 — 性能与精度对比")
    print("=" * 72)
    print()
    avg_full = sum(ALL_FULL_TIMES) / len(ALL_FULL_TIMES)
    avg_he = sum(ALL_HNSW_TIMES) / len(ALL_HNSW_TIMES)
    print(f"  全量 HE 平均耗时:      {avg_full:.1f} ms")
    print(f"  HNSW+HE 两阶段平均耗时: {avg_he:.1f} ms")
    print(f"  加速比:                {avg_full / max(1, avg_he):.2f}x")
    print(f"  HE 计算量降幅:         从 {N_CLUSTERS} 次 → top_k*2 ≈ 8 次 (降幅 {100-8/N_CLUSTERS*100:.0f}%)")
    print()
    print(f"  +{'─'*68}+")
    print(f"  | {'HNSW 候选索引 + CKKS 密态相似度'::<68s} |")
    print(f"  | {'两阶段粗筛架构总结'::<68s} |")
    print(f"  +{'─'*68}+")
    print(f"  |                                                                        |")
    print(f"  |  知识入库阶段:                                                          |")
    print(f"  |    embeddings → KMeans 聚类 → centroids → HNSW 索引 (FAISS)            |")
    print(f"  |    centroids → CKKS 加密 → encrypted_centroids (可预加密)              |")
    print(f"  |                                                                        |")
    print(f"  |  查询粗筛阶段:                                                          |")
    print(f"  |    [1] query → BGE-M3 embedding → 1024-dim vector                      |")
    print(f"  |    [2] HNSW.approx_search(query) → {N_CLUSTERS} 节点导航, Top-N 候选簇         |")
    print(f"  |    [3] CKKS.dot(query, centroid_i) for i in candidates                 |")
    print(f"  |        密文内积 (服务端无法解密)                                          |")
    print(f"  |    [4] 客户端解密分数 → sort(desc) → TOP-K 候选簇                      |")
    print(f"  |    [5] 输出: (簇编号, 粗筛HE得分, 候选知识块数量)                         |")
    print(f"  |                                                                        |")
    print(f"  |  安全保证:                                                              |")
    print(f"  |    HNSW 索引存于服务端, 存储的是归一化明文中心点坐标(不泄露知识块内容)      |")
    print(f"  |    HE 内积在密文域执行, 服务器无法知晓相似度得分                           |")
    print(f"  |    候选簇仅暴露簇编号, 不暴露具体块内容                                    |")
    print(f"  +{'─'*68}+")
    print()
    print("=" * 72)


if __name__ == "__main__":
    main()
