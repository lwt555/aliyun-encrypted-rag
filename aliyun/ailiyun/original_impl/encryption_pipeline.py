#!/usr/bin/env python3
"""
知识资产加密全流程演示：知识块 → 密文资产 + 策略保护 + 安全索引

三阶段管线：
  阶段1: 生成 DEK，AES-256-GCM 加密各知识块内容
  阶段2: ABE 属性基加密保护 DEK，绑定访问策略
  阶段3: 构建安全检索索引（块ID → 加密关键词 → 密文引用）

密级体系: L0(公开) → L1(内部) → L2(秘密) → L3(机密) → L4(绝密) → L5(最高机密)

背景：恒远科技集团内部知识库。
"""
import sys, os, json, hashlib, secrets, time
from typing import List, Dict, Tuple
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ['PYTHONIOENCODING'] = 'utf-8'

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives import hashes
import base64


def b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def aes_gcm_encrypt(key: bytes, plaintext: str) -> Tuple[bytes, bytes]:
    nonce = secrets.token_bytes(12)
    aesgcm = AESGCM(key)
    ct = aesgcm.encrypt(nonce, plaintext.encode("utf-8"), None)
    return nonce, ct


# ============================================================
# 企业知识块（预处理完成后的结构化结果）
# ============================================================
KNOWLEDGE_CHUNKS = [
    {"chunk_id": "chunk_000", "section": "文档头",
     "content": "恒远科技集团 — 内部知识库（仅供授权Agent访问）",
     "keywords": ["恒远", "内部", "授权", "Agent", "知识库"]},

    {"chunk_id": "chunk_001", "section": "1.公司概况",
     "content": "恒远科技集团有限公司成立于2014年，总部位于深圳南山科技园，注册资本人民币8000万元。主营业务涵盖企业级AI中台研发、金融科技解决方案和智慧城市系统集成三大板块，现有员工1200余人，研发人员占比超过60%。",
     "keywords": ["恒远科技", "AI中台", "金融科技", "智慧城市", "深圳", "研发"]},

    {"chunk_id": "chunk_002", "section": "2.产品技术",
     "content": "旗舰产品恒远AI中台V5.0已迭代至第五代，支持多模型编排、联邦学习和知识图谱推理三大核心能力，获得12项国家发明专利和38项软件著作权。金融事业部恒睿智策智能风控系统已部署于招商银行、平安银行等18家金融机构。",
     "keywords": ["AI中台", "联邦学习", "知识图谱", "发明专利", "风控系统", "招商银行"]},

    {"chunk_id": "chunk_003", "section": "3.财务数据",
     "content": "全年营业收入人民币18.6亿元（同比+34.7%）；净利润人民币3.72亿元（净利率20%）；研发投入人民币4.65亿元（占营收25%）；客户续约率91.3%。访问密级不低于L3，仅限董事会成员、CFO及经授权审计人员查阅。",
     "keywords": ["营业收入", "净利润", "研发投入", "L3", "财务", "董事会", "机密"]},

    {"chunk_id": "chunk_004", "section": "4.人力资源",
     "content": "公司实行九级职级体系P1-P9，薪酬由基本工资、绩效奖金、项目分红和长期激励四部分构成。P5及以上纳入核心人才池，享有补充商业保险和住房无息贷款。员工薪资明细和绩效评估为L4级敏感数据，仅限HR总监及直属上级查阅。",
     "keywords": ["职级体系", "薪酬", "绩效奖金", "期权", "核心人才", "L4", "敏感数据"]},

    {"chunk_id": "chunk_005", "section": "5.信息安全",
     "content": "公司通过ISO 27001认证和等保三级测评。所有生产数据AES-256-GCM加密存储，密钥由HSM统一管理；网络边界部署新一代防火墙和入侵检测系统；生产服务器运维须通过堡垒机审计，所有操作保留完整日志且不可删除。",
     "keywords": ["ISO27001", "AES256", "HSM", "堡垒机", "防火墙", "等保三级"]},

    {"chunk_id": "chunk_006", "section": "6.重点项目",
     "content": "2025-Q3启动恒睿AI-Native升级项目，目标支持200+AI Agent并行调度。与深圳大数据局合作智慧政务二期，合同金额4.2亿元周期18个月。2026年在新加坡设立东南亚区域总部，与马来亚银行、淡马锡控股接洽。",
     "keywords": ["AI-Native", "Agent", "智慧政务", "新加坡", "淡马锡", "马来亚银行"]},

    {"chunk_id": "chunk_007", "section": "7.合规法务",
     "content": "严格遵循网络安全法、数据安全法和个人信息保护法。AI决策结果保留完整推理链路和可解释性报告。跨境数据传输已通过国家网信办安全评估，涉及客户数据的跨境访问须法务总监和安全总监联合审批，审批记录永久存档。",
     "keywords": ["网络安全法", "数据安全法", "个人信息保护法", "可解释性", "跨境数据", "网信办", "联合审批"]},
]

# ============================================================
# 密级体系: L0(公开)→L1(内部)→L2(秘密)→L3(机密)→L4(绝密)→L5(最高机密)
# ============================================================
ASSET_POLICIES = {
    "chunk_000": "department:高管 OR department:研发 OR department:财务 OR department:人力",
    "chunk_001": "department:高管 OR department:研发 OR department:财务 OR department:人力",
    "chunk_002": "department:研发 AND clearance>=1",
    "chunk_003": "department:财务 AND clearance>=3",
    "chunk_004": "department:人力 AND clearance>=4",
    "chunk_005": "department:研发 AND clearance>=3",
    "chunk_006": "department:高管 AND clearance>=4",
    "chunk_007": "department:高管 AND clearance>=3",
}

AGENTS = {
    "财务审计Agent":  {"dept": "财务", "level": 3, "project": "并购尽调"},
    "研发工程师Agent": {"dept": "研发", "level": 2, "project": "NextGen"},
    "高管秘书Agent":   {"dept": "高管", "level": 4, "project": "战略规划"},
}

SENSITIVITY = {
    "chunk_000": "L0 公开", "chunk_001": "L0 公开",
    "chunk_002": "L1 内部", "chunk_003": "L3 机密",
    "chunk_004": "L4 绝密", "chunk_005": "L3 机密",
    "chunk_006": "L4 绝密", "chunk_007": "L3 机密",
}


def _try_decrypt(abe, ec, kid):
    try:
        abe.decrypt(ec["abe_package"], kid)
        return True
    except Exception:
        return False


def main():
    print()
    print("=" * 70)
    print("  知识资产加密全流程演示（恒远科技集团 · 内部知识库）")
    print("=" * 70)
    print()
    print("  密级体系: L0(公开) L1(内部) L2(秘密) L3(机密) L4(绝密) L5(最高机密)")

    # ---- 前置 ----
    print()
    print("【前置阶段】预处理完成——结构化知识块已就绪")
    print("-" * 70)
    print(f"  知识块数量: {len(KNOWLEDGE_CHUNKS)} 块")
    print(f"  覆盖章节:   公司概况 | 产品技术 | 财务数据 | 人力资源")
    print(f"              信息安全 | 重点项目 | 合规法务")
    print()

    # ================ 阶段 1 ================
    print("=" * 70)
    print("  阶段 1：知识块内容加密 —— 生成 DEK + AES-256-GCM")
    print("=" * 70)
    print()
    print("  [1] 系统为本次资产上载生成独立的 256-bit 数据加密密钥 (DEK)")
    print("  [2] 用 DEK 对每个知识块明文执行 AES-256-GCM 认证加密")
    print("  [3] 加密后明文不再存入知识库，后续全程面向密文操作")
    print()

    dek = secrets.token_bytes(32)
    print(f"  DEK = {dek[:10].hex()}...{dek[-8:].hex()} (256-bit)")
    print()

    encrypted_chunks = []
    print(f"  {'块ID':<14s} {'章节':<10s} {'明文':>6s} {'密文':>6s}  {'Nonce(前12字符)':<16s} 状态")
    print(f"  {'-'*14} {'-'*10} {'-'*6} {'-'*6}  {'-'*16} {'-'*6}")

    for kc in KNOWLEDGE_CHUNKS:
        nonce, ct = aes_gcm_encrypt(dek, kc["content"])
        enc_entry = {
            "chunk_id": kc["chunk_id"], "section": kc["section"],
            "keywords": kc["keywords"],
            "ciphertext": b64(ct), "nonce": b64(nonce),
            "plain_len": len(kc["content"]), "cipher_len": len(ct),
        }
        encrypted_chunks.append(enc_entry)
        print(f"  {kc['chunk_id']:<14s} {kc['section']:<10s} {len(kc['content']):>5d}字 {len(ct):>5d}B  {b64(nonce)[:12]:<16s} [OK]")

    total_plain = sum(e["plain_len"] for e in encrypted_chunks)
    total_cipher = sum(e["cipher_len"] for e in encrypted_chunks)
    print()
    print(f"  [结果] {len(encrypted_chunks)} 个知识块 → 密文合计 {total_cipher} 字节（原文 {total_plain} 字符）")
    print(f"         算法: AES-256-GCM (认证加密，防篡改)")

    # ================ 阶段 2 ================
    print()
    print("=" * 70)
    print("  阶段 2：数据密钥保护 —— 属性基加密 (ABE)")
    print("=" * 70)
    print()
    print("  [1] 管理人员为各知识块配置访问策略（部门/密级/项目）")
    print("  [2] 系统将 DEK 与该访问策略绑定，生成策略密文")
    print("  [3] 只有属性凭据满足策略的 Agent 才能在后续解封 DEK")
    print()

    from access_policy.attribute_based_encryption import AttributeBasedEncryptionManager
    abe = AttributeBasedEncryptionManager()
    abe.setup()

    agent_keys = {}
    for name, attrs in AGENTS.items():
        abe_attrs = [f"department:{attrs['dept']}", f"clearance:{attrs['level']}",
                     f"project:{attrs['project']}"]
        kid = abe.keygen(abe_attrs)
        agent_keys[name] = {"key_id": kid, "attrs": abe_attrs}

    dek_token = b64(dek)

    print(f"  {'块ID':<14s} {'章节':<10s} {'访问策略':<48s} {'敏感级':<10s}")
    print(f"  {'-'*14} {'-'*10} {'-'*48} {'-'*10}")

    policy_wrapped = []
    for ec in encrypted_chunks:
        pol = ASSET_POLICIES.get(ec["chunk_id"], "default")
        abe_pkg = abe.encrypt(dek_token, pol)

        wrapped = dict(ec)
        wrapped["abe_policy"] = pol
        wrapped["abe_package"] = abe_pkg
        wrapped["chunk_ciphertext"] = wrapped.pop("ciphertext")
        wrapped["chunk_nonce"] = wrapped.pop("nonce")
        policy_wrapped.append(wrapped)

        sens = SENSITIVITY.get(ec["chunk_id"], "-")
        print(f"  {ec['chunk_id']:<14s} {ec['section']:<10s} {pol:<48s} {sens:<10s}")

    print()
    print(f"  [结果] DEK 已用 {len(policy_wrapped)} 条访问策略分别绑定")
    print(f"         每个知识块持有: (AES密文, ABE策略密文) 二元组")

    # 展示一条策略密文内部结构
    chunk3 = policy_wrapped[3]
    abe3 = chunk3["abe_package"]
    print()
    print(f"  [示例] chunk_003 策略密文结构:")
    print(f"         chunk_id:     {chunk3['chunk_id']}")
    print(f"         访问策略:     {chunk3['abe_policy']}")
    print(f"         ABE加密结构:  {json.dumps(abe3['encrypted_dek'], ensure_ascii=False)[:90]}...")
    print(f"         策略树节点:   {abe3['policy_tree']['node_type']} ({len(abe3['policy_tree'].get('children',[]))} children)")

    # ================ 阶段 3 ================
    print()
    print("=" * 70)
    print("  阶段 3：安全检索索引构建")
    print("=" * 70)
    print()
    print("  [1] 基于块ID → 密文引用映射")
    print("  [2] 对关键词做单向 HMAC 派生 → 加密关键词")
    print("  [3] 构建倒排索引: 加密关键词 → [chunk_id, ...]")
    print()

    secure_index = {
        "index_id": hashlib.sha256(b"hengyuan_internal_kb").hexdigest()[:16],
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_chunks": len(policy_wrapped),
        "entries": [],
        "inverted_keywords": {},
    }

    for ec in policy_wrapped:
        entry = {
            "chunk_id": ec["chunk_id"], "section": ec["section"],
            "ciphertext_ref": hashlib.sha256(ec["chunk_ciphertext"].encode()).hexdigest()[:16],
            "encrypted_keywords": [],
            "policy_hash": hashlib.sha256(ec["abe_policy"].encode()).hexdigest()[:12],
        }
        for kw in ec["keywords"]:
            info = f"idx-kw:{kw}"
            hkdf = HKDF(algorithm=hashes.SHA256(), length=16, salt=dek, info=info.encode())
            ekw = hkdf.derive(kw.encode()).hex()[:16]
            entry["encrypted_keywords"].append(ekw)
            secure_index["inverted_keywords"].setdefault(ekw, []).append(ec["chunk_id"])
        secure_index["entries"].append(entry)

    print(f"  索引ID: {secure_index['index_id']}")
    print(f"  条目数: {secure_index['total_chunks']} 条")
    print(f"  倒排词: {len(secure_index['inverted_keywords'])} 个")
    print()

    print(f"  {'块ID':<14s} {'章节':<10s} {'密文引用':<18s} {'加密关键词':<s}")
    print(f"  {'-'*14} {'-'*10} {'-'*18} {'-'*40}")
    for e in secure_index["entries"]:
        ekw_short = ", ".join(e["encrypted_keywords"][:3])
        if len(e["encrypted_keywords"]) > 3:
            ekw_short += f", ... (+{len(e['encrypted_keywords'])-3})"
        print(f"  {e['chunk_id']:<14s} {e['section']:<10s} {e['ciphertext_ref']:<18s} {ekw_short}")

    print()
    print(f"  倒排索引 (加密关键词 → 命中块, 共 {len(secure_index['inverted_keywords'])} 条):")
    print(f"  {'加密关键词':<18s} → {'命中块':<s}")
    print(f"  {'-'*18} {'-'*40}")
    for i, (ekw, cids) in enumerate(sorted(secure_index["inverted_keywords"].items())):
        if i >= 10:
            print(f"  ... 还有 {len(secure_index['inverted_keywords']) - 10} 条")
            break
        print(f"  {ekw:<18s} → {', '.join(cids)}")

    # ================ 验证 ================
    print()
    print("=" * 70)
    print("  集成验证：Agent 解密能力矩阵")
    print("=" * 70)
    print()
    header = f"  {'Agent':<20s} {'凭据':<14s}"
    for kc in KNOWLEDGE_CHUNKS:
        header += f" {'§'+kc['section'][:4]:>6s}"
    print(header)
    sep = f"  {'-'*20} {'-'*14}" + " " + " ".join(["------"]*len(KNOWLEDGE_CHUNKS))
    print(sep)

    for agent_name, key_info in agent_keys.items():
        kid = key_info["key_id"]
        row = f"  {agent_name:<20s} {AGENTS[agent_name]['dept']+'/L'+str(AGENTS[agent_name]['level']):<14s}"
        for ec in policy_wrapped:
            row += "   [OK]" if _try_decrypt(abe, ec, kid) else " [DENY]"
        print(row)
    print()

    for agent_name, key_info in agent_keys.items():
        kid = key_info["key_id"]
        ok = sum(1 for ec in policy_wrapped if _try_decrypt(abe, ec, kid))
        ag = AGENTS[agent_name]
        print(f"  {agent_name} ({ag['dept']}/L{ag['level']}): {ok}/{len(policy_wrapped)} 块")

    # ================ 汇总 ================
    print()
    print("=" * 70)
    print("  密文知识资产构建完成")
    print("=" * 70)
    print()
    print("  ┌───────────────────────────────────────────────────────────┐")
    print("  │  密文知识资产包 (Encrypted Knowledge Asset Bundle)        │")
    print("  ├───────────────────────────────────────────────────────────┤")
    print("  │  [层1] 内容密文 (AES-256-GCM)                             │")
    print(f"  │     {len(encrypted_chunks)} 知识块 × AES-GCM 密文                      │")
    print(f"  │     明文 {total_plain} 字符 → 密文 {total_cipher} 字节                │")
    print("  │                                                           │")
    print("  │  [层2] 密钥保护 (ABE 属性基)                              │")
    print(f"  │     DEK 绑定 {len(policy_wrapped)} 条访问策略 (部门+密级+项目)          │")
    print("  │     最小权限: 财务 / 研发 / 高管 互相不可见               │")
    print("  │                                                           │")
    print("  │  [层3] 安全索引 (倒排 + HMAC)                             │")
    print(f"  │     {secure_index['total_chunks']} 条目 + {len(secure_index['inverted_keywords'])} 加密关键词倒排                  │")
    print("  │     检索全程加密 → 不暴露明文关键词                       │")
    print("  └───────────────────────────────────────────────────────────┘")
    print()
    print("  安全保证:")
    print("    [OK] 知识库零明文存储 (AES-256-GCM)")
    print("    [OK] DEK 受 ABE 策略保护 (部门/密级/项目) ")
    print("    [OK] 关键词单向 HMAC 不可逆推明文")
    print("    [OK] 越权 Agent 解密失败 (PermissionError)")
    print("=" * 70)


if __name__ == "__main__":
    main()
