#!/usr/bin/env python3
"""将查询令牌结构的四个场景数据导出为 CSV 文件"""
import csv, os, hashlib, secrets, json, time

script_dir = os.path.dirname(os.path.abspath(__file__))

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

CHUNK_POLICIES = {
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

QUERIES = [
    ("财务审计Agent", "营业收入"),
    ("研发工程师Agent", "AI中台"),
    ("高管秘书Agent", "新加坡"),
    ("高管秘书Agent", "薪酬"),
]

def main():
    master_key = secrets.token_bytes(32)
    inverted = {}
    for cid, cinfo in SECURE_INDEX["chunks"].items():
        for kw in cinfo["keywords"]:
            inverted.setdefault(kw, []).append(cid)

    # ================================
    # 1. 查询请求对象 CSV
    # ================================
    req_path = os.path.join(script_dir, "查询请求对象_QueryRequest.csv")
    with open(req_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["场景编号", "字段", "值", "说明"])
        for idx, (agent_name, keyword) in enumerate(QUERIES, 1):
            agent = AGENTS[agent_name]
            fid = hashlib.sha256(agent_name.encode()).hexdigest()[:16]
            ts = "2026-06-16 18:00:40"
            rows = [
                [f"Q{idx}", "agent_fid", fid, "Agent 指纹标识"],
                [f"Q{idx}", "agent_name", agent_name, "Agent 名称"],
                [f"Q{idx}", "agent_dept", agent["dept"], "所属部门"],
                [f"Q{idx}", "agent_clearance", f"L{agent['level']}", "安全密级 L0-L5"],
                [f"Q{idx}", "agent_project", agent["project"], "授权项目"],
                [f"Q{idx}", "query_text", keyword, "查询关键词"],
                [f"Q{idx}", "top_k", 5, "返回结果数量上限"],
                [f"Q{idx}", "abe_enabled", True, "是否启用ABE权限过滤"],
                [f"Q{idx}", "request_time", ts, "请求时间戳"],
            ]
            w.writerows(rows)
            w.writerow([])
    print(f"[OK] {req_path}")

    # ================================
    # 2. 查询令牌结构 CSV
    # ================================
    token_path = os.path.join(script_dir, "查询令牌结构_Pi2LevToken.csv")
    with open(token_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["场景编号", "关键词", "字段", "值", "用途说明"])
        for idx, (agent_name, keyword) in enumerate(QUERIES, 1):
            from cryptography.hazmat.primitives.kdf.hkdf import HKDF
            from cryptography.hazmat.primitives import hashes
            K1 = HKDF(algorithm=hashes.SHA256(), length=32, salt=master_key,
                      info=f"prf:01:{keyword}".encode()).derive(keyword.encode()).hex()
            K2 = HKDF(algorithm=hashes.SHA256(), length=32, salt=master_key,
                      info=f"prf:02:{keyword}".encode()).derive(keyword.encode()).hex()
            label_kw = HKDF(algorithm=hashes.SHA256(), length=16, salt=master_key,
                            info=f"label:00:{keyword}".encode()).derive(keyword.encode())[:4].hex()
            hits = inverted.get(keyword, [])
            rows = [
                [f"Q{idx}", keyword, "Token.K1", K1, "PRF_f(MSK, 0x01||keyword) — 标签派生用，生成陷门标签 l=PRF(K1,0x00)"],
                [f"Q{idx}", keyword, "Token.K2", K2, "PRF_f(MSK, 0x02||keyword) — AES-CBC解密块内容"],
                [f"Q{idx}", keyword, "Token.K1_len", 32, "K1 长度 (bytes)"],
                [f"Q{idx}", keyword, "Token.K2_len", 32, "K2 长度 (bytes)"],
                [f"Q{idx}", keyword, "陷门标签(l)", label_kw, "l = Server_PRF(PRF_f(K1, 0x00)) — 查询字典 D[l]"],
                [f"Q{idx}", keyword, "匹配块数", len(hits), f"倒排命中: {', '.join(hits) if hits else '无'}"],
            ]
            w.writerows(rows)
            w.writerow([])
    print(f"[OK] {token_path}")

    # ================================
    # 3. 检索结果汇总 CSV
    # ================================
    result_path = os.path.join(script_dir, "检索结果汇总_SearchResult.csv")
    with open(result_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["场景编号", "Agent", "查询词", "命中块ID", "章节", "ABE策略", "ABE裁决", "结果片段"])
        for idx, (agent_name, keyword) in enumerate(QUERIES, 1):
            agent = AGENTS[agent_name]
            hits = inverted.get(keyword, [])
            for cid in hits:
                chunk = SECURE_INDEX["chunks"][cid]
                policy = CHUNK_POLICIES.get(cid, "")
                # 判断 ABE
                abe_pass = "可读" if ("OR" in policy) else _check(agent, policy)
                snippet = chunk["content"][:60] + "..." if abe_pass == "可读" else "(策略不匹配，不解密)"
                w.writerow([f"Q{idx}", agent_name, keyword, cid, chunk["section"],
                           policy, abe_pass, snippet])
            if not hits:
                w.writerow([f"Q{idx}", agent_name, keyword, "无", "无", "无", "无命中", ""])
            w.writerow([])
    print(f"[OK] {result_path}")

    # ================================
    # 4. Pi2LevToken 令牌结构示意图 CSV
    # ================================
    schema_path = os.path.join(script_dir, "Pi2LevToken令牌结构示意图.csv")
    with open(schema_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["层级", "字段/步骤", "类型/值", "说明"])
        rows = [
            ["方案", "CJJ14 Pi2Lev (Cash et al. 2014)", "倒排索引SSE", "ΠLev 多层安全检索结构"],
            ["", "", "", ""],
            ["Token结构", "Pi2LevToken.K1", "bytes(32)", "PRF_f(MSK, 0x01 || keyword) — 标签派生密钥"],
            ["Token结构", "Pi2LevToken.K2", "bytes(32)", "PRF_f(MSK, 0x02 || keyword) — 块解密密钥"],
            ["", "", "", ""],
            ["K1用途", "① 生成顶层标签", "l = PRF_f(K1, 0x00)", "服务器侧PRF变换后，l作为查询字典D的索引键"],
            ["K1用途", "② 查字典D[l]", "D[l] → 加密块", "小数据量（≤b条ID）直接存字典D，一次命中即返回"],
            ["K1用途", "③ 数组指针下钻", "A[ptr] → 加密块", "大数据量（>b条ID）分块存数组A，字典D存指针后逐层下钻"],
            ["K1用途", "④ 多层级遍历", "D→A→A...→文件ID层", "每个块以0x01(指针)或0x00(文件ID)标记，逐层解析直到文件ID层"],
            ["", "", "", ""],
            ["K2用途", "① 解密块内容", "AES-CBC.Decrypt(K2, c)", "解密字典D或数组A中的加密块"],
            ["K2用途", "② 提取层标记", "block[0:1] == 0x00/0x01", "0x00=当前层是文件ID列表, 0x01=当前层是下一级数组指针"],
            ["K2用途", "③ 解析ID列表", "parse_ids(block[1:], B)", "根据配置的entry_size解析出chunk_id集合"],
            ["", "", "", ""],
            ["检索流程", "Client → Server", "Token(K1,K2)", "客户端用MSK+keyword生成令牌，发给服务器"],
            ["检索流程", "Server: D查询", "D[server_prf(l)]", "服务器用K1生成标签查字典D"],
            ["检索流程", "Server: 解密块", "Decrypt(K2, cipher)", "服务器用K2解密命中块"],
            ["检索流程", "Server: 提取ID", "parse → [id1,id2...]", "根据块层标记判断是直接返回ID还是继续下钻A"],
            ["检索流程", "Server → Client", "Pi2LevResult([ids])", "返回匹配的chunk_id列表"],
            ["检索流程", "Client: 解密结果", "AES-GCM Decrypt(K, id)", "客户端/后端用DEK解密各chunk内容返回明文"],
            ["", "", "", ""],
            ["安全保证", "关键词隐藏", "仅Token(K1,K2)传输", "服务器不持有明文关键词"],
            ["安全保证", "标签不可逆", "l=PRF(K1,0x00)", "单向PRF，不可从l逆推原关键词"],
            ["安全保证", "密钥隔离", "K1≠K2", "标签派生与块解密使用独立密钥"],
            ["安全保证", "ABE权限过滤", "解密前策略验证", "搜索结果需经ABE鉴权，越权不解密"],
            ["安全保证", "防篡改", "AES-CBC加密块", "服务器无法伪造/篡改匹配结果"],
            ["安全保证", "防重放", "确定性PRF", "同一关键词每次生成相同Token，不泄露额外信息"],
        ]
        w.writerows(rows)
    print(f"[OK] {schema_path}")

    print("\n所有 CSV 文件已生成:")
    for p in [req_path, token_path, result_path, schema_path]:
        print(f"  {p}")


def _check(agent, policy_str):
    if "OR" in policy_str:
        return "可读"
    parts = policy_str.split(" AND ")
    dept_ok = True
    level_ok = True
    for p in parts:
        p = p.strip()
        if p.startswith("department:"):
            dept_name = p.split(":")[1]
            dept_ok = (agent["dept"] == dept_name)
        elif p.startswith("clearance>="):
            min_lv = int(p.split(">=")[1])
            level_ok = (agent["level"] >= min_lv)
    return "可读" if (dept_ok and level_ok) else "拒绝"


if __name__ == "__main__":
    main()
