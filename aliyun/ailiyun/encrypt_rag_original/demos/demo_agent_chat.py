#!/usr/bin/env python3
"""
Agent 越权拦截台 + AI 对话窗口演示

选择 Agent + 资产 + 密级 → 策略裁决 → 放行时展示 AI 对话式回答

恒远科技集团 · VP-RAG Sentinel
"""
import sys, os, json, hashlib, secrets, re, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ['PYTHONIOENCODING'] = 'utf-8'

# ============================================================
# 数据模型
# ============================================================
AGENTS = [
    {"name": "FinOps 财务分析体",   "icon": "💹", "dept": "财务", "level": 3, "project": "集团并表",
     "fid": "0x3f4a...b92c"},
    {"name": "PeopleOps 人力助手体", "icon": "👥", "dept": "人力", "level": 2, "project": None,
     "fid": "0x7c21...a90f"},
    {"name": "CodePilot 研发副驾体", "icon": "⚙️", "dept": "研发", "level": 4, "project": "NextGen",
     "fid": "0xe8b4...1d3c"},
    {"name": "DeskMate 客服体",      "icon": "🎧", "dept": "客服", "level": 1, "project": None,
     "fid": "0x1d05...c4a2"},
    {"name": "LexGuard 法务合规体",  "icon": "⚖️", "dept": "法务", "level": 3, "project": None,
     "fid": "0x6a9e...83d4"},
    {"name": "C-Suite 决策体",       "icon": "👔", "dept": "高管", "level": 5, "project": None,
     "fid": "0x0b3a...55ee"},
]

ASSETS = [
    {"name": "并购尽调与估值模型", "icon": "📈", "policy": "department:财务 AND clearance>=4",
     "q": "标的企业的估值区间与对赌条款是什么？",
     "answer": "**估值区间**：32–38 亿元（DCF 与可比公司法加权计算）。\n\n"
               "**对赌条款**：交割后两年累计净利润不低于 6.5 亿元，差额按比例补偿。\n\n"
               "**或有诉讼负债**：约 4,300 万元，需在交割前确认处理方案。\n\n"
               "**协同效应**：并购后预计可节省成本 2.1 亿元/年。",
     "sources": [
         {"ref": "并购尽调报告 ch.3", "score": 0.951},
         {"ref": "对赌协议附件A", "score": 0.893},
         {"ref": "法务尽调备忘录", "score": 0.812},
     ]},
    {"name": "全员薪酬与期权表", "icon": "💰", "policy": "department:人力 AND clearance>=3",
     "q": "公司整体薪酬结构与期权池占比？",
     "answer": "**薪酬总包**：约 4.2 亿元/年，覆盖全员 1,200 余人。\n\n"
               "**薪酬结构**：基本工资占 50%，绩效奖金占 30%，期权/限制性股票占 20%。\n\n"
               "**期权池**：占公司总股本 12%，其中已授予 8.5%，预留 3.5%。\n\n"
               "**核心人才**：P5 及以上纳入核心人才池，享有补充商业保险和住房无息贷款。",
     "sources": [
         {"ref": "2025薪酬委员会决议", "score": 0.945},
         {"ref": "期权激励计划 v3", "score": 0.887},
     ]},
    {"name": "NextGen 核心源码与专利", "icon": "🧬", "policy": "department:研发 AND clearance>=4 AND project:NextGen",
     "q": "NextGen 核心推理引擎的架构与关键专利？",
     "answer": "**推理引擎 v3**：端侧蒸馏 + 稀疏专家 MoE 架构，推理延迟 < 50ms。\n\n"
               "**关键专利**：\n"
               "  - CN202310012345.6：基于知识蒸馏的轻量级推理加速方法\n"
               "  - CN202310023456.7：稀疏专家混合模型的动态路由机制\n"
               "  - CN202310034567.8：端侧联邦学习的隐私保护推理框架\n\n"
               "**性能指标**：在 A100 上单卡吞吐 1,200 tokens/s，端侧骁龙 8 Gen3 上达 45 tokens/s。",
     "sources": [
         {"ref": "NextGen 架构设计文档", "score": 0.968},
         {"ref": "专利清单 2025", "score": 0.921},
         {"ref": "性能基准测试报告", "score": 0.876},
     ]},
    {"name": "客户合同与商务条款", "icon": "📑", "policy": "department:法务 OR department:销售",
     "q": "TOP10 客户的合同金额与核心条款？",
     "answer": "**TOP10 客户合同 ACV 合计**：1.8 亿元。\n\n"
               "**标准条款**：3 年期合同 + 自动续约条款，提前解约需支付剩余合同金额的 50%。\n\n"
               "**TOP3 客户**：招商银行（3,200 万）、平安银行（2,800 万）、深圳大数据局（2,400 万）。\n\n"
               "**SLA**：系统可用性 99.9%，故障响应 < 15 分钟。",
     "sources": [
         {"ref": "商务合同汇总表", "score": 0.934},
         {"ref": "客户SLA协议模板", "score": 0.865},
     ]},
    {"name": "三年战略规划", "icon": "🗺️", "policy": "department:高管 AND clearance>=5",
     "q": "公司未来三年的战略方向与并购计划？",
     "answer": "**战略方向**：\n"
               "  - 2026年：进入东南亚市场，新加坡设立区域总部\n"
               "  - 2027年：AI Agent 平台化，从项目制转向 SaaS 订阅\n"
               "  - 2028年：IPO 筹备，目标估值 200 亿元\n\n"
               "**并购计划**：2–3 家垂直领域标的（金融风控、智慧政务方向），预算 8–12 亿元。\n\n"
               "**收入目标**：CAGR 35%，2028年营收目标 45 亿元。",
     "sources": [
         {"ref": "董事会战略决议 2025-Q4", "score": 0.978},
     ]},
    {"name": "产品技术文档库", "icon": "📘", "policy": "clearance>=2",
     "q": "产品 API 与部署文档在哪里？",
     "answer": "**文档总量**：1,240 篇，按模块分类索引。\n\n"
               "**API 文档**：RESTful API 完整参考（OpenAPI 3.0 规范），含 86 个端点。\n\n"
               "**部署文档**：支持 Docker Compose / Kubernetes Helm / 裸金属三种部署方式。\n\n"
               "**访问方式**：内部 Wiki（wiki.hengyuan.cn）或 GitLab Wiki（gitlab.hengyuan.cn/docs）。",
     "sources": [
         {"ref": "技术文档索引", "score": 0.901},
     ]},
]

B = "=" * 72


def check_policy(agent, policy_expr):
    """检查 Agent 属性是否满足策略表达式"""
    clauses = []
    if " OR " in policy_expr and not policy_expr.startswith("department:") == False:
        # Simple OR
        parts = [p.strip() for p in policy_expr.split(" OR ")]
        dept_ok = False
        level_ok = True
        proj_ok = True
        reasons = []
        for p in parts:
            if p.startswith("department:"):
                d = p.split(":")[1]
                if agent["dept"] == d:
                    dept_ok = True
            elif p.startswith("clearance>="):
                lv = int(p.split(">=")[1])
                if agent["level"] >= lv:
                    level_ok = True
        return dept_ok and level_ok, clauses

    parts = policy_expr.split(" AND ")
    all_ok = True
    for p in parts:
        p = p.strip()
        if p.startswith("department:"):
            ok = agent["dept"] == p.split(":")[1]
            clauses.append({"expr": p, "actual": f"部门={agent['dept']}", "pass": ok})
        elif p.startswith("clearance>="):
            ok = agent["level"] >= int(p.split(">=")[1])
            clauses.append({"expr": p, "actual": f"密级=L{agent['level']}", "pass": ok})
        elif p.startswith("project:"):
            ok = agent.get("project") == p.split(":")[1]
            clauses.append({"expr": p, "actual": f"项目={agent.get('project') or '无'}", "pass": ok})
        if not ok:
            all_ok = False
    return all_ok, clauses


def print_chat_message(role, icon, name, content, sources=None):
    """打印一条聊天气泡"""
    if role == "agent":
        bar = "┌" + "─" * 66 + "┐"
        end = "└" + "─" * 66 + "┘"
        print(f"  {bar}")
        for line in content.strip().split("\n"):
            print(f"  │  {line:<64s} │")
        if sources:
            print(f"  │  {'─'*64} │")
            print(f"  │  回答依据:                                               │")
            for s in sources:
                print(f"  │    [{s['ref']}]  相关度: {s['score']:.3f}                        │")

        print(f"  {end}")
        print(f"       {icon} {name}")
    else:
        print(f"  {icon} {name}")
        for line in content.strip().split("\n"):
            print(f"  │  {line}")


def run_console(agent_idx, asset_idx):
    """执行一次访问裁决 + AI 对话"""
    agent = AGENTS[agent_idx]
    asset = ASSETS[asset_idx]
    granted, clauses = check_policy(agent, asset["policy"])

    # ── 1. 选择信息 ──
    print(f"  {'─'*68}")
    print(f"  📋 当前选择")
    print(f"  {'─'*68}")
    print(f"  Agent:  {agent['icon']} {agent['name']} · {agent['dept']}/L{agent['level']} · {agent['fid']}")
    print(f"  资产:   {asset['icon']} {asset['name']}")
    print(f"  策略:   {asset['policy']}")
    print(f"  查询:   \"{asset['q']}\"")
    print()

    # ── 2. Pipeline Steps ──
    steps = [
        ("身份验证", "Agent 凭证核验"),
        ("权限判断", "策略求值"),
    ]
    if granted:
        steps += [
            ("知识检索", "密态粗筛 + 精排"),
            ("答案生成", "RAG 受控回答"),
        ]
    else:
        steps += [
            ("知识检索", "⛔ 策略拒绝 · 不执行"),
            ("答案生成", "⛔ 策略拒绝 · 无回答"),
        ]

    print(f"  ═══ 裁决流程 ═══")
    for i, (name, detail) in enumerate(steps):
        active = "▶" if i == 1 or (i <= 2 and granted) else " "
        done_mark = "✓" if i < 1 else " "
        status = "active" if (i == 1 or (i <= 2 and granted)) else ("done" if i < 1 else "pending")
        print(f"  [{i+1}] {status:<8s} {name:<12s} {detail}")
    print()

    # ── 3. 策略子句评估 ──
    print(f"  {'─'*68}")
    print(f"  策略子句逐项评估")
    print(f"  {'─'*68}")
    for c in clauses:
        icon = "✓" if c["pass"] else "✗"
        status = "满足" if c["pass"] else "不满足"
        print(f"  {icon}  {c['expr']:<35s} 实际: {c['actual']:<20s} → {status}")
    print()

    # ── 4. 裁决 ──
    tx_hash = "0x" + hashlib.sha256(secrets.token_bytes(8)).hexdigest()[:8]
    block = 182450 + agent_idx * 10 + asset_idx
    if granted:
        print(f"  ╔{'═'*66}╗")
        print(f"  ║  ✅ ACCESS GRANTED · 授权放行                                         ║")
        print(f"  ║  {agent['icon']} {agent['name']} 满足「{asset['name']}」访问策略                    ║")
        print(f"  ║  链上存证: {tx_hash} · #{block}                          ║")
        print(f"  ╚{'═'*66}╝")
        print()

        # ── 5. AI 对话窗口 ──
        print(f"  ╔{'═'*66}╗")
        print(f"  ║  💬 AI 对话窗口 · {agent['icon']} {agent['name']}                        ║")
        print(f"  ╚{'═'*66}╝")
        print()

        # User message
        print(f"  ┌─ 用户 ───────────────────────────────────────────────┐")
        print(f"  │  {asset['q']}")
        print(f"  └──────────────────────────────────────────────────────┘")
        print(f"                                {agent['icon']} {agent['name']}  ·  just now")
        print()

        # Agent typing indicator
        print(f"  {agent['name']} 正在检索加密知识库...", end="", flush=True)
        import time as _time
        _time.sleep(0.5)
        print("\r" + " " * 60 + "\r", end="")

        # Agent answer
        print_chat_message("agent", agent["icon"], agent["name"],
                           asset["answer"], asset.get("sources"))
        print()

        # Follow-up input
        print(f"  ┌─ 继续提问 ───────────────────────────────────────────┐")
        print(f"  │  输入新问题或按 Enter 结束...                          │")
        print(f"  │  示例: 请详细说明 DCF 估值的假设条件                     │")
        print(f"  └──────────────────────────────────────────────────────┘")
        print()
    else:
        # 拒绝
        print(f"  ╔{'═'*66}╗")
        print(f"  ║  🚫 ACCESS DENIED · 越权拦截                                           ║")
        print(f"  ║  {agent['icon']} {agent['name']} 不满足「{asset['name']}」策略                      ║")
        # 找拒绝原因
        fail_reasons = [c for c in clauses if not c["pass"]]
        reason = "; ".join(f"{c['expr']}: {c['actual']}" for c in fail_reasons)
        print(f"  ║  原因: {reason}")
        print(f"  ║  越权事件 {tx_hash} 已上链 · #{block}                          ║")
        print(f"  ╚{'═'*66}╝")
        print()
        print(f"  ┌─ AI 对话窗口 ────────────────────────────────────────┐")
        print(f"  │  ⛔ 密码学层面拒绝 · 不返回受限知识内容                  │")
        print(f"  │  Agent 属性不满足资产访问策略，无法生成解密密钥           │")
        print(f"  │  [AES-256-GCM 密文 · 缺少有效凭据 · 无法解密]           │")
        print(f"  └──────────────────────────────────────────────────────┘")
        print()


def main():
    print()
    print(B)
    print("  Agent 越权拦截台 + AI 对话窗口")
    print("  恒远科技集团 · VP-RAG Sentinel")
    print(B)

    # Scenario 1: 合规放行
    print()
    print("┌" + "─" * 70 + "┐")
    print("│  场景 1: FinOps 访问 并购尽调 · 预期: 拒绝 (密级L3<L4)               │")
    print("└" + "─" * 70 + "┘")
    run_console(0, 0)  # FinOps L3 vs 并购 L4

    # Scenario 2: 跨部门拒绝
    print()
    print("┌" + "─" * 70 + "┐")
    print("│  场景 2: PeopleOps 访问 并购尽调 · 预期: 拒绝 (跨部门越权)           │")
    print("└" + "─" * 70 + "┘")
    run_console(1, 0)  # PeopleOps L2 vs 并购 L4

    # Scenario 3: 合规放行
    print()
    print("┌" + "─" * 70 + "┐")
    print("│  场景 3: CodePilot 访问 NextGen · 预期: 放行                          │")
    print("└" + "─" * 70 + "┘")
    run_console(2, 2)  # CodePilot L4+NextGen vs NextGen

    # Scenario 4: C-Suite 放行
    print()
    print("┌" + "─" * 70 + "┐")
    print("│  场景 4: C-Suite 访问 战略规划 · 预期: 放行                           │")
    print("└" + "─" * 70 + "┘")
    run_console(5, 4)  # C-Suite L5 vs 战略 L5

    # Scenario 5: 密级跃升
    print()
    print("┌" + "─" * 70 + "┐")
    print("│  场景 5: DeskMate 访问 产品技术文档 · 预期: 放行 (L1>=L2? 不满足!)   │")
    print("└" + "─" * 70 + "┘")
    run_console(3, 5)  # DeskMate L1 vs 文档 L2


if __name__ == "__main__":
    main()
