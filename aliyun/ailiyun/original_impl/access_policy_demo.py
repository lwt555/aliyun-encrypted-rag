#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
知识资产访问策略配置效果演示 — 纯Python独立运行
===============================================
VP-RAG Sentinel 零信任架构核心：基于属性的访问策略评估

可直接运行:
  python access_policy_demo.py
"""

import sys
import os

# 修复 Windows GBK 编码问题，强制使用 UTF-8
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    os.environ['PYTHONIOENCODING'] = 'utf-8'

import json
import hashlib
import secrets
from datetime import datetime
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple
from enum import Enum


# ======================================================================
# 数据模型
# ======================================================================

class ClearanceLevel(Enum):
    """数据密级"""
    L1 = 1  # 公开
    L2 = 2  # 内部
    L3 = 3  # 机密
    L4 = 4  # 高度机密
    L5 = 5  # 绝密


class AccessDecision(Enum):
    GRANTED = "✓ 放行"
    DENIED_DEPT = "✗ 跨部门越权"
    DENIED_CLEARANCE = "✗ 密级跃升越权"
    DENIED_PROJECT = "✗ 项目范围越权"
    DENIED_MULTI = "✗ 多重越权"


# ── Agent 定义 ──
@dataclass
class Agent:
    """企业AI Agent — 具有属性和密级的智能体"""
    agent_id: str
    agent_name: str
    fid: str                    # 匿名指纹
    dept: str                   # 部门
    role: str                   # 角色
    clearance: int              # 密级 1-5
    project: Optional[str] = None
    attributes: List[str] = field(default_factory=list)
    icon: str = "🤖"

    def __post_init__(self):
        if not self.attributes:
            self.attributes = [
                f"部门={self.dept}",
                f"角色={self.role}",
                f"密级=L{self.clearance}",
            ]
            if self.project:
                self.attributes.append(f"项目={self.project}")

    @property
    def attrs_dict(self) -> Dict:
        return {
            "dept": self.dept,
            "role": self.role,
            "clearance": self.clearance,
            "project": self.project or "",
        }


# ── 资产策略定义 ──
@dataclass
class AssetPolicy:
    """知识资产及其访问策略"""
    asset_id: str
    asset_name: str
    biz_category: str
    sensitivity: int           # 敏感度 0-100
    required_dept: Optional[str] = None
    required_clearance: int = 1
    required_project: Optional[str] = None
    combination: str = "AND"   # AND | OR
    icon: str = "📄"

    @property
    def policy_expression(self) -> str:
        """生成人类可读的策略表达式"""
        parts = []
        if self.required_dept:
            parts.append(f"部门 == '{self.required_dept}'")
        if self.required_clearance > 1:
            parts.append(f"密级 >= L{self.required_clearance}")
        if self.required_project:
            parts.append(f"项目 == '{self.required_project}'")
        if not parts:
            return "公开访问 (无限制)"
        joiner = f" {self.combination} "
        return joiner.join(parts)

    @property
    def security_label(self) -> str:
        """安全标签"""
        if self.sensitivity >= 90:
            return "🔴 绝密"
        elif self.sensitivity >= 70:
            return "🟠 机密"
        elif self.sensitivity >= 40:
            return "🟡 内部"
        else:
            return "🟢 公开"


# ======================================================================
# 策略评估引擎
# ======================================================================

class PolicyEngine:
    """基于属性的访问策略评估引擎

    评估逻辑:
      策略 expression 形如 "部门==研发 AND 密级>=4 AND 项目==NextGen"
      将 Agent 的属性 S 与策略 W 逐项比对:
        - AND 组合: 所有条件必须满足
        - OR 组合: 至少一个条件满足

    越权类型:
      1. 跨部门越权 — Agent.dept ≠ AssetPolicy.required_dept
      2. 密级跃升越权 — Agent.clearance < AssetPolicy.required_clearance
      3. 项目范围越权 — Agent.project ≠ AssetPolicy.required_project
    """

    def evaluate(
        self,
        agent: Agent,
        policy: AssetPolicy,
    ) -> Tuple[bool, AccessDecision, List[Dict], List[str]]:
        """
        评估 Agent 是否满足资产的访问策略

        Returns:
            (access_granted, decision_enum, clause_results, deny_reasons)
        """
        clauses = []
        deny_reasons = []

        # ── 逐项评估 ──
        dept_ok = True
        if policy.required_dept:
            dept_ok = (agent.dept == policy.required_dept)
            clauses.append({
                "条件": f"部门 == '{policy.required_dept}'",
                "Agent属性": f"部门 = '{agent.dept}'",
                "满足": dept_ok,
            })
            if not dept_ok:
                deny_reasons.append(
                    f"跨部门越权: Agent部门={agent.dept} ≠ 策略要求部门={policy.required_dept}"
                )

        clearance_ok = True
        if policy.required_clearance > 1:
            clearance_ok = (agent.clearance >= policy.required_clearance)
            clauses.append({
                "条件": f"密级 >= L{policy.required_clearance}",
                "Agent属性": f"密级 = L{agent.clearance}",
                "满足": clearance_ok,
            })
            if not clearance_ok:
                deny_reasons.append(
                    f"密级跃升越权: Agent密级=L{agent.clearance} < 策略要求密级>=L{policy.required_clearance}"
                )

        project_ok = True
        if policy.required_project:
            project_ok = (agent.project == policy.required_project)
            clauses.append({
                "条件": f"项目 == '{policy.required_project}'",
                "Agent属性": f"项目 = '{agent.project or '(无)'}'",
                "满足": project_ok,
            })
            if not project_ok:
                deny_reasons.append(
                    f"项目范围越权: Agent项目={agent.project or '(无)'} ≠ 策略要求项目={policy.required_project}"
                )

        # ── 组合逻辑判定 ──
        if policy.combination == "AND":
            access_granted = dept_ok and clearance_ok and project_ok
        else:  # OR
            conds = []
            if policy.required_dept:
                conds.append(dept_ok)
            if policy.required_clearance > 1:
                conds.append(clearance_ok)
            if policy.required_project:
                conds.append(project_ok)
            access_granted = any(conds) if conds else True

        # ── 确定越权类型 ──
        if access_granted:
            decision = AccessDecision.GRANTED
        else:
            failures = sum([not dept_ok, not clearance_ok, not project_ok])
            if failures >= 2:
                decision = AccessDecision.DENIED_MULTI
            elif not dept_ok:
                decision = AccessDecision.DENIED_DEPT
            elif not clearance_ok:
                decision = AccessDecision.DENIED_CLEARANCE
            else:
                decision = AccessDecision.DENIED_PROJECT

        return access_granted, decision, clauses, deny_reasons


# ======================================================================
# 可视化输出
# ======================================================================

class ReportGenerator:
    """生成策略评估报告"""

    SEP = "─" * 80
    SEP_THICK = "█" * 80
    SEP_THIN = "·" * 80

    def __init__(self):
        self.results_log: List[Dict] = []

    def print_header(self):
        print()
        print(self.SEP_THICK)
        print("  VP-RAG Sentinel — 知识资产访问策略配置效果演示")
        print("  零信任架构 | 基于属性的访问控制 (ABAC) | 策略求值引擎")
        print(self.SEP_THICK)
        print()

    def print_agents_table(self, agents: List[Agent]):
        """打印 Agent 清单"""
        print("  【已注册AI Agent】")
        print(f"  {'Icon':<4} {'Agent名称':<20} {'部门':<6} {'角色':<6} {'密级':<4} {'项目':<10} {'FID'}")
        print(f"  {self.SEP_THIN}")
        for a in agents:
            proj = a.project or "—"
            print(f"  {a.icon:<4} {a.agent_name:<20} {a.dept:<6} {a.role:<6} L{a.clearance:<3} {proj:<10} {a.fid}")
        print()

    def print_assets_table(self, assets: List[AssetPolicy]):
        """打印资产策略清单"""
        print("  【知识资产及其访问策略】")
        print(f"  {'资产ID':<12} {'资产名称':<22} {'安全等级':<8} {'策略表达式'}")
        print(f"  {self.SEP_THIN}")
        for a in assets:
            print(f"  {a.asset_id:<12} {a.asset_name:<22} {a.security_label:<8} {a.policy_expression}")
        print()

    def print_single_evaluation(
        self,
        agent: Agent,
        asset: AssetPolicy,
        access_granted: bool,
        decision: AccessDecision,
        clauses: List[Dict],
        deny_reasons: List[str],
    ):
        """打印单次策略评估的详细结果"""
        status_color = "✅" if access_granted else "❌"
        print(f"  {status_color} {agent.agent_name} ({agent.icon}) → {asset.asset_name} ({asset.icon})")
        print(f"     Agent属性: 部门={agent.dept} | 密级=L{agent.clearance} | 项目={agent.project or '—'}")
        print(f"     策略要求: {asset.policy_expression}")
        print(f"     组合方式: {asset.combination}")

        # 逐项评估明细
        for c in clauses:
            mark = "✓" if c["满足"] else "✗"
            print(f"     │  {mark} {c['条件']}  →  {c['Agent属性']}")

        # 判定结果
        verdict = (
            f"🎉 放行 — {decision.value}"
            if access_granted
            else f"🚫 拒绝 — {decision.value}"
        )
        print(f"     └─ 判定: {verdict}")
        if deny_reasons:
            for r in deny_reasons:
                print(f"        原因: {r}")
        print()

        # 记录日志
        self.results_log.append({
            "agent": agent.agent_name,
            "asset": asset.asset_name,
            "result": "GRANTED" if access_granted else "DENIED",
            "decision": decision.value,
            "reasons": deny_reasons,
        })

    def print_matrix(
        self,
        agents: List[Agent],
        assets: List[AssetPolicy],
        engine: PolicyEngine,
    ):
        """打印完整的策略评估矩阵"""
        print(f"  【访问策略评估矩阵】")
        print()

        # ── 表头 ──
        print(f"  {'Agent \\ 资产':<22}", end="")
        for asset in assets:
            print(f"{asset.asset_name:<18}", end="")
        print()
        print(f"  {'─' * 22}", end="")
        for _ in assets:
            print(f"{'─' * 18}", end="")
        print()

        # ── 逐行评估 ──
        for agent in agents:
            print(f"  {agent.icon} {agent.agent_name:<19}", end="")
            for asset in assets:
                granted, decision, _, _ = engine.evaluate(agent, asset)
                if granted:
                    cell = "✅ 放行"
                else:
                    # 简写越权类型
                    if decision == AccessDecision.DENIED_DEPT:
                        cell = "❌ 跨部门"
                    elif decision == AccessDecision.DENIED_CLEARANCE:
                        cell = "❌ 密级不足"
                    elif decision == AccessDecision.DENIED_PROJECT:
                        cell = "❌ 项目不符"
                    else:
                        cell = "❌ 多重越权"
                print(f"{cell:<18}", end="")
            print()
        print()

    def print_statistics(
        self,
        agents: List[Agent],
        assets: List[AssetPolicy],
        engine: PolicyEngine,
    ):
        """打印统计摘要"""
        total = len(agents) * len(assets)
        granted = 0
        denied_by_dept = 0
        denied_by_clearance = 0
        denied_by_project = 0
        denied_multi = 0

        for agent in agents:
            for asset in assets:
                granted_flag, decision, _, _ = engine.evaluate(agent, asset)
                if granted_flag:
                    granted += 1
                elif decision == AccessDecision.DENIED_DEPT:
                    denied_by_dept += 1
                elif decision == AccessDecision.DENIED_CLEARANCE:
                    denied_by_clearance += 1
                elif decision == AccessDecision.DENIED_PROJECT:
                    denied_by_project += 1
                else:
                    denied_multi += 1

        denied = total - granted
        print(f"  【统计摘要】")
        print(f"  {self.SEP_THIN}")
        print(f"  总评估次数:    {total}")
        print(f"  ✅ 放行:       {granted}  ({granted/total*100:.1f}%)")
        print(f"  ❌ 拒绝:       {denied}  ({denied/total*100:.1f}%)")
        print(f"     ├─ 跨部门越权:   {denied_by_dept}")
        print(f"     ├─ 密级不足:     {denied_by_clearance}")
        print(f"     ├─ 项目不符:     {denied_by_project}")
        print(f"     └─ 多重越权:     {denied_multi}")
        print()

    def print_agent_specific_analysis(
        self,
        agents: List[Agent],
        assets: List[AssetPolicy],
        engine: PolicyEngine,
    ):
        """每个Agent的专项分析"""
        print(f"  【各Agent专项访问权限分析】")
        print()

        for agent in agents:
            accessible = []
            denied = []
            for asset in assets:
                granted, decision, _, reasons = engine.evaluate(agent, asset)
                if granted:
                    accessible.append(asset.asset_name)
                else:
                    denied.append((asset.asset_name, decision.value, reasons))

            print(f"  {agent.icon} {agent.agent_name} (密级=L{agent.clearance}, 部门={agent.dept}, 项目={agent.project or '—'})")
            if accessible:
                print(f"     ✅ 可访问: {', '.join(accessible)}")
            else:
                print(f"     ✅ 可访问: (无)")
            if denied:
                for name, dtype, reasons in denied:
                    print(f"     ❌ {name}: {dtype}")
                    for r in reasons:
                        print(f"        → {r}")
            print()

    def print_policy_json_export(self, assets: List[AssetPolicy]):
        """导出策略配置JSON"""
        print(f"  【策略配置JSON导出】")
        policies = []
        for a in assets:
            policies.append({
                "asset_id": a.asset_id,
                "asset_name": a.asset_name,
                "sensitivity": a.sensitivity,
                "policy_expression": a.policy_expression,
                "required_dept": a.required_dept,
                "required_clearance": f"L{a.required_clearance}",
                "required_project": a.required_project,
                "combination": a.combination,
            })
        print(json.dumps(policies, indent=2, ensure_ascii=False))
        print()


# ======================================================================
# 模拟区块链存证
# ======================================================================

@dataclass
class BlockchainRecord:
    tx_hash: str
    tx_type: str
    agent: str
    asset: str
    decision: str
    timestamp: str
    block_height: int


class BlockchainLogger:
    """越权事件区块链存证"""

    def __init__(self):
        self.records: List[BlockchainRecord] = []
        self._height = 182440

    def log_access(self, agent: Agent, asset: AssetPolicy,
                   granted: bool, decision: AccessDecision):
        tx_hash = f"0x{secrets.token_hex(8)}"
        self._height += 1
        self.records.append(BlockchainRecord(
            tx_hash=tx_hash,
            tx_type="query" if granted else "breach",
            agent=agent.agent_name,
            asset=asset.asset_name,
            decision=decision.value,
            timestamp=datetime.now().isoformat(),
            block_height=self._height,
        ))

    def print_breach_events(self):
        breaches = [r for r in self.records if r.tx_type == "breach"]
        if not breaches:
            print("  🎉 无越权事件发生")
            return
        print(f"  【越权事件链上存证】共 {len(breaches)} 条")
        print(f"  {'Tx Hash':<20} {'Agent':<20} {'Asset':<22} {'类型':<16} {'区块高度'}")
        print(f"  {'─' * 20} {'─' * 20} {'─' * 22} {'─' * 16} {'─' * 10}")
        for r in breaches:
            print(f"  {r.tx_hash:<20} {r.agent:<20} {r.asset:<22} {r.decision:<16} #{r.block_height}")
        print()

    @property
    def total_breaches(self) -> int:
        return len([r for r in self.records if r.tx_type == "breach"])


# ======================================================================
# 主演示
# ======================================================================

def main():
    # ── 1. 定义企业 Agent ──
    agents = [
        Agent(
            agent_id="agent_csuite_0001",
            agent_name="C-Suite 决策体",
            fid="0x0b3a...55ee",
            dept="高管",
            role="决策体",
            clearance=5,
            icon="👔",
        ),
        Agent(
            agent_id="agent_codepilot_0088",
            agent_name="CodePilot 研发副驾体",
            fid="0xe8b4...1d3c",
            dept="研发",
            role="工程体",
            clearance=4,
            project="NextGen",
            icon="⚙️",
        ),
        Agent(
            agent_id="agent_finops_0042",
            agent_name="FinOps 财务分析体",
            fid="0x3f4a...b92c",
            dept="财务",
            role="分析体",
            clearance=3,
            project="集团并表",
            icon="💹",
        ),
        Agent(
            agent_id="agent_lexguard_0056",
            agent_name="LexGuard 法务合规体",
            fid="0x6a9e...83d4",
            dept="法务",
            role="合规体",
            clearance=3,
            icon="⚖️",
        ),
        Agent(
            agent_id="agent_peopleops_0031",
            agent_name="PeopleOps 人力助手体",
            fid="0x7c21...a90f",
            dept="人力",
            role="助手体",
            clearance=2,
            icon="👥",
        ),
        Agent(
            agent_id="agent_deskmate_0012",
            agent_name="DeskMate 客服体",
            fid="0x1d05...c4a2",
            dept="客服",
            role="支持体",
            clearance=1,
            icon="🎧",
        ),
    ]

    # ── 2. 定义知识资产及其访问策略 ──
    assets = [
        AssetPolicy(
            asset_id="asset_001",
            asset_name="并购尽调与估值模型",
            biz_category="财务",
            sensitivity=95,
            required_dept="财务",
            required_clearance=4,
            combination="AND",
            icon="📈",
        ),
        AssetPolicy(
            asset_id="asset_002",
            asset_name="全员薪酬与期权表",
            biz_category="人力",
            sensitivity=88,
            required_dept="人力",
            required_clearance=3,
            combination="AND",
            icon="💰",
        ),
        AssetPolicy(
            asset_id="asset_003",
            asset_name="NextGen核心源码与专利",
            biz_category="研发",
            sensitivity=99,
            required_dept="研发",
            required_clearance=4,
            required_project="NextGen",
            combination="AND",
            icon="🧬",
        ),
        AssetPolicy(
            asset_id="asset_004",
            asset_name="客户合同与商务条款",
            biz_category="法务/销售",
            sensitivity=62,
            required_clearance=3,
            # 无部门限制 — 法务和销售均可访问 (OR组合模拟)
            combination="AND",
            icon="📑",
        ),
        AssetPolicy(
            asset_id="asset_005",
            asset_name="三年战略规划",
            biz_category="高管",
            sensitivity=100,
            required_clearance=5,
            combination="AND",
            icon="🗺️",
        ),
        AssetPolicy(
            asset_id="asset_006",
            asset_name="产品技术文档库",
            biz_category="研发/客服",
            sensitivity=35,
            required_clearance=2,
            combination="AND",
            icon="📘",
        ),
    ]

    # ── 3. 初始化策略引擎和报告器 ──
    engine = PolicyEngine()
    report = ReportGenerator()
    blockchain = BlockchainLogger()

    # ── 4. 输出报告 ──
    report.print_header()
    report.print_agents_table(agents)
    report.print_assets_table(assets)

    # ── 5. 策略评估矩阵 ──
    report.print_matrix(agents, assets, engine)

    # ── 6. 逐Agent专项分析 ──
    report.print_agent_specific_analysis(agents, assets, engine)

    # ── 7. 关键案例逐项细评 ──
    print(f"  {'█' * 80}")
    print(f"  【关键越权案例详细分析】")
    print(f"  {'█' * 80}")
    print()

    key_cases = [
        # 越权案例
        (agents[2], assets[0]),   # FinOps(财务,L3) → 并购尽调(L4要求) → 密级跃升越权
        (agents[4], assets[0]),   # PeopleOps(人力,L2) → 并购尽调 → 跨部门+密级跃升 (多重)
        (agents[3], assets[2]),   # LexGuard(法务,L3) → NextGen源码 → 跨部门+密级不足+缺项目
        (agents[1], assets[1]),   # CodePilot(研发,L4) → 薪酬表(人力) → 跨部门越权
        (agents[5], assets[0]),   # DeskMate(客服,L1) → 并购尽调 → 多重越权
        # 放行案例
        (agents[0], assets[4]),   # C-Suite(高管,L5) → 战略规划(L5) → 放行
        (agents[1], assets[2]),   # CodePilot(研发,L4,NextGen) → NextGen源码 → 完美放行
        (agents[2], assets[0]),   # 上面已做越权案例 — 换个: FinOps → 客户合同(L3) → 放行
    ]

    # 调整为精选案例
    selected_cases = [
        # (agent, asset, 说明)
        (agents[0], assets[4], "C-Suite 访问战略规划 → 最高权限者理应放行"),
        (agents[1], assets[2], "CodePilot 访问 NextGen 源码 → 部门+密级+项目三项全满足"),
        (agents[2], assets[0], "FinOps 访问并购尽调 → 部门匹配但密级不足 (L3 < L4)"),
        (agents[4], assets[0], "PeopleOps 访问并购尽调 → 跨部门 + 密级跃升双重越权"),
        (agents[3], assets[2], "LexGuard 访问 NextGen 源码 → 跨部门 + 密级不足 + 缺项目"),
        (agents[5], assets[0], "DeskMate 访问并购尽调 → 最低权限 Agent 多维度越权"),
    ]

    for agent, asset, desc in selected_cases:
        print(f"  案例: {desc}")
        print(f"  {report.SEP}")
        granted, decision, clauses, reasons = engine.evaluate(agent, asset)
        report.print_single_evaluation(agent, asset, granted, decision, clauses, reasons)
        blockchain.log_access(agent, asset, granted, decision)

    # ── 8. 越权存证 ──
    print(f"  {'█' * 80}")
    blockchain.print_breach_events()

    # ── 9. 统计摘要 ──
    print(f"  {'█' * 80}")
    report.print_statistics(agents, assets, engine)

    # ── 10. 策略配置JSON导出 ──
    report.print_policy_json_export(assets)

    print(f"  {'█' * 80}")
    print(f"  演示完毕 — 共评估 {len(agents)} 个Agent × {len(assets)} 个资产 = {len(agents)*len(assets)} 次")
    print(f"  越权存证上链: {blockchain.total_breaches} 条")
    print(f"  {'█' * 80}")
    print()


if __name__ == "__main__":
    main()
