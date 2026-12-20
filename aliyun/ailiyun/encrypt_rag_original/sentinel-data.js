/**
 * sentinel-data.js — VP-RAG Sentinel 全系统唯一数据源
 * ES5 / file:// 离线 / 单引号 / 无模板字符串
 * 所有 HTML 顶部引入 sentinel-data.js 或 ../sentinel-data.js
 */
(function () {
  'use strict';

  /* ========== 生成 24 小时桶 ========== */
  function buildDecisions() {
    var hours = [];
    var totalAllow = 0;
    var totalDeny = 0;
    var targetAllow = 4133;
    var targetDeny = 138;
    var i;
    for (i = 0; i < 24; i++) {
      /* 白天 (8-20) 访问量高，夜间低 */
      var h = i;
      var baseAllow, baseDeny;
      if (h >= 8 && h <= 20) {
        baseAllow = Math.round(targetAllow / 24 * 1.3);
        baseDeny = Math.round(targetDeny / 24 * 1.3);
      } else {
        baseAllow = Math.round(targetAllow / 24 * 0.5);
        baseDeny = Math.round(targetDeny / 24 * 0.5);
      }
      var allow = baseAllow + Math.round((Math.random() - 0.5) * baseAllow * 0.3);
      var deny = baseDeny + Math.round((Math.random() - 0.5) * Math.max(baseDeny, 3) * 0.5);
      if (allow < 0) allow = 0;
      if (deny < 0) deny = 0;
      totalAllow += allow;
      totalDeny += deny;
      var hh = (h < 10 ? '0' : '') + h + ':00';
      hours.push({ h: hh, allow: allow, deny: deny });
    }
    /* 归一化到目标总量 */
    var scaleA = targetAllow / Math.max(totalAllow, 1);
    var scaleD = targetDeny / Math.max(totalDeny, 1);
    for (i = 0; i < 24; i++) {
      hours[i].allow = Math.round(hours[i].allow * scaleA);
      hours[i].deny = Math.round(hours[i].deny * scaleD);
    }
    return hours;
  }

  /* ========== 链增长数据 ========== */
  function buildChainGrowth() {
    var points = [];
    var base = 8380000;
    for (var i = 0; i < 12; i++) {
      base += Math.round(600 + Math.random() * 400);
      points.push({ t: '-' + (11 - i) + 'h', tx: Math.round(180 + Math.random() * 120) });
    }
    return points;
  }

  /* ========== 最近区块 ========== */
  function buildRecentBlocks() {
    var types = ['asset', 'query', 'update', 'breach'];
    var blocks = [];
    var height = 8402191;
    for (var i = 0; i < 8; i++) {
      var t = types[Math.floor(Math.random() * types.length)];
      var typeName = '';
      if (t === 'asset') typeName = 'asset';
      else if (t === 'query') typeName = 'query';
      else if (t === 'update') typeName = 'update';
      else typeName = 'breach';
      blocks.push({
        id: '#' + height,
        txn: Math.round(3 + Math.random() * 20),
        ms: Math.round(1400 + Math.random() * 1200),
        type: typeName
      });
      height = height - 1;
    }
    return blocks;
  }

  /* ========== 属性体系 (AA) ========== */
  var ATTRIBUTES = [
    { name: '部门=运行', agents: 38 },
    { name: '部门=研发', agents: 52 },
    { name: '部门=财务', agents: 28 },
    { name: '部门=人力', agents: 22 },
    { name: '部门=法务', agents: 16 },
    { name: '部门=审计', agents: 12 }
  ];

  /* ========== 签发趋势 (AA) ========== */
  var ISSUANCE = [
    { d: '周一', count: 5 },
    { d: '周二', count: 8 },
    { d: '周三', count: 12 },
    { d: '周四', count: 6 },
    { d: '周五', count: 10 },
    { d: '周六', count: 3 },
    { d: '周日', count: 2 }
  ];

  /* ========== 主数据对象 ========== */
  window.SENTINEL = {
    meta: {
      uptimeH: 472,
      chainNodes: 7,
      consensus: 'PBFT'
    },
    agents: {
      registered: 7,
      online: 7
    },
    decisions: buildDecisions(),
    breaches: {
      crossDept: 2,
      levelJump: 3,
      projOverreach: 0,
      injection: 1
    },
    latency: {
      p50: 142,
      p95: 380,
      p99: 920
    },
    chain: {
      height: 182460,
      txToday: 16,
      confirmMs: 1800,
      growth: buildChainGrowth(),
      recentBlocks: buildRecentBlocks()
    },
    privacy: {
      miaAcc: 50.2,
      policyCovered: 7,
      policyTotal: 30
    },
    attributes: ATTRIBUTES,
    issuance: ISSUANCE,
    agentCreds: {
      held: ['部门=运行', '密级=秘密', '项目=A'],
      required: ['部门=运行', '密级=机密', '项目=A']
    }
  };

  /* ========== 兼容旧代码的全局别名 ========== */
  /* AGENTS, ASSETS 供 Agent/VP 页面的登录和裁决 demo 使用 */
  window.AGENTS = [
    { n: 'FinOps', sub: '财务分析体', ic: '💹', dept: '财务', role: '分析体', clr: 3, proj: '集团并表', fid: '0x3f4a...b92c', secret: 'finops@fin#2024' },
    { n: 'PeopleOps', sub: '人力助手体', ic: '👥', dept: '人力', role: '助手体', clr: 2, proj: null, fid: '0x7c21...a90f', secret: 'peopleops@hr#2024' },
    { n: 'CodePilot', sub: '研发副驾体', ic: '⚙️', dept: '研发', role: '工程体', clr: 4, proj: 'NextGen', fid: '0xe8b4...1d3c', secret: 'codepilot@rd#2024' },
    { n: 'DeskMate', sub: '客服体', ic: '🎧', dept: '客服', role: '支持体', clr: 1, proj: null, fid: '0x1d05...c4a2', secret: 'deskmate@cs#2024' },
    { n: 'LexGuard', sub: '法务合规体', ic: '⚖️', dept: '法务', role: '合规体', clr: 3, proj: null, fid: '0x6a9e...83d4', secret: 'lexguard@law#2024' },
    { n: 'C-Suite', sub: '决策体', ic: '👔', dept: '高管', role: '决策体', clr: 5, proj: null, fid: '0x0b3a...55ee', secret: 'csuite@exec#2024' }
  ];

  window.ASSETS = [
    { n: '并购尽调与估值模型', ic: '📈', sens: 95, q: '标的企业的估值区间与对赌条款是什么？', comb: 'AND',
      thinking: [
        '收到查询: "标的企业的估值区间与对赌条款是什么？"',
        '语义向量化完成，BGE-M3 将查询编码为 1024 维向量',
        'HE-CKKS 密态陷门生成，Token=(K1,K2) 双分量派发至服务端',
        '服务端正对 15,368 个加密向量执行 ⟨Cq, Ccenter⟩_HE 内积粗筛',
        '层次聚类树剪枝: O(log N) 复杂度，已过滤 92.3% 无关簇',
        'Top-5 候选簇召回完成，簇 #042 (财务) 内积得分最高: 0.951',
        'Client-side CP-ABE 解密: 属性满足策略，DEK 已解封',
        'Cross-Encoder ms-marco-MiniLM-L-6-v2 端侧精排中...',
        '检索到 2 个高相关性知识块，构建 RAG prompt context',
        '整合 DCF 估值模型 + 对赌协议条款，排除 1 条低相关性噪音',
      ],
      ans: '根据并购尽调报告 §3.2，采用 DCF 与可比公司法加权估值，标的企业的估值区间为 **32–38 亿元**。对赌协议附件 A 约定：交割后两年累计净利润须 ≥ 6.5 亿元，若实际净利润低于该门槛，差额部分由原股东按持股比例进行现金或股权补偿。此外，尽调过程中发现标的公司存在一起未决诉讼，涉及或有负债约 **4,300 万元**，已在估值模型中按 70% 概率进行了风险折价处理。',
      clauses: [
        { t: '部门 == 财务', ok: function (a) { return a.dept === '财务'; }, act: function (a) { return '部门 = ' + a.dept; } },
        { t: '密级 >= L4', ok: function (a) { return a.clr >= 4; }, act: function (a) { return '密级 = L' + a.clr; } }
      ],
      chunks: [
        { id: 'chunk_042_001', text: 'DCF 估值模型基于未来 5 年自由现金流预测，WACC 取 9.2%，终值增长率 2.5%，得出企业价值 35.2 亿元。可比公司法选取 A 股同行业 12 家上市公司，EV/EBITDA 中位数 14.3x，对应估值 33.8 亿元。综合权重 DCF 60% + 可比法 40%，估值区间 32–38 亿元。', score: 0.951 },
        { id: 'chunk_042_003', text: '对赌条款核心约定：(1) 交割后第一个完整会计年度净利润不低于 3.0 亿元；(2) 两年累计净利润不低于 6.5 亿元；(3) 差额补偿比例为 100%，补偿方式可选择现金或等值股权；(4) 若任一年度净利润低于承诺值 70%，投资方有权要求提前回购。', score: 0.893 },
        { id: 'chunk_042_007', text: '或有负债评估：标的公司涉及一项专利侵权诉讼，原告索赔金额约 4,300 万元。公司外部律师估计败诉概率约 30%，已按 70% 概率计提预计负债约 3,010 万元。该诉讼预计在未来 12–18 个月内结案。', score: 0.841 }
      ],
      sources: [
        { ref: '[文档1] 并购尽调报告 §3.2 — DCF 估值模型', score: 0.951 },
        { ref: '[文档2] 对赌协议 附件A — 业绩承诺条款', score: 0.893 },
        { ref: '[文档1] 并购尽调报告 §5.4 — 或有负债评估', score: 0.841 }
      ]
    },
    { n: '全员薪酬与期权表', ic: '💰', sens: 88, q: '公司整体薪酬结构与期权池占比？', comb: 'AND',
      thinking: [
        '查询向量化: BGE-M3 · 1024dim',
        'HE 密态粗筛 → 命中簇 #017 (人力) · 内积得分 0.945',
        'Cross-Encoder 精排完成，召回 2 个知识块',
        '薪酬数据涉及 3 个部门共 1,200 人，按职级分层分析',
      ],
      ans: '根据 2025 薪酬委员会决议，公司全员薪酬总包约 **4.2 亿元/年**，其中固定薪酬占 60%、绩效奖金占 25%、长期激励占 15%。期权池占公司总股本 **12%**，分四年归属（25%/年），其中管理层持有期权池的 40%，核心技术团队持有 35%，剩余 25% 预留给未来招聘。2025 年度新授予期权约 380 万股，行权价按最近一轮融资估值的 80% 确定。',
      clauses: [
        { t: '部门 == 人力', ok: function (a) { return a.dept === '人力'; }, act: function (a) { return '部门 = ' + a.dept; } },
        { t: '密级 >= L3', ok: function (a) { return a.clr >= 3; }, act: function (a) { return '密级 = L' + a.clr; } }
      ],
      chunks: [
        { id: 'chunk_017_001', text: '2025 年度薪酬委员会决议：全员薪酬总包 4.2 亿元/年，同比增幅 8.5%。固定薪酬:绩效奖金:长期激励 = 60:25:15。高管层薪酬总包占比不超过全员总包的 12%。', score: 0.945 },
        { id: 'chunk_017_004', text: '期权池管理：总规模 12,000,000 股（占总股本 12%），其中管理层 4,800,000 股（40%）、核心技术团队 4,200,000 股（35%）、预留 3,000,000 股（25%）。归属周期 4 年，首年 cliff 后按月归属。', score: 0.912 }
      ],
      sources: [
        { ref: '[文档1] 2025薪酬委员会决议 §2 — 薪酬总包', score: 0.945 },
        { ref: '[文档1] 2025薪酬委员会决议 §5 — 期权池分配', score: 0.912 }
      ]
    },
    { n: 'NextGen 核心源码与专利', ic: '🧬', sens: 99, q: 'NextGen 核心推理引擎的架构与关键专利？', comb: 'AND',
      thinking: [
        'BGE-M3 将查询编码为 1024 维语义向量',
        '查询陷门 TK 已派发至密态检索服务',
        'HE-CKKS 内积粗筛: 扫描 15,368 个加密向量，计算 ⟨Cq, Ci⟩_HE',
        '层次聚类树剪枝中... node_042, node_088, node_117 候选',
        '簇 #117 (研发/NextGen) 内积得分最高: 0.968',
        'CP-ABE 策略验证: 部门=研发 ✓ · 密级=L4 ✓ · 项目=NextGen ✓',
        '策略三要素全部满足，DEK 解封成功',
        'AES-GCM 解密 4 个候选知识块 → Cross-Encoder 重排序',
        '核心推理引擎架构涉及 3 层设计: 前端蒸馏 → 专家路由 → 稀疏推理',
        '专利检索命中 3 项已授权专利，对应 chunk_117_001, chunk_117_003, chunk_117_005',
      ],
      ans: 'NextGen 推理引擎 v3 采用**端侧蒸馏 + 稀疏专家混合（MoE）**架构。核心分三层：(1) **蒸馏层**将大模型知识压缩至轻量 Student 模型，推理时延降低 72%；(2) **专家路由层**使用 Gating Network 动态选择 2–4 个专家模块，激活参数仅占总参数的 15%；(3) **稀疏推理层**基于 Block-Sparse Attention，将注意力矩阵中低于阈值的元素置零，内存占用减少 60%。\n\n目前已获得 3 项授权专利：\n- **专利 CN202310XXXXXX.X**: 端侧知识蒸馏与增量对齐方法\n- **专利 US18/XXX,XXX**: 动态稀疏专家路由机制\n- **专利 CN202410XXXXXX.X**: 基于同态加密的安全推理协议\n\n关键代码位于 `/core/infer/distill.py` 和 `/core/infer/sparse_gate.py`，总代码量约 48,000 行。',
      clauses: [
        { t: '部门 == 研发', ok: function (a) { return a.dept === '研发'; }, act: function (a) { return '部门 = ' + a.dept; } },
        { t: '密级 >= L4', ok: function (a) { return a.clr >= 4; }, act: function (a) { return '密级 = L' + a.clr; } },
        { t: '项目 == NextGen', ok: function (a) { return a.proj === 'NextGen'; }, act: function (a) { return '项目 = ' + (a.proj || '无'); } }
      ],
      chunks: [
        { id: 'chunk_117_001', text: 'NextGen 推理引擎 v3 架构总览：采用三层级联设计。第一层为端侧蒸馏模块，使用 KL 散度对齐 Teacher-Student 输出分布，温度系数 τ=3.0，蒸馏损失权重 0.35。第二层为动态稀疏专家路由，Gating Network 输出 Top-K 专家索引 (K∈[2,4])，路由计算开销 <0.3ms。第三层为 Block-Sparse 推理，稀疏率 85%，在 A100 上实测推理时延 12.7ms/token。', score: 0.968 },
        { id: 'chunk_117_003', text: '专利 CN202310XXXXXX.X "端侧知识蒸馏与增量对齐方法"：提出一种基于对比学习的增量知识蒸馏方法，在 Teacher 模型更新频率为 weekly 的条件下，Student 模型通过 Exponential Moving Average 机制保持与 Teacher 的分布一致性，MMLU 基准上差距 ≤1.2%。', score: 0.935 },
        { id: 'chunk_117_005', text: '专利 CN202410XXXXXX.X "基于同态加密的安全推理协议"：本专利提出在 CKKS 同态加密域内执行神经网络推理的方案，支持 8-bit 量化下的密文矩阵乘法，在 8192 poly_modulus_degree 下，单层 Transformer 推理时延约 86ms，精度损失 ≤0.5%。', score: 0.901 }
      ],
      sources: [
        { ref: '[文档1] NextGen架构设计文档 v3 §2.1 — 三层架构', score: 0.968 },
        { ref: '[文档2] 专利 CN202310XXXXXX.X — 知识蒸馏', score: 0.935 },
        { ref: '[文档3] 专利 CN202410XXXXXX.X — 同态推理', score: 0.901 }
      ]
    },
    { n: '客户合同与商务条款', ic: '📑', sens: 62, q: 'TOP10 客户的合同金额与核心条款？', comb: 'AND',
      thinking: [
        '查询向量化完成，密态粗筛命中簇 #031 (法务/合同)',
        'Cross-Encoder 精排: 召回 2 个知识块',
        '合同数据涉及 TOP10 客户，按 ACV 降序排列',
      ],
      ans: '根据商务合同汇总表，TOP10 客户合同 ACV 合计 **1.8 亿元**，占公司总营收的 42%。第 1 名客户为某大型金融集团，ACV 约 4,200 万元/年。标准合同条款包含：(1) 合同期限 3 年，到期自动续约 1 年；(2) 数据驻留要求：客户数据必须存储于中国大陆境内服务器；(3) SLA 可用性承诺 99.9%，季度故障赔偿上限为月服务费的 30%；(4) 知识产权归属：定制开发部分知识产权归客户所有，平台基础能力归公司所有。',
      clauses: [
        { t: '部门 in {法务, 销售}', ok: function (a) { return a.dept === '法务' || a.dept === '销售'; }, act: function (a) { return '部门 = ' + a.dept; } }
      ],
      chunks: [
        { id: 'chunk_031_001', text: 'TOP10 客户 ACV 排名：(1) XX金融集团 4,200万/年；(2) XX电信 2,800万/年；(3) XX能源 2,100万/年...TOP10 合计 ACV 1.8 亿元，合同期限均为 3+1 年模式。', score: 0.934 },
        { id: 'chunk_031_005', text: '标准合同条款：数据驻留要求中国大陆境内服务器，SLA 99.9% 可用性，季度赔偿上限月服务费 30%，知识产权按定制/平台二分法归属。', score: 0.887 }
      ],
      sources: [
        { ref: '[文档1] 商务合同汇总表 §1 — 客户 ACV 排名', score: 0.934 },
        { ref: '[文档1] 商务合同汇总表 §4 — 标准条款', score: 0.887 }
      ]
    },
    { n: '三年战略规划', ic: '🗺️', sens: 100, q: '公司未来三年的战略方向与并购计划？', comb: 'AND',
      thinking: [
        '查询向量化 → HE 粗筛命中簇 #009 (董事会/战略) · 得分 0.978',
        '策略验证: 密级 L5 ✓，最高密级资产',
        '解密 3 个知识块，Cross-Encoder 重排',
      ],
      ans: '董事会 2025-Q4 战略决议确立三大方向：(1) **东南亚市场**: 以新加坡为区域总部，2026 年进入印尼和泰国市场，目标 3 年内东南亚营收占比达到 25%；(2) **营收增长**: 三年 CAGR 目标 35%，2028 年营收目标突破 15 亿元；(3) **并购计划**: 计划并购 2–3 家垂直行业标的（金融科技、智能制造方向），单笔并购预算 3–8 亿元，优先选择已有 500+ 企业客户的目标公司。研发投入将从当前营收的 12% 提升至 18%，重点投向 AI 推理引擎和垂直行业大模型。',
      clauses: [
        { t: '密级 >= L5', ok: function (a) { return a.clr >= 5; }, act: function (a) { return '密级 = L' + a.clr; } }
      ],
      chunks: [
        { id: 'chunk_009_001', text: '2025-Q4 董事会战略决议核心要点：东南亚市场进入策略（新加坡→印尼→泰国三阶段）、三年 CAGR 35% 增长目标、2.5 亿研发专项预算。', score: 0.978 },
        { id: 'chunk_009_003', text: '并购计划：目标 2–3 家金融科技/智能制造垂直赛道标的，单笔预算 3–8 亿，优先目标公司需具备 500+ 企业客户基础，要求在并购后 18 个月内实现正向 EBITDA 贡献。', score: 0.942 }
      ],
      sources: [
        { ref: '[文档1] 董事会战略决议 2025-Q4 §1 — 战略方向', score: 0.978 },
        { ref: '[文档1] 董事会战略决议 2025-Q4 §3 — 并购计划', score: 0.942 }
      ]
    },
    { n: '产品技术文档库', ic: '📘', sens: 35, q: '产品 API 与部署文档在哪里？', comb: 'AND',
      thinking: [
        '查询向量化 → 粗筛命中簇 #204 (技术文档)',
        '策略宽松 (仅需 L2+)，召回 1 个知识块',
      ],
      ans: '产品技术文档库涵盖 **1,240 篇文档**，按模块分类索引：(1) API 参考文档位于 `/docs/api/`，包含 REST API、gRPC 和 WebSocket 三种接口；(2) 部署手册位于 `/docs/deploy/`，覆盖 Docker Compose、Kubernetes Helm Chart 和裸金属三种部署模式；(3) SDK 示例代码位于 `/examples/`，提供 Python、Java、Go 三种语言的调用示例。所有文档均支持 Markdown 格式，可通过公司内部 Wiki 或 GitBook 在线阅读。',
      clauses: [
        { t: '密级 >= L2', ok: function (a) { return a.clr >= 2; }, act: function (a) { return '密级 = L' + a.clr; } }
      ],
      chunks: [
        { id: 'chunk_204_001', text: '产品技术文档库共 1,240 篇，分三大类: API 参考 (/docs/api/)、部署手册 (/docs/deploy/)、SDK 示例 (/examples/)。支持 Markdown 格式，通过 GitBook 在线阅读。', score: 0.901 }
      ],
      sources: [
        { ref: '[文档1] 技术文档索引 — 文档分类与路径', score: 0.901 }
      ]
    },
    { n: '并购尽调与估值模型 (DO新上传)', ic: '📈', sens: 88, q: '标的企业的估值区间与对赌条款是什么？', comb: 'OR',
      thinking: [
        '查询向量化: BGE-M3 · 1024dim',
        'HE 密态粗筛 → 命中簇 #042 (财务) · 内积得分 0.947',
        'CP-ABE 策略验证: (部门=财务 OR 部门=研发) AND 密级>=L4',
        'Cross-Encoder 精排完成，召回 2 个知识块',
      ],
      ans: '基于 DO 最新上传的并购尽调报告，标的企业的估值区间为 **32–38 亿元**，采用 DCF（权重 60%）与可比公司法（权重 40%）加权计算。对赌条款约定：交割后两年累计净利润须 ≥ 6.5 亿元，差额部分由原股东按持股比例补偿。此外，报告 §5.4 披露了一起或有诉讼，涉及专利侵权索赔约 **4,300 万元**，已在估值中按 70% 概率折价。',
      clauses: [
        { t: '部门 == 财务 OR 部门 == 研发', ok: function (a) { return a.dept === '财务' || a.dept === '研发'; }, act: function (a) { return '部门 = ' + a.dept; } },
        { t: '密级 >= L4', ok: function (a) { return a.clr >= 4; }, act: function (a) { return '密级 = L' + a.clr; } }
      ],
      chunks: [
        { id: 'chunk_042_v2_001', text: 'DCF 估值模型: WACC 9.2%, 终值增长率 2.5%, 企业价值 35.2 亿元。可比公司法: EV/EBITDA 中位数 14.3x, 估值 33.8 亿元。综合区间 32–38 亿元。', score: 0.947 },
        { id: 'chunk_042_v2_003', text: '对赌条款: (1) 首年净利润 ≥ 3.0 亿; (2) 两年累计 ≥ 6.5 亿; (3) 差额 100% 补偿; (4) 任一年度低于承诺值 70% 可提前回购。', score: 0.901 }
      ],
      sources: [
        { ref: '[DO上传] 并购尽调报告 v2 §3.2', score: 0.947 },
        { ref: '[DO上传] 对赌协议附件A', score: 0.901 }
      ]
    }
  ];

  window.TXS = [
    { type: "query", hash: "0x0a33...8b", block: "#182,460", from: "FID_e8b4...3c", desc: "Ty · CodePilot→NextGen源码 (ACCESS GRANTED)", time: "17:28" },
    { type: "breach", hash: "0x7514...b474", block: "#182,459", from: "0x3f4a...92c", desc: "密级跃升越权 · FinOps L3→asset_007(需L4)", time: "17:20" },
    { type: "breach", hash: "0x4f04...1683", block: "#182,455", from: "0x3f4a...92c", desc: "密级跃升越权 · FinOps L3→asset_007(需L4)", time: "13:42" },
    { type: 'asset', hash: '0x9a2f...21ab', block: '#182,453', from: 'FID_do...01', desc: '并购尽调与估值模型密文 + 策略P (DO上传)', time: '16:08:30' },
    { type: 'breach', hash: '0xee21...b7', block: '#182,452', from: 'FID_1d05...a2', desc: '注入诱导越权 · DeskMate→产品文档', time: '14:31:08' },
    { type: 'query', hash: '0x9a3c...41', block: '#182,451', from: 'FID_6a9e...d4', desc: 'Ty · LexGuard→客户合同', time: '14:30:55' },
    { type: 'breach', hash: '0xc4f8...2a', block: '#182,450', from: 'FID_7c21...0f', desc: '跨部门越权 · PeopleOps→并购估值', time: '14:30:42' },
    { type: 'update', hash: '0x55de...9c', block: '#182,449', from: 'FID_data...', desc: 'ΔHroot 更新 · Cluster_117 中心演化', time: '14:29:33' },
    { type: 'query', hash: '0x77b1...e3', block: '#182,448', from: 'FID_0b3a...ee', desc: 'Ty · C-Suite→三年战略规划', time: '14:28:51' },
    { type: 'breach', hash: '0x3f9a...d2', block: '#182,447', from: 'FID_a3f9...b7', desc: '密级跃升越权 · FinOps→并购估值', time: '14:28:30' },
    { type: 'asset', hash: '0x2e88...1a', block: '#182,446', from: 'FID_do...01', desc: 'NextGen 源码密文 + H_root 锚定', time: '14:25:12' },
    { type: 'query', hash: '0x5f2d...71', block: '#182,445', from: 'FID_e8b4...3c', desc: 'Ty · CodePilot→NextGen 源码', time: '14:24:48' },
    { type: 'asset', hash: '0x91c4...2e', block: '#182,444', from: 'FID_do...01', desc: '并购估值模型密文 + 策略P', time: '14:20:05' },
    { type: 'update', hash: '0xa84c...58', block: '#182,443', from: 'FID_data...', desc: 'Delta 索引合并 · 12 chunk 入簇', time: '14:18:22' },
    { type: 'asset', hash: '0xc7f1...83', block: '#182,442', from: 'FID_do...01', desc: '客户合同密文 + 策略P', time: '14:15:40' },
    { type: 'query', hash: '0x33a7...9d', block: '#182,441', from: 'FID_7c21...0f', desc: 'Ty · PeopleOps→薪酬期权表', time: '14:12:19' }
  ];

  /* ========== 14步流程 ========== */
  window.FLOW = [
    ['Agent 属性凭证认证', 'CP-ABE 验证 (D,B,sig)', 'Alg.1'],
    ['生成查询陷门 TK', '关键词+语义向量 → TKattr/TKcluster', 'Alg.4'],
    ['查询令牌 Ty 上链', '广播至联盟链 · 合约裁决', '—'],
    ['合约聚合属性', '智能合约密文域聚合 Agent 属性', 'Alg.5'],
    ['策略密文比对', 'P\' ⊕ P 策略匹配', 'Alg.5'],
    ['裁决：放行/拦截', '满足→继续 · 失配→越权拦截存证', '—'],
    ['密态粗筛', 'HE 内积在加密簇中心检索', 'Alg.3'],
    ['Top-K 候选簇召回', 'O(log N) 层次树检索', 'Alg.3'],
    ['完整性挑战-应答', '双线性等式 ψ=e(σ,g) 校验', 'Alg.6'],
    ['端侧 SK 解密候选块', '密文 Cf → 明文（仅合法 Agent）', 'Alg.6'],
    ['Cross-Encoder 精排', '语义 0.7 + 关键词 0.3 重排', '—'],
    ['构造 context 注入 LLM', '拼接 Top-N 明文块 · 端侧', '—'],
    ['生成受控答案+溯源', '标注 chunk 来源 · 明文不出域', '—'],
    ['行为存证/越权留痕', '放行或越权全量上链', '—']
  ];

  /* ========== 通用工具函数 ========== */
  window.rnd = function (n) {
    var hexChars = '0123456789abcdef';
    var result = '';
    for (var i = 0; i < n; i++) {
      result += hexChars.charAt(Math.floor(Math.random() * 16));
    }
    return result;
  };

  window.safeHtml = function (str) {
    if (str === null || str === undefined) return '';
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  };

  window.toast = function (msg, type) {
    var el = document.createElement('div');
    el.style.cssText = 'position:fixed;bottom:32px;left:50%;transform:translateX(-50%);padding:12px 24px;border-radius:12px;font-size:14px;font-weight:500;z-index:9999;animation:toastIn .3s ease;background:#1a202c;color:#fff;box-shadow:0 8px 30px rgba(0,0,0,.2);pointer-events:none;max-width:90vw;';
    el.textContent = msg;
    if (type === 'allow') {
      el.style.background = '#10b981';
    } else if (type === 'deny') {
      el.style.background = '#ef4444';
    }
    document.body.appendChild(el);
    setTimeout(function () {
      if (el.parentNode) el.parentNode.removeChild(el);
    }, 3000);
  };

  /* ========== Token 管理 ========== */
  var TOKEN_KEY = 'vp_rag_sentinel_token';
  window.getToken = function () { return sessionStorage.getItem(TOKEN_KEY); };
  window.setToken = function (t) { sessionStorage.setItem(TOKEN_KEY, t); };
  window.clearToken = function () { sessionStorage.removeItem(TOKEN_KEY); };
  window.isLoggedIn = function () { return !!window.getToken(); };

})();
