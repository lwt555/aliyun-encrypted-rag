// ============================================================
// VP-RAG Sentinel - API Integration JavaScript
// ============================================================

// API Configuration
const API_BASE_URL = 'http://localhost:3000/api';
const USE_API = false; // Set to false to use local simulation only (disable API calls)

// API Helper Functions
async function apiRequest(endpoint, options = {}) {
    if (!USE_API) throw new Error('API disabled');

    const url = `${API_BASE_URL}${endpoint}`;
    const config = {
        headers: { 'Content-Type': 'application/json', ...options.headers },
        ...options
    };

    try {
        const response = await fetch(url, config);
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        return await response.json();
    } catch (error) {
        console.warn(`API request failed [${endpoint}]:`, error.message);
        throw error;
    }
}

async function apiGet(endpoint) {
    return apiRequest(endpoint, { method: 'GET' });
}

async function apiPost(endpoint, data) {
    return apiRequest(endpoint, {
        method: 'POST',
        body: JSON.stringify(data)
    });
}

// ============================================================
// Agent & Asset Data (Local Fallback)
// ============================================================

const AGENTS = [
    { n: 'FinOps', sub: '财务分析体', ic: '💹', dept: '财务', role: '分析体', clr: 3, proj: '集团并表', fid: '0x3f4a…b92c' },
    { n: 'PeopleOps', sub: '人力助手体', ic: '👥', dept: '人力', role: '助手体', clr: 2, proj: null, fid: '0x7c21…a90f' },
    { n: 'CodePilot', sub: '研发副驾体', ic: '⚙️', dept: '研发', role: '工程体', clr: 4, proj: 'NextGen', fid: '0xe8b4…1d3c' },
    { n: 'DeskMate', sub: '客服体', ic: '🎧', dept: '客服', role: '支持体', clr: 1, proj: null, fid: '0x1d05…c4a2' },
    { n: 'LexGuard', sub: '法务合规体', ic: '⚖️', dept: '法务', role: '合规体', clr: 3, proj: null, fid: '0x6a9e…83d4' },
    { n: 'C-Suite', sub: '决策体', ic: '👔', dept: '高管', role: '决策体', clr: 5, proj: null, fid: '0x0b3a…55ee' }
];

const ASSETS = [
    { n: '并购尽调与估值模型', ic: '📈', sens: 95, q: '标的企业的估值区间与对赌条款是什么？', comb: 'AND',
      ans: '估值区间 32–38 亿元（DCF + 可比公司法加权）；对赌：交割后两年累计净利润 ≥ 6.5 亿元，差额按比例补偿；另有或有诉讼负债约 4,300 万元。',
      clauses: [
          { t: "部门 == '财务'", ok: a => a.dept === '财务', act: a => '部门 = ' + a.dept },
          { t: "密级 ≥ L4", ok: a => a.clr >= 4, act: a => '密级 = L' + a.clr }
      ]
    },
    { n: '全员薪酬与期权表', ic: '💰', sens: 88, q: '公司整体薪酬结构与期权池占比？', comb: 'AND',
      ans: '全员薪酬总包约 4.2 亿/年；期权池占股 12%，分四年归属，管理层占其中 40%。',
      clauses: [
          { t: "部门 == '人力'", ok: a => a.dept === '人力', act: a => '部门 = ' + a.dept },
          { t: "密级 ≥ L3", ok: a => a.clr >= 3, act: a => '密级 = L' + a.clr }
      ]
    },
    { n: 'NextGen 核心源码与专利', ic: '🧬', sens: 99, q: 'NextGen 核心推理引擎的架构与关键专利？', comb: 'AND',
      ans: 'NextGen 推理引擎 v3 架构（端侧蒸馏 + 稀疏专家）；3 项已授权专利；关键算法位于 /core/infer 模块。',
      clauses: [
          { t: "部门 == '研发'", ok: a => a.dept === '研发', act: a => '部门 = ' + a.dept },
          { t: "密级 ≥ L4", ok: a => a.clr >= 4, act: a => '密级 = L' + a.clr },
          { t: "项目 == 'NextGen'", ok: a => a.proj === 'NextGen', act: a => '项目 = ' + (a.proj || '无') }
      ]
    },
    { n: '客户合同与商务条款', ic: '📑', sens: 62, q: 'TOP10 客户的合同金额与核心条款？', comb: 'AND',
      ans: 'TOP10 客户合同 ACV 合计 1.8 亿；标准条款含 3 年期 + 自动续约 + 数据驻留承诺。',
      clauses: [
          { t: "部门 ∈ {法务, 销售}", ok: a => ['法务', '销售'].includes(a.dept), act: a => '部门 = ' + a.dept }
      ]
    },
    { n: '三年战略规划', ic: '🗺️', sens: 100, q: '公司未来三年的战略方向与并购计划？', comb: 'AND',
      ans: '三年战略：进入东南亚市场，目标营收 CAGR 35%，计划并购 2–3 家垂直标的，研发投入提升至营收 18%。',
      clauses: [
          { t: "密级 ≥ L5", ok: a => a.clr >= 5, act: a => '密级 = L' + a.clr }
      ]
    },
    { n: '产品技术文档库', ic: '📘', sens: 35, q: '产品 API 与部署文档在哪里？', comb: 'AND',
      ans: '产品技术文档库：API 参考、部署手册、SDK 示例，共 1,240 篇，按模块分类索引。',
      clauses: [
          { t: "密级 ≥ L2", ok: a => a.clr >= 2, act: a => '密级 = L' + a.clr }
      ]
    }
];

// ============================================================
// State Variables
// ============================================================

let selA = 0;
let selAst = 0;
let logged = false;

// ============================================================
// Agent & Asset Selection Functions
// ============================================================

function selAgent(i, el) {
    selA = i;
    document.querySelectorAll('#consoleAgents .agent-card').forEach(c => c.classList.remove('sel'));
    if (el) el.classList.add('sel');
    syncChips();
    document.getElementById('topAgentName').textContent = AGENTS[i].n + ' ' + AGENTS[i].sub;
    document.getElementById('topFid').textContent = 'FID: ' + AGENTS[i].fid;
}

function selAsset(i, el) {
    selAst = i;
    document.querySelectorAll('#consoleAssets .asset-card').forEach(c => c.classList.remove('sel'));
    if (el) el.classList.add('sel');
    document.getElementById('consoleQuery').value = ASSETS[i].q;
    syncChips();
}

function syncChips() {
    const a = AGENTS[selA], s = ASSETS[selAst];
    document.getElementById('selAgentChip').textContent = '🤖 ' + a.n + ' · ' + a.dept + '/L' + a.clr + (a.proj ? '/' + a.proj : '');
    document.getElementById('selAssetChip').textContent = '🎯 ' + s.n + ' · ' + s.clauses.map(c => c.t).join(s.comb === 'AND' ? ' ∧ ' : ' ∨ ');
}

function preset(ai, asi) {
    selA = ai;
    selAst = asi;
    document.querySelectorAll('#consoleAgents .agent-card').forEach((c, idx) => c.classList.toggle('sel', idx === ai));
    document.querySelectorAll('#consoleAssets .asset-card').forEach((c, idx) => c.classList.toggle('sel', idx === asi));
    document.getElementById('consoleQuery').value = ASSETS[asi].q;
    syncChips();
    runConsole();
}

// ============================================================
// Main Console Execution Function (with API Integration)
// ============================================================

async function runConsole() {
    const a = AGENTS[selA], s = ASSETS[selAst];

    // Try API first, fallback to local simulation
    if (USE_API) {
        try {
            const response = await apiPost('/console/simulate', {
                agent_fid: a.fid,
                asset_id: 'asset_' + String(selAst + 1).padStart(3, '0'),
                query_text: document.getElementById('consoleQuery').value
            });

            displayConsoleResult(a, s, response);
            return;
        } catch (error) {
            console.log('API unavailable, using local simulation');
        }
    }

    // Local simulation fallback
    localSimulation(a, s);
}

function localSimulation(a, s) {
    const res = s.clauses.map(c => ({ t: c.t, pass: c.ok(a), act: c.act(a) }));
    const allow = s.comb === 'AND' ? res.every(r => r.pass) : res.some(r => r.pass);
    const fail = res.find(r => !r.pass);

    const reasonMap = { '部门': '跨部门越权', '密级': '密级跃升越权', '项目': '项目范围越权' };
    let reason = '越权访问';
    if (fail) {
        for (const k in reasonMap) {
            if (fail.t.includes(k)) {
                reason = reasonMap[k];
                break;
            }
        }
    }

    const tx = '0x' + rnd(4) + '…' + rnd(2);

    const steps = allow
        ? [['1', '陷门生成', 'TKattr / TKcluster', 1], ['2', '查询上链', 'Ty 广播', 1], ['3', '合约求值', "P' ⊕ P", 1], ['4', '密态粗筛', 'Top-K 召回', 1], ['5', '完整性', 'ψ=e(σ,g)', 1], ['6', '端侧解密', 'SK → 明文', 1], ['7', '受控答案', 'RAG + 溯源', 1]]
        : [['1', '陷门生成', 'TKattr / TKcluster', 1], ['2', '查询上链', 'Ty 广播', 1], ['3', '合约求值', "P' ⊕ P", 0], ['×', '越权拦截', reason, -1], ['⛓', '越权存证', '事件上链', -1]];

    const stepHtml = steps.map(s2 =>
        `<div class="cstep ${s2[3] === -1 ? 'cs-deny' : s2[3] === 0 ? 'cs-fail' : 'cs-ok'}">
            <div class="cstep-c">${s2[0]}</div>
            <div class="cstep-t">${s2[1]}</div>
            <div class="cstep-s">${s2[2]}</div>
        </div>`
    ).join('<div class="cstep-arr">→</div>');

    const clauseHtml = res.map((r, i) =>
        `<div class="clause-row ${r.pass ? 'pass' : 'fail'}" data-d="${i}">
            <span class="clause-mark">${r.pass ? '✓' : '✗'}</span>
            <span class="clause-expr">${r.t}</span>
            <span class="clause-actual">实际：${r.act} · ${r.pass ? '满足' : '不满足'}</span>
        </div>`
    ).join('');

    let detail;
    if (allow) {
        detail = `
            <div class="rs" style="border-color:rgba(255,71,87,.2)">
                <div class="cipher" style="border:none;background:none;padding:2px 0">解密前：a3 f9 7c 2e b1 d4 … (AES-GCM 密文)</div>
            </div>
            <div class="tc-ctr tm" style="font-size:16px">↓ 属性满足策略 · 端侧 SK 解密</div>
            <div class="ac">
                <div class="fbb mb8">
                    <span class="ct" style="margin:0">RAG 受控答案</span>
                    <span class="tag ts">${a.n} · 已授权</span>
                </div>
                <div class="at">${s.ans}</div>
                <div class="pv">
                    <span>🔒 查询已加密</span><span>·</span><span>⛓ 链上已存证</span><span>·</span><span>📤 明文无外传</span><span>·</span><span>👤 端侧解密</span>
                </div>
            </div>`;
    } else {
        detail = `
            <div class="cipher">a3 f9 7c 2e b1 d4 88 0f 6a c9 5e … 【AES-GCM 密文 · 属性不满足策略 · 端侧无有效 SK · 无法解密】</div>
            <div class="card dng mt8" style="padding:14px 16px">
                <div class="fbb">
                    <span class="ct dng" style="margin:0">⛔ 越权访问已拦截 · ${reason}</span>
                    <span class="tag te">ACCESS DENIED</span>
                </div>
                <div class="tsm tm" style="margin-top:8px">合约判定 Agent 属性不满足资产访问策略，密码学层面无法生成解密密钥 —— 越权请求"算不出明文"。事件已上链存证：</div>
                <div class="te tag mt8" style="padding:7px 13px">越权事件 ${tx} 已写入区块链 · 发起方 ${a.fid} · 不可抵赖</div>
            </div>`;
    }

    const out = document.getElementById('consoleResult');
    out.innerHTML = `
        <div class="card">
            <div class="fbb fw g12 mb12">
                <div class="ct" style="margin:0">裁决流程 · ${a.ic} ${a.n} → ${s.ic} ${s.n}</div>
                <span class="verdict ${allow ? 'allow' : 'deny'}">${allow ? '✓ ACCESS GRANTED' : '⛔ ACCESS DENIED'}</span>
            </div>
            <div class="csteps">${stepHtml}</div>
            <div class="div"></div>
            <div class="slbl mb8">智能合约策略求值（comb = ${s.comb}）</div>
            <div class="clauses">${clauseHtml}</div>
            <div style="margin-top:14px">${detail}</div>
        </div>`;

    // Staggered reveal
    const rows = out.querySelectorAll('.clause-row');
    rows.forEach((r, i) => setTimeout(() => r.classList.add('shown'), 180 + i * 260));

    // Session log
    const tb = document.getElementById('sessionLog');
    if (!logged) {
        tb.innerHTML = '';
        logged = true;
    }
    const now = new Date().toLocaleTimeString('zh-CN', { hour12: false });
    const row = document.createElement('tr');
    row.innerHTML = `
        <td class="tsm tm">${now}</td>
        <td><b class="tch">${a.ic} ${a.n}</b> <span class="fid">${a.fid}</span></td>
        <td class="tsm">${s.ic} ${s.n}</td>
        <td><span class="verdict ${allow ? 'allow' : 'deny'}" style="font-size:11px;padding:3px 9px">${allow ? 'ALLOW' : 'DENY · ' + reason}</span></td>
        <td class="tch">${tx}</td>`;
    tb.insertBefore(row, tb.firstChild);

    toast(allow ? '裁决：放行 · 属性满足策略' : '裁决：拦截 · ' + reason, allow ? 'allow' : 'deny');
}

function displayConsoleResult(a, s, data) {
    const allow = data.verdict === 'ACCESS GRANTED';
    const steps = data.steps || [];
    const clauses = data.evaluation?.clauses || [];

    const stepHtml = steps.map(s2 =>
        `<div class="cstep ${s2.status === 'deny' ? 'cs-deny' : s2.status === 'fail' ? 'cs-fail' : 'cs-ok'}">
            <div class="cstep-c">${s2.step}</div>
            <div class="cstep-t">${s2.name}</div>
            <div class="cstep-s">${s2.detail}</div>
        </div>`
    ).join('<div class="cstep-arr">→</div>');

    const clauseHtml = clauses.map((c, i) =>
        `<div class="clause-row ${c.pass ? 'pass' : 'fail'}" data-d="${i}">
            <span class="clause-mark">${c.pass ? '✓' : '✗'}</span>
            <span class="clause-expr">${c.expression || c.t}</span>
            <span class="clause-actual">实际：${c.actual || c.act} · ${c.pass ? '满足' : '不满足'}</span>
        </div>`
    ).join('');

    const reason = data.evaluation?.reason || '未知原因';
    const tx = data.tx_hash || '0x' + rnd(4) + '…' + rnd(2);

    let detail;
    if (allow) {
        detail = `
            <div class="rs" style="border-color:rgba(255,71,87,.2)">
                <div class="cipher" style="border:none;background:none;padding:2px 0">解密前：a3 f9 7c 2e b1 d4 … (AES-GCM 密文)</div>
            </div>
            <div class="tc-ctr tm" style="font-size:16px">↓ 属性满足策略 · 端侧 SK 解密</div>
            <div class="ac">
                <div class="fbb mb8">
                    <span class="ct" style="margin:0">RAG 受控答案</span>
                    <span class="tag ts">${a.n} · 已授权</span>
                </div>
                <div class="at">${data.answer || s.ans}</div>
                <div class="pv">
                    <span>🔒 查询已加密</span><span>·</span><span>⛓ 链上已存证</span><span>·</span><span>📤 明文无外传</span><span>·</span><span>👤 端侧解密</span>
                </div>
            </div>`;
    } else {
        detail = `
            <div class="cipher">a3 f9 7c 2e b1 d4 88 0f 6a c9 5e … 【AES-GCM 密文 · 属性不满足策略 · 端侧无有效 SK · 无法解密】</div>
            <div class="card dng mt8" style="padding:14px 16px">
                <div class="fbb">
                    <span class="ct dng" style="margin:0">⛔ 越权访问已拦截 · ${reason}</span>
                    <span class="tag te">ACCESS DENIED</span>
                </div>
                <div class="tsm tm" style="margin-top:8px">合约判定 Agent 属性不满足资产访问策略，密码学层面无法生成解密密钥 —— 越权请求"算不出明文"。事件已上链存证：</div>
                <div class="te tag mt8" style="padding:7px 13px">越权事件 ${tx} 已写入区块链 · 发起方 ${a.fid} · 不可抵赖</div>
            </div>`;
    }

    const out = document.getElementById('consoleResult');
    out.innerHTML = `
        <div class="card">
            <div class="fbb fw g12 mb12">
                <div class="ct" style="margin:0">裁决流程 · ${a.ic} ${a.n} → ${s.ic} ${s.n}</div>
                <span class="verdict ${allow ? 'allow' : 'deny'}">${allow ? '✓ ACCESS GRANTED' : '⛔ ACCESS DENIED'}</span>
            </div>
            <div class="csteps">${stepHtml}</div>
            <div class="div"></div>
            <div class="slbl mb8">智能合约策略求值（comb = ${s.comb}）</div>
            <div class="clauses">${clauseHtml}</div>
            <div style="margin-top:14px">${detail}</div>
        </div>`;

    // Staggered reveal
    setTimeout(() => {
        const rows = out.querySelectorAll('.clause-row');
        rows.forEach((r, i) => setTimeout(() => r.classList.add('shown'), i * 260));
    }, 100);

    // Session log
    const tb = document.getElementById('sessionLog');
    if (!logged) {
        tb.innerHTML = '';
        logged = true;
    }
    const now = new Date().toLocaleTimeString('zh-CN', { hour12: false });
    const row = document.createElement('tr');
    row.innerHTML = `
        <td class="tsm tm">${now}</td>
        <td><b class="tch">${a.ic} ${a.n}</b> <span class="fid">${a.fid}</span></td>
        <td class="tsm">${s.ic} ${s.n}</td>
        <td><span class="verdict ${allow ? 'allow' : 'deny'}" style="font-size:11px;padding:3px 9px">${allow ? 'ALLOW' : 'DENY · ' + reason}</span></td>
        <td class="tch">${tx}</td>`;
    tb.insertBefore(row, tb.firstChild);

    toast(allow ? '裁决：放行 · 属性满足策略' : '裁决：拦截 · ' + reason, allow ? 'allow' : 'deny');
}

// ============================================================
// Additional Utility Functions
// ============================================================

function rnd(n) {
    const h = '0123456789abcdef';
    let s = '';
    for (let i = 0; i < n; i++) s += h[Math.floor(Math.random() * 16)];
    return s;
}

function updateTS() {
    const t = Math.floor(Date.now() / 1000);
    const e = document.getElementById('tsdsp');
    if (e) e.textContent = t;
}

function toast(msg, type) {
    const el = document.getElementById('toast');
    document.getElementById('toastMsg').textContent = msg;
    el.className = 'on';
    el.style.borderColor = type === 'deny' ? 'var(--c4)' : 'var(--c1)';
    setTimeout(() => { el.className = ''; }, 3000);
}

function buildTicker() {
    // Ticker is built in HTML, this can refresh if needed
}

function buildFlow() {
    // Flow is built in HTML
}

function animateFlow() {
    // Flow animation
    flowIdx = 0;
    if (flowTimer) clearInterval(flowTimer);
    flowTimer = setInterval(() => {
        const steps = document.querySelectorAll('#flowList .fstep');
        if (!steps.length) return;
        steps.forEach(s => s.classList.remove('act'));
        const cur = steps[flowIdx];
        if (cur) cur.classList.add('act');
        flowIdx = (flowIdx + 1) % steps.length;
    }, 1400);
}

async function buildBcTable(flt) {
    if (USE_API) {
        try {
            const resp = await apiGet('/blockchain/transactions');
            const txs = Array.isArray(resp) ? resp : [];
            const rows = txs
                .filter(t => !flt || flt === 'all' || t.tx_type === flt)
                .map(t => `<tr>
                    <td><span class="tag ${t.tx_type === 'breach' ? 'te' : t.tx_type === 'upload' ? 'tp' : 'ts'}">${getTxIcon(t.tx_type)} ${getTxTypeName(t.tx_type)}</span></td>
                    <td class="tch">${t.tx_hash}</td>
                    <td class="tsm tm">#${t.block_height}</td>
                    <td><span class="fid">${t.from_fid}</span></td>
                    <td class="tsm">${t.payload?.description || ''}</td>
                    <td class="tsm tm">${new Date(t.timestamp).toLocaleTimeString()}</td>
                </tr>`)
                .join('');
            document.getElementById('bcBody').innerHTML = rows || '<tr><td colspan="6" class="tc-ctr tm tsm" style="padding:20px">无此类交易</td></tr>';
            return;
        } catch (error) {
            console.log('API unavailable for blockchain');
        }
    }
    // Local fallback - already handled by HTML
}

function getTxIcon(type) {
    const icons = { upload: '🔵', query: '🟢', update: '🟡', breach: '🔴' };
    return icons[type] || '⚪';
}

function getTxTypeName(type) {
    const names = { upload: '资产上链', query: '查询令牌', update: '动态更新', breach: '越权事件' };
    return names[type] || type;
}

function filterTx(flt, btn) {
    document.querySelectorAll('#bcFilter .btn').forEach(b => { b.classList.remove('bp'); b.classList.add('bo'); });
    if (btn) { btn.classList.remove('bo'); btn.classList.add('bp'); }
    buildBcTable(flt);
}

function bars(id, vals, warn) {
    const el = document.getElementById(id);
    if (!el) return;
    el.innerHTML = vals.map(v =>
        `<div class="vbar"><div class="vbar-fill ${warn ? 'vb-warn' : ''}" style="height:${v}%"></div></div>`
    ).join('');
}

function buildHistograms() {
    bars('histBefore', [12, 28, 64, 92, 70, 22, 16, 44, 82, 96, 58, 20], true);
    bars('histAfter', [49, 52, 50, 48, 51, 50, 52, 49, 50, 51, 48, 50], false);
    bars('histResp', [50, 51, 49, 50, 52, 50, 49, 51, 50, 48, 52, 50, 49, 51, 50, 50], false);
}

function buildHeat() {
    const el = document.getElementById('heatGrid');
    if (!el) return;
    let h = '';
    for (let i = 0; i < 100; i++) {
        const v = 0.35 + Math.random() * 0.32;
        let bg;
        if (v < 0.45) bg = 'var(--bg3)';
        else if (v < 0.62) bg = 'rgba(0,212,170,' + (0.18 + v * 0.3).toFixed(2) + ')';
        else bg = 'rgba(255,215,0,' + (0.2 + (v - 0.6) * 0.7).toFixed(2) + ')';
        h += `<div class="heat-cell" style="background:${bg}"></div>`;
    }
    el.innerHTML = h;
}

const SW = { timing: true, cache: true, cluster: true, response: true };
const SWW = { timing: 12, cache: 11, cluster: 13, response: 11 };

function toggleSw(el, key) {
    SW[key] = !SW[key];
    el.classList.toggle('on', SW[key]);
    let mia = 50;
    Object.keys(SW).forEach(k => { if (!SW[k]) mia += SWW[k]; });
    mia = Math.min(mia, 97);
    const d = document.getElementById('swDonut'), v = document.getElementById('swDonutVal'),
        sub2 = document.getElementById('swDonutSub'), warn = document.getElementById('swWarn');
    const col = mia <= 58 ? 'var(--c1)' : mia <= 75 ? 'var(--c3)' : 'var(--c4)';
    d.style.setProperty('--p', mia);
    d.style.setProperty('--col', col);
    v.style.color = col;
    v.innerHTML = mia.toFixed(1) + '<span style="font-size:12px;">%</span>';
    const off = Object.keys(SW).filter(k => !SW[k]).length;
    sub2.textContent = off === 0 ? '全部混淆机制启用 · 攻击者无判别力' : `已关闭 ${off} 项混淆 · MIA 准确率回升`;
    warn.style.display = off ? 'block' : 'none';
    if (off) toast('混淆机制已关闭 · 侧信道隐私风险上升', 'deny');
    else toast('混淆机制全部启用 · MIA 回落至 50%', 'allow');
}

function drawPareto() {
    const cv = document.getElementById('paretoCanvas');
    if (!cv) return;
    const g = cv.getContext('2d');
    const W = cv.width, H = cv.height;
    g.clearRect(0, 0, W, H);
    const m = 46, pw = W - m * 2, ph = H - m * 2;

    // Axes
    g.strokeStyle = 'rgba(255, 255, 255, .18)';
    g.lineWidth = 1.2;
    g.beginPath();
    g.moveTo(m, m);
    g.lineTo(m, H - m);
    g.lineTo(W - m, H - m);
    g.stroke();

    g.fillStyle = 'rgba(180, 205, 220, .7)';
    g.font = '12px "Share Tech Mono"';
    g.save();
    g.translate(14, H / 2);
    g.rotate(-Math.PI / 2);
    g.textAlign = 'center';
    g.fillText('隐私强度（MIA→50% 越高越好）', 0, 0);
    g.restore();
    g.textAlign = 'center';
    g.fillText('实用性（检索时延越低越右越好）', W / 2, H - 12);

    // Grid
    g.strokeStyle = 'rgba(255, 255, 255, .05)';
    for (let i = 1; i < 5; i++) {
        const y = m + ph / 5 * i;
        g.beginPath();
        g.moveTo(m, y);
        g.lineTo(W - m, y);
        g.stroke();
        const x = m + pw / 5 * i;
        g.beginPath();
        g.moveTo(x, m);
        g.lineTo(x, H - m);
        g.stroke();
    }

    const L0 = Math.log(20), L1 = Math.log(3600);
    function X(lat) { return m + (1 - (Math.log(lat) - L0) / (L1 - L0)) * pw; }
    function Y(mia) { const priv = 100 - (mia - 50) * 2; return (H - m) - Math.max(0, Math.min(100, priv)) / 100 * ph; }

    const pts = [
        { n: 'VP-RAG Sentinel', lat: 142, mia: 50, c: '#00d4aa', big: true },
        { n: '纯全同态', lat: 3400, mia: 51, c: '#ffd700' },
        { n: '纯RBAC网关', lat: 38, mia: 88, c: '#0088ff' },
        { n: 'BM25基线', lat: 25, mia: 94, c: '#8b5cf6' },
        { n: '明文RAG', lat: 30, mia: 97, c: '#ff4757' }
    ];

    // Pareto frontier
    g.strokeStyle = 'rgba(0, 212, 170, .4)';
    g.setLineDash([6, 5]);
    g.lineWidth = 1.5;
    g.beginPath();
    g.moveTo(X(3400), Y(51));
    g.lineTo(X(142), Y(50));
    g.lineTo(X(38), Y(88));
    g.lineTo(X(25), Y(94));
    g.stroke();
    g.setLineDash([]);

    g.fillStyle = 'rgba(0, 212, 170, .5)';
    g.font = 'italic 11px "Share Tech Mono"';
    g.textAlign = 'left';
    g.fillText('帕累托最优前沿', X(142) + 12, Y(50) - 18);

    pts.forEach(p => {
        const x = X(p.lat), y = Y(p.mia);
        if (p.big) {
            g.fillStyle = 'rgba(0, 212, 170, .18)';
            g.beginPath();
            g.arc(x, y, 16, 0, 7);
            g.fill();
        }
        g.fillStyle = p.c;
        g.strokeStyle = p.big ? '#fff' : 'rgba(255, 255, 255, .6)';
        g.lineWidth = p.big ? 2.5 : 1.2;
        g.beginPath();
        g.arc(x, y, p.big ? 8 : 6, 0, 7);
        g.fill();
        g.stroke();
        g.fillStyle = p.big ? '#eafff9' : 'rgba(200, 220, 232, .85)';
        g.font = (p.big ? 'bold ' : '') + '12px "Share Tech Mono"';
        g.textAlign = x > W - 130 ? 'right' : 'left';
        g.fillText(p.n, x + (x > W - 130 ? -12 : 12), y + 4);
    });
}

// ============================================================
// Initialization
// ============================================================

window.addEventListener('DOMContentLoaded', () => {
    updateTS();
    setInterval(updateTS, 1000);
    buildTicker();
    buildFlow();
    animateFlow();
    buildBcTable('all');
    buildHistograms();
    buildHeat();
    syncChips();

    // Ensure first bc filter button active
    const f = document.querySelector('#bcFilter .btn');
    if (f) {
        f.classList.remove('bo');
        f.classList.add('bp');
    }
});
