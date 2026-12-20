#!/usr/bin/env python3
"""
答案来源追溯演示: 答案 → 知识块关联追溯

流程:
  1. 检索 Top-K 知识块 → 构建上下文
  2. 生成带引用标注的答案 (模拟LLM输出)
  3. 分析答案中引用的 [文档N] → 匹配来源
  4. 构建来源追溯表: chunk_id / 来源资产 / 相关度 / 是否被引用
"""
import sys, os, json, re
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ['PYTHONIOENCODING'] = 'utf-8'

RETRIEVAL_RESULTS = [
    {'chunk_id': 'chunk_007', 'source_asset': '财务数据',
     'content': '全年营业收入人民币18.6亿元，同比增长34.7%，净利润人民币3.72亿元。',
     'relevance_score': 0.9512, 'cluster_id': 4},
    {'chunk_id': 'chunk_008', 'source_asset': '财务数据',
     'content': '净利润人民币3.72亿元，净利率20%，研发投入人民币4.65亿元占营收25%。',
     'relevance_score': 0.8934, 'cluster_id': 4},
    {'chunk_id': 'chunk_009', 'source_asset': '财务数据',
     'content': '客户续约率91.3%，经营性现金流2.98亿元，人均产值149万元。',
     'relevance_score': 0.8127, 'cluster_id': 4},
    {'chunk_id': 'chunk_001', 'source_asset': '公司概况',
     'content': '恒远科技集团有限公司成立于2014年，总部位于深圳南山科技园，注册资本8000万元。',
     'relevance_score': 0.7623, 'cluster_id': 6},
    {'chunk_id': 'chunk_002', 'source_asset': '公司概况',
     'content': '主营企业级AI中台研发、金融科技解决方案和智慧城市系统集成三大板块，现有员工1200余人。',
     'relevance_score': 0.7089, 'cluster_id': 6},
]

MOCK_LLM_ANSWERS = {
    '财务审计Agent': (
        '根据检索到的加密知识库内容，恒远科技集团2025年度财务数据如下：\n\n'
        '全年营业收入达人民币18.6亿元，同比增长34.7% [文档1]。'
        '净利润为人民币3.72亿元，对应净利率为20% [文档2]。'
        '公司研发投入人民币4.65亿元，占营收比重达到25% [文档2]。'
        '此外，公司经营性现金流为2.98亿元，人均产值约149万元 [文档3]。\n\n'
        '以上财务数据为L3级机密信息，访问密级不低于L3，仅限董事会成员、'
        'CFO及经授权审计人员查阅。'
    ),
    '研发工程师Agent': (
        '恒远科技集团是一家以技术研发为驱动的企业，核心业务结构如下：\n\n'
        '公司成立于2014年，总部位于深圳南山科技园 [文档4]。'
        '注册资本人民币8000万元 [文档4]。'
        '主营业务涵盖企业级AI中台研发、金融科技解决方案和智慧城市系统集成'
        '三大板块，现有员工超过1200人 [文档5]。\n\n'
        '该公司在AI中台和金融科技领域有显著的技术积累。'
    ),
}

BANNER = '=' * 72


def build_source_trace(chunks: list, answer_text: str) -> list:
    cited_ids = set(int(m) for m in re.findall(r'\[文档(\d+)\]', answer_text))
    trace = []
    for i, c in enumerate(chunks[:5], 1):
        content = c['content']
        trace.append({
            'ref_id': i,
            'chunk_id': c['chunk_id'],
            'source_asset': c['source_asset'],
            'cluster_id': c['cluster_id'],
            'relevance_score': c['relevance_score'],
            'snippet': (content[:100] + '...' if len(content) > 100 else content),
            'cited': i in cited_ids,
            'cited_count': sum(1 for m in re.findall(r'\[文档%d\]' % i, answer_text)) if i in cited_ids else 0,
        })
    return trace


def main():
    print()
    print(BANNER)
    print('  答案 & 知识来源关联追溯演示')
    print('  恒远科技集团 . 加密知识库')
    print(BANNER)

    for agent_name, answer_text in MOCK_LLM_ANSWERS.items():
        print()
        print(BANNER)
        print(f'  Agent: {agent_name}')
        print(BANNER)

        trace = build_source_trace(RETRIEVAL_RESULTS, answer_text)
        cited_count = sum(1 for s in trace if s['cited'])
        total_refs = sum(s['cited_count'] for s in trace)

        # 1. 展示回答 (引用标记高亮)
        print()
        print('  +-- LLM 生成的答案 (带引用标记) ---------------------------+')
        for line in answer_text.strip().split('\n'):
            highlighted = re.sub(r'(\\[文档\d+\\])', r'[\033[1;33m\1\033[0m]', line)
            print(f'  |  {line}')
        print('  +----------------------------------------------------------+')

        # 2. 来源追溯表
        print()
        print(f'  +-- 来源追溯表 (引用{total_refs}次, 引用源{cited_count}/{len(trace)}) ---------------------+')
        print(f'  | {"引用":4s} {"文档":6s} {"知识块ID":14s} {"来源资产":12s} {"相关度":>8s} {"CLUSTER":>7s}')
        print(f'  | {"-"*4} {"-"*6} {"-"*14} {"-"*12} {"-"*8} {"-"*7}')

        for s in trace:
            cite_mark = '  *' if s['cited'] else '   '
            bar = chr(9608) * int(s['relevance_score'] * 15)
            print(f"  | {cite_mark:<4s} [文档{s['ref_id']}]  {s['chunk_id']:<14s} {s['source_asset']:<12s} "
                  f"{s['relevance_score']:>7.4f}  C-{s['cluster_id']:<4d}")

        print(f'  +{"-"*70}+')
        print(f'  |  * = 回答中引用   |   {len(trace)} 检索块 -> {cited_count} 被引用                     |')
        print(f'  +{"-"*70}+')

        # 3. 逐条依据展开
        print()
        print('  +-- 回答依据详情 ------------------------------------------+')
        for s in trace:
            if s['cited']:
                print(f'  +-- [文档{s["ref_id"]}] {s["chunk_id"]:<14s} (引用 {s["cited_count"]} 次) ---------------+')
                print(f'  |  来源资产: {s["source_asset"]}')
                print(f'  |  相关得分: {s["relevance_score"]:.4f}')
                print(f'  |  内容片段: {s["snippet"]}')
            else:
                print(f'  +-- [文档{s["ref_id"]}] {s["chunk_id"]:<14s} (未引用) ----------------+')
        print('  +----------------------------------------------------------+')

        # 4. 结构化 JSON
        print()
        print('  +-- API Response sources 字段 -----------------------------+')
        trace_json = json.dumps(trace, ensure_ascii=False, indent=2)
        for line in trace_json.split('\n'):
            print(f'  |  {line}')
        print('  +----------------------------------------------------------+')

    # 总结
    print()
    print(BANNER)
    print('  来源追溯架构总结')
    print(BANNER)
    print()
    print('  +------------------------------------------------------------+')
    print('  |  答案来源关联追溯 (Answer-to-Source Traceability)          |')
    print('  +------------------------------------------------------------+')
    print('  |                                                            |')
    print('  |  检索 -> Top-K知识块                                       |')
    print('  |    |                                                       |')
    print('  |    +-- 1. 构建结构化来源列表                                |')
    print('  |    |     {ref_id, chunk_id, source_asset,                  |')
    print('  |    |      relevance_score, snippet}                       |')
    print('  |    |                                                       |')
    print('  |    +-- 2. 构建含来源标注的Prompt:                          |')
    print('  |    |     [文档N] 来源: {asset}                              |')
    print('  |    |                                                       |')
    print('  |    +-- 3. LLM生成答案 -> 自动带 [文档N] 引用标记           |')
    print('  |    |                                                       |')
    print('  |    +-- 4. 来源引用分析:                                    |')
    print('  |    |     正则提取 [文档N] -> cited=true/false              |')
    print('  |    |                                                       |')
    print('  |    +-- 5. API返回 source_trace:                            |')
    print('  |         [{ref_id, chunk_id, cited, snippet, ...}]         |')
    print('  |                                                            |')
    print('  |  前端展示:                                                  |')
    print('  |    回答文本 + [查看回答依据] btn -> 展开来源详情           |')
    print('  |    用户点击 [文档1] -> 悬停展示chunk内容 + 来源资产        |')
    print('  |    审计追溯: chunk_id -> 完整审计链路 -> 区块链存证        |')
    print('  +------------------------------------------------------------+')
    print()
    print('  +------------------------------------------------------------+')
    print('  |  API /api/rag/generate 返回新增 sources 字段:              |')
    print('  |                                                            |')
    print('  |  "sources": [                                               |')
    print('  |    {                                                        |')
    print('  |      "ref_id": 1,                                            |')
    print('  |      "chunk_id": "chunk_007",                                |')
    print('  |      "source_asset": "财务数据",                             |')
    print('  |      "cluster_id": 4,                                        |')
    print('  |      "relevance_score": 0.9512,                              |')
    print('  |      "snippet": "...",                                       |')
    print('  |      "cited": true,                                          |')
    print('  |      "cited_count": 1                                        |')
    print('  |    },                                                       |')
    print('  |    ...                                                      |')
    print('  |  ]                                                          |')
    print('  +------------------------------------------------------------+')
    print()
    print(BANNER)


if __name__ == '__main__':
    main()
