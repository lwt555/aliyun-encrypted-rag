#!/usr/bin/env python3
"""
call_dashscope_rerank.py

示例：调用 Aliyun Dashscope rerank 接口

依赖：requests
pip install requests

用法示例（Windows cmd）:
set DASHSCOPE_API_KEY=<your_key>
python call_dashscope_rerank.py --query "什么是文本排序模型" --document "文本排序模型广泛用于搜索引擎和推荐系统中，它们根据文本相关性对候选文本进行排序" --document "量子计算是计算科学的一个前沿领域"

或者使用环境变量覆盖 endpoint：
set DASHSCOPE_API_ENDPOINT=https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank
set DASHSCOPE_API_KEY=<your_key>
python call_dashscope_rerank.py --query "xxx" --document "..."

"""
import os
import sys
import json
import argparse
from typing import List, Optional

import requests

# 默认 endpoint（来自你提供的示例）
DEFAULT_ENDPOINT = os.getenv(
    "sk-2f11c0b075754b67bc93b1055bb0769e",
    "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank",
)


def call_rerank(
    query: str,
    documents: List[str],
    model: str = "gte-rerank-v2",
    top_n: int = 5,
    return_documents: bool = True,
    endpoint: str = DEFAULT_ENDPOINT,
    token: Optional[str] = None,
    timeout: int = 30,
) -> dict:
    if token is None:
        token = os.getenv("DASHSCOPE_API_KEY")
    if not token:
        raise RuntimeError("Missing API token. Set DASHSCOPE_API_KEY environment variable or pass --api-key")

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": model,
        "input": {
            "query": query,
            "documents": documents,
        },
        "parameters": {"return_documents": return_documents, "top_n": top_n},
    }

    resp = requests.post(endpoint, headers=headers, json=payload, timeout=timeout)
    try:
        resp.raise_for_status()
    except requests.HTTPError as e:
        # 尽量输出有用的调试信息
        raise RuntimeError(f"Request failed: {resp.status_code} {resp.text}") from e

    return resp.json()


def load_documents_from_file(path: str) -> List[str]:
    """从文件加载候选文档。支持 JSON 数组或每行一个文档（txt）。"""
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    try:
        data = json.loads(text)
        if isinstance(data, list):
            return [str(x) for x in data]
    except Exception:
        # 不是 JSON 则当作逐行文本
        pass
    # 每行为一个文档，过滤空行
    return [line.strip() for line in text.splitlines() if line.strip()]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Call Dashscope rerank API")
    parser.add_argument("--query", required=True, help="检索查询文本")
    parser.add_argument(
        "--document",
        action="append",
        help="候选文档，可重复指定多次",
    )
    parser.add_argument(
        "--document-file",
        help="从文件读取候选文档；支持 JSON 数组或逐行文本",
    )
    parser.add_argument("--model", default="gte-rerank-v2", help="model 名称")
    parser.add_argument("--top-n", type=int, default=5, help="返回 top n")
    parser.add_argument("--api-key", help="临时覆盖环境变量 DASHSCOPE_API_KEY")
    parser.add_argument("--endpoint", help="临时覆盖 endpoint")
    parser.add_argument("--pretty", action="store_true", help="漂亮打印返回 JSON")

    args = parser.parse_args(argv)

    docs: List[str] = []
    if args.document:
        docs.extend(args.document)
    if args.document_file:
        docs_from_file = load_documents_from_file(args.document_file)
        docs.extend(docs_from_file)

    if not docs:
        print("错误：必须通过 --document 或 --document-file 提供至少一个候选文档", file=sys.stderr)
        parser.print_help()
        sys.exit(2)

    endpoint = args.endpoint or DEFAULT_ENDPOINT

    result = call_rerank(
        query=args.query,
        documents=docs,
        model=args.model,
        top_n=args.top_n,
        return_documents=True,
        endpoint=endpoint,
        token=args.api_key,
    )

    if args.pretty:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
