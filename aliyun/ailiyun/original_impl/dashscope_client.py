"""dashscope_client.py

轻量封装：提供 `rerank_documents` 函数，直接返回标准化结果或原始 JSON。

示例：
from dashscope_client import rerank_documents
res = rerank_documents(
    query="什么是文本排序模型",
    documents=["候选A", "候选B"],
    api_key=os.getenv("DASHSCOPE_API_KEY")
)
print(res.get("ranked") or res["raw"]) 

注意：该模块依赖于已存在的 `call_dashscope_rerank.py` 中的 `call_rerank`。
"""
from typing import List, Optional, Dict, Any
import os

try:
    # call_rerank 在仓库根目录的 call_dashscope_rerank.py 中定义
    from encrypted_retrieval.call_dashscope_rerank import call_rerank
except Exception:
    # 兼容直接作为模块导入的情况
    from .call_dashscope_rerank import call_rerank


def rerank_documents(
    query: str,
    documents: List[str],
    api_key: Optional[str] = None,
    endpoint: Optional[str] = None,
    model: str = "gte-rerank-v2",
    top_n: int = 5,
    return_documents: bool = True,
) -> Dict[str, Any]:
    """调用 Dashscope rerank 接口并尽量返回标准化的排序结果。

    返回字典，包含至少 `raw`（原始响应 JSON）。若能识别出排序列表，会同时返回 `ranked`。

    返回示例：
    {
      "raw": {...},
      "ranked": [ {"document": "...", "score": 0.98}, ... ]  # 如果能识别
    }

    注意：`api_key` 与 `endpoint` 可不传，函数会从环境变量 `DASHSCOPE_API_KEY` 和
    `DASHSCOPE_API_ENDPOINT` 读取。
    """
    if api_key is None:
        api_key = os.getenv("DASHSCOPE_API_KEY")

    endpoint_to_use = endpoint or os.getenv(
        "DASHSCOPE_API_ENDPOINT",
        "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank",
    )

    raw = call_rerank(
        query=query,
        documents=documents,
        model=model,
        top_n=top_n,
        return_documents=return_documents,
        endpoint=endpoint_to_use,
        token=api_key,
    )

    # 尝试从常见字段提取排序结果（不同服务返回结构不同，采用启发式识别）
    ranked = None

    if isinstance(raw, dict):
        # 常见可能字段
        for key in ("ranked_documents", "ranked", "results", "data", "items"):
            v = raw.get(key)
            if isinstance(v, list) and v:
                ranked = v
                break

        # 有时返回带 scores 列表
        if not ranked:
            for key in ("scores",):
                v = raw.get(key)
                if isinstance(v, list) and v:
                    # 无法直接映射到文本，返回 scores
                    ranked = [{"score": s} for s in v]
                    break

    out = {"raw": raw}
    if ranked is not None:
        out["ranked"] = ranked

    return out


if __name__ == "__main__":
    # 测试/示例用（从环境变量读取 key）
    import json
    q = "什么是文本排序模型"
    docs = [
        "文本排序模型广泛用于搜索引擎和推荐系统中，它们根据文本相关性对候选文本进行排序",
        "量子计算是计算科学的一个前沿领域",
        "预训练语言模型的发展给文本排序模型带来了新的进展",
    ]
    try:
        res = rerank_documents(q, docs)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    except Exception as e:
        print("请求失败：", e)
