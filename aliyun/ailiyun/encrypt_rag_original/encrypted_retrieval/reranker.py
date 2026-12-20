#!/usr/bin/env python3
"""
重排服务模块
集成qwen3-rerank模型，对检索结果进行精排
"""

from typing import List, Dict, Any
from http import HTTPStatus
try:
    import dashscope
    DASHSCOPE_AVAILABLE = True
except ImportError:
    DASHSCOPE_AVAILABLE = False
    print("警告: dashscope未安装，重排功能将不可用")
import traceback


class Reranker:
    """
    重排服务
    集成qwen3-rerank模型，对检索结果进行精排
    """
    
    def __init__(self, api_key: str, model_name: str = "qwen3-rerank"):
        """
        初始化重排服务
        
        Args:
            api_key: 调用API的密钥
            model_name: 重排模型名称
        """
        self.api_key = api_key
        self.model_name = model_name
        # 设置dashscope API密钥
        dashscope.api_key = api_key
    
    def rerank_documents(self, query: str, documents: List[Dict], top_k: int = 20) -> List[Dict]:
        """
        使用qwen3-rerank模型对文档进行重排
        
        Args:
            query: 查询文本
            documents: 待重排的文档列表，每个文档包含content字段
            top_k: 返回结果数量
            
        Returns:
            List[Dict]: 重排后的文档列表，包含重排分数
        """
        if not documents:
            return []
        
        # 准备文档列表
        doc_contents = [doc["content"] for doc in documents]

        # dashscope 的批量限制：每次批处理不应超过500条文档
        MAX_BATCH = 500
        all_reranked = []

        try:
            if len(doc_contents) <= MAX_BATCH:
                try:
                    resp = dashscope.TextReRank.call(
                        model=self.model_name,
                        query=query,
                        documents=doc_contents,
                        top_n=min(top_k, len(doc_contents)),
                        return_documents=True,
                        instruct="Given a web search query, retrieve relevant passages that answer the query."
                    )
                except Exception as e:
                    print(f"❌ 重排API调用抛出异常: {type(e).__name__}: {e}")
                    traceback.print_exc()
                    for doc in documents:
                        doc["score_rerank"] = 0.0
                    return documents

                if resp.status_code == HTTPStatus.OK:
                    try:
                        return self._process_rerank_result(resp, documents)
                    except Exception as e:
                        print(f"❌ 处理重排结果时抛出异常: {type(e).__name__}: {e}")
                        traceback.print_exc()
                        for doc in documents:
                            doc["score_rerank"] = 0.0
                        return documents
                else:
                    print(f"❌ 调用重排API失败: {resp.status_code} - {resp}")
                    # 打印响应体供诊断
                    try:
                        print("响应输出:", getattr(resp, 'output', None))
                    except Exception:
                        pass
                    for doc in documents:
                        doc["score_rerank"] = 0.0
                    return documents

            # 分批调用 API 并合并结果（保留原始索引映射）
            for start in range(0, len(doc_contents), MAX_BATCH):
                batch_docs = doc_contents[start:start + MAX_BATCH]
                batch_original = documents[start:start + MAX_BATCH]
                try:
                    resp = dashscope.TextReRank.call(
                        model=self.model_name,
                        query=query,
                        documents=batch_docs,
                        top_n=min(top_k, len(batch_docs)),
                        return_documents=True,
                        instruct="Given a web search query, retrieve relevant passages that answer the query."
                    )
                except Exception as e:
                    print(f"❌ 批量重排API调用抛出异常: start={start} {type(e).__name__}: {e}")
                    traceback.print_exc()
                    for doc in batch_original:
                        dcopy = doc.copy()
                        dcopy["score_rerank"] = 0.0
                        all_reranked.append(dcopy)
                    continue

                if resp.status_code != HTTPStatus.OK:
                    print(f"❌ 批量重排API调用失败: start={start} status={resp.status_code}")
                    try:
                        print("响应输出:", getattr(resp, 'output', None))
                    except Exception:
                        pass
                    # 对该批次使用默认分数并继续
                    for doc in batch_original:
                        dcopy = doc.copy()
                        dcopy["score_rerank"] = 0.0
                        all_reranked.append(dcopy)
                    continue

                # 解析并映射回原始索引
                batch_result = resp.output.get("results", [])
                for item in batch_result:
                    idx = item.get("index", 0)
                    orig_idx = start + idx
                    if orig_idx < len(documents):
                        new_doc = documents[orig_idx].copy()
                        new_doc["score_rerank"] = item.get("relevance_score", 0.0)
                        all_reranked.append(new_doc)

            # 如果没有任何重排结果，回退为原始文档且给出默认分数
            if not all_reranked and documents:
                for doc in documents:
                    doc_copy = doc.copy()
                    doc_copy["score_rerank"] = 0.0
                    all_reranked.append(doc_copy)

            # 按重排分数降序排序并返回
            all_reranked.sort(key=lambda x: x.get("score_rerank", 0.0), reverse=True)
            return all_reranked

        except Exception as e:
            print(f"❌ 调用重排API失败: {type(e).__name__} - {e}")
            for doc in documents:
                doc["score_rerank"] = 0.0  # 添加默认重排分数
            return documents
    
    def _process_rerank_result(self, resp, original_documents: List[Dict]) -> List[Dict]:
        """
        处理重排结果

        Args:
            resp: API返回的重排结果
            original_documents: 原始文档列表

        Returns:
            List[Dict]: 处理后的重排结果
        """
        # 解析API响应
        result = resp.output
        # API返回的格式是 {"results": [...]}
        reranked_docs = result.get("results", [])
        
        # 构建重排后的文档列表
        reranked_documents = []
        
        # 创建一个内容到文档的映射，处理可能的重复内容
        content_to_docs = {}
        for doc in original_documents:
            content = doc["content"]
            if content not in content_to_docs:
                content_to_docs[content] = doc.copy()
        
        # 遍历重排结果
        for i, doc_info in enumerate(reranked_docs):
            # API返回格式：{"index": 0, "relevance_score": 0.881, "document": {"text": "..."}}
            doc_text = doc_info["document"]["text"]
            relevance_score = doc_info["relevance_score"]
            original_index = doc_info["index"]

            # 根据原始索引获取对应的文档
            if original_index < len(original_documents):
                new_doc = original_documents[original_index].copy()
                # 添加重排分数
                new_doc["score_rerank"] = relevance_score
                reranked_documents.append(new_doc)
            
        # 如果没有匹配到任何文档，返回原始文档列表
        if not reranked_documents and original_documents:
            # 为原始文档添加默认的重排分数
            for doc in original_documents:
                doc_copy = doc.copy()
                doc_copy["score_rerank"] = 0.5  # 默认分数
                reranked_documents.append(doc_copy)
        
        return reranked_documents
    
    def calculate_final_score(self, documents: List[Dict], rerank_weight: float = 0.6) -> List[Dict]:
        """
        计算最终分数，结合综合分数（或向量分数）和重排分数
        
        Args:
            documents: 文档列表，包含score_combined/score_vector和score_rerank字段
            rerank_weight: 重排分数权重
            
        Returns:
            List[Dict]: 包含最终分数的文档列表
        """
        final_results = []
        
        for doc in documents:
            # 获取综合分数或向量分数，score_combined优先，否则使用score_vector
            combined_score = doc.get("score_combined", doc.get("score_vector", 0.0))
            rerank_score = doc.get("score_rerank", 0.0)
            
            # 计算最终分数
            final_score = (1 - rerank_weight) * combined_score + rerank_weight * rerank_score
            
            # 添加最终分数
            doc["final_score"] = final_score
            final_results.append(doc)
        
        # 按最终分数排序
        final_results.sort(key=lambda x: x["final_score"], reverse=True)
        
        return final_results
