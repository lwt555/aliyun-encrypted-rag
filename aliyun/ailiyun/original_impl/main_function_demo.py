#!/usr/bin/env python3
"""
完整的RAG系统演示脚本
演示从文档索引到查询检索的完整流程
"""

import os
import sys
from typing import List, Dict

# 添加项目路径
sys.path.insert(0, os.path.abspath(r'd:\f_RAG'))

from encrypted_retrieval.two_stage_retriever import two_stage_retriever
from encrypted_retrieval.reranker import Reranker
from encrypted_retrieval.keyword_processor import keyword_processor
from encrypted_retrieval.vector_processor import vector_processor
from encrypted_retrieval.vector_db_milvus_lite import VectorDBManagerLite
from encrypted_retrieval.encryption import encryption_manager


def main():
    """
    完整的RAG系统演示主函数
    演示从文档索引到查询检索的完整流程
    """
    print("=" * 80)
    print("完整的RAG系统演示")
    print("=" * 80)
    
    # 1. 初始化重排服务
    print("\n1. 初始化重排服务...")
    api_key = os.environ.get("DASHSCOPE_API_KEY", "REDACTED_DASHSCOPE_API_KEY")
    reranker = Reranker(api_key=api_key)
    print("[OK] 重排服务初始化完成")
    
    # 2. 准备示例文档
    print("\n2. 准备示例文档...")
    sample_documents = [
        {
            "id": "doc_1",
            "content": "自然语言处理（NLP）是人工智能的一个分支，专注于使计算机能够理解、解释和生成人类语言。它涵盖了多种技术，包括机器翻译、情感分析、命名实体识别等。",
            "metadata": {"source": "nlp_intro.pdf"}
        },
        {
            "id": "doc_2",
            "content": "深度学习是机器学习的一个子集，它使用多层神经网络来模拟人类大脑的工作方式。深度学习在计算机视觉、语音识别和自然语言处理等领域取得了重大突破。",
            "metadata": {"source": "deep_learning_guide.pdf"}
        },
        {
            "id": "doc_3",
            "content": "向量嵌入是将文本、图像或其他数据转换为数值向量的过程。在自然语言处理中，向量嵌入使得计算机能够理解词语之间的语义关系，是许多NLP任务的基础。",
            "metadata": {"source": "vector_embeddings.pdf"}
        }
    ]
    print(f"[OK] 准备了 {len(sample_documents)} 个示例文档")
    
    # 3. 索引文档
    print("\n3. 开始索引文档...")
    try:
        two_stage_retriever.index_documents(sample_documents)
        print("[OK] 文档索引完成")
    except Exception as e:
        print(f"[ERROR] 文档索引失败: {e}")
        return
    
    # 4. 测试查询
    print("\n4. 测试查询功能...")
    test_queries = [
        "自然语言处理的主要技术有哪些？",
        "深度学习在哪些领域取得了突破？",
        "向量嵌入在NLP中的作用是什么？"
    ]
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n   测试查询 {i}: {query}")
        
        try:
            # 执行两阶段检索
            results = two_stage_retriever.retrieve(query)
            
            if results:
                # 使用重排服务对结果进行精排
                print("   执行重排...")
                
                # 解密文档内容（模拟）
                for result in results:
                    # 实际应用中应该使用加密管理器解密
                    result["content"] = result["encrypted_content"]
                
                reranked_results = reranker.rerank_documents(query, results, top_k=3)
                
                # 计算最终分数
                final_results = reranker.calculate_final_score(reranked_results)
                
                print(f"   匹配到 {len(final_results)} 个结果，显示前3个:")
                for j, result in enumerate(final_results[:3], 1):
                    # 解密内容（模拟）
                    content = result.get("content", "")
                    
                    print(f"\n      {j}. 分数: {result.get('final_score', 0.0):.4f}")
                    print(f"         向量分数: {result.get('score_vector', 0.0):.4f}")
                    print(f"         关键词分数: {result.get('score_keyword', 0.0):.4f}")
                    print(f"         重排分数: {result.get('score_rerank', 0.0):.4f}")
                    print(f"         内容: {content[:100]}...")
                    print(f"         来源: {result.get('metadata', {}).get('source', '')}")
            else:
                print("   未匹配到任何结果")
                
        except Exception as e:
            print(f"   [ERROR] 查询失败: {e}")
    
    # 5. 系统统计信息
    print("\n5. 系统统计信息...")
    try:
        # 获取集合统计信息
        collection_stats = two_stage_retriever.vector_db.get_collection_stats()
        print(f"   向量数据库集合大小: {collection_stats}")
        print(f"   聚类中心数量: {len(two_stage_retriever.cluster_manager.cluster_centers) if two_stage_retriever.cluster_manager.cluster_centers is not None else 0}")
    except Exception as e:
        print(f"   [ERROR] 获取统计信息失败: {e}")
    
    print("\n" + "=" * 80)
    print("演示完成")
    print("=" * 80)


if __name__ == "__main__":
    main()