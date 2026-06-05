#!/usr/bin/env python3
"""
OpenAI embedding模型调用实现
使用OpenAI的text-embedding-3-small模型生成1024维向量
"""

from typing import Dict, Any, List
import os

# 尝试导入OpenAI库
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    print("❌ 未安装OpenAI库，请运行: pip install openai")

# OpenAI配置
OPENAI_API_KEY = os.environ.get('OPENAI_API_KEY', '')
OPENAI_EMBEDDING_MODEL = os.environ.get('OPENAI_EMBEDDING_MODEL', 'text-embedding-3-small')
EMBEDDING_DIMENSIONS = 1024


def get_openai_client(api_key: str = None) -> Any:
    """
    初始化并返回OpenAI客户端
    
    Args:
        api_key: OpenAI API密钥
        
    Returns:
        OpenAI客户端实例
    """
    if not OPENAI_AVAILABLE:
        raise RuntimeError("OpenAI库未安装")
    
    final_api_key = api_key if api_key else OPENAI_API_KEY
    if not final_api_key:
        raise RuntimeError("OpenAI API密钥未设置")
    
    return OpenAI(api_key=final_api_key)


def generate_embeddings(texts: List[str], return_dense: bool = True, return_sparse: bool = False, api_key: str = None) -> List[Dict[str, Any]]:
    """
    使用OpenAI的embedding模型生成向量
    
    Args:
        texts: 文本列表
        return_dense: 是否返回稠密向量
        return_sparse: 是否返回稀疏向量
        api_key: OpenAI API密钥
        
    Returns:
        List[Dict]: 每个文本对应的向量列表
    """
    if not texts:
        return []
    
    client = get_openai_client(api_key)
    
    print(f"[DEBUG] 调用OpenAI embedding API，模型: {OPENAI_EMBEDDING_MODEL}")
    print(f"[DEBUG] 输入文本数量: {len(texts)}")
    print(f"[DEBUG] 向量维度: {EMBEDDING_DIMENSIONS}")
    
    # 调用OpenAI API
    response = client.embeddings.create(
        model=OPENAI_EMBEDDING_MODEL,
        input=texts,
        dimensions=EMBEDDING_DIMENSIONS
    )
    
    print(f"[DEBUG] API调用成功，返回embeddings数量: {len(response.data)}")
    
    # 处理响应
    vectors_list = []
    for embedding in response.data:
        vector_data = {}
        
        if return_dense:
            vector_data['dense'] = embedding.embedding
        
        vectors_list.append(vector_data)
    
    print(f"[DEBUG] 所有向量生成完成，总共生成 {len(vectors_list)} 个向量")
    
    return vectors_list


if __name__ == "__main__":
    # 测试模型
    if OPENAI_AVAILABLE:
        test_texts = ["what is non controlling interest on balance sheet", "how many episodes are in chicago fire season 4"]
        try:
            vectors = generate_embeddings(test_texts)
            print(f"\n测试结果:")
            for i, vec in enumerate(vectors):
                print(f"\n文本 {i+1}:")
                print(f"向量维度: {len(vec['dense'])}")
                print(f"向量前5个值: {vec['dense'][:5]}")
                print(f"向量后5个值: {vec['dense'][-5:]}")
        except Exception as e:
            print(f"测试失败: {e}")
    else:
        print("请先安装OpenAI库: pip install openai")
