#!/usr/bin/env python3
"""
阿里云百炼text-embedding-v4模型调用实现
参考BGE-M3的调用方式，实现文本向量化功能
使用OpenAI兼容API调用阿里云百炼text-embedding-v4模型
"""

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
import uvicorn
import os
from typing import Dict, Any, List

# 尝试导入OpenAI库
# 如果未安装，会在运行时提示
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

# 初始化FastAPI应用
app = FastAPI(title="阿里云百炼text-embedding-v4向量生成服务")

# 阿里云百炼API配置
# 支持两种环境变量名称，以兼容现有代码和OpenAI SDK
ALIYUN_BAILIAN_API_KEY = os.environ.get('ALIYUN_BAILIAN_API_KEY', '')
DASHSCOPE_API_KEY = os.environ.get('DASHSCOPE_API_KEY', ALIYUN_BAILIAN_API_KEY)  # 优先使用DASHSCOPE_API_KEY
# 北京地域base-url
DASHSCOPE_BASE_URL = os.environ.get('DASHSCOPE_BASE_URL', 'https://dashscope.aliyuncs.com/compatible-mode/v1')
ALIYUN_BAILIAN_MODEL = os.environ.get('ALIYUN_BAILIAN_MODEL', 'text-embedding-v4')

# 初始化OpenAI客户端
def get_openai_client(api_key: str = None):
    """
    初始化并返回OpenAI客户端
    
    Args:
        api_key: API密钥，如果提供则优先使用，否则尝试从环境变量获取
    
    Returns:
        OpenAI客户端实例，如果无法初始化则返回None
    """
    print(f"[DEBUG] get_openai_client调用，传入api_key: {api_key is not None}")
    print(f"[DEBUG] OPENAI_AVAILABLE: {OPENAI_AVAILABLE}")
    
    if not OPENAI_AVAILABLE:
        print("警告：OpenAI库未安装，请运行: pip install openai")
        return None
    
    # 获取API密钥，优先使用传入的参数，否则尝试从环境变量获取
    final_api_key = api_key if api_key else DASHSCOPE_API_KEY
    print(f"[DEBUG] 最终使用的api_key: {final_api_key is not None}")
    
    if not final_api_key:
        print("警告：API密钥未设置，请设置环境变量DASHSCOPE_API_KEY或ALIYUN_BAILIAN_API_KEY，或直接传入API密钥")
        return None
    
    # 初始化OpenAI客户端
    try:
        print(f"[DEBUG] 正在初始化OpenAI客户端，base_url: {DASHSCOPE_BASE_URL}")
        client = OpenAI(
            api_key=final_api_key,
            base_url=DASHSCOPE_BASE_URL
        )
        print("[DEBUG] OpenAI客户端初始化成功")
        return client
    except Exception as e:
        print(f"警告：OpenAI客户端初始化失败: {str(e)}")
        return None

# 请求模型
class VectorGenerationRequest(BaseModel):
    texts: List[str]
    return_dense: bool = True
    return_sparse: bool = False  # 阿里云text-embedding-v4主要返回稠密向量

# 响应模型
class VectorGenerationResponse(BaseModel):
    vectors_list: List[dict]

# 健康检查接口
@app.get("/health")
async def health_check():
    return {"status": "ok", "message": "阿里云百炼text-embedding-v4向量生成服务运行正常"}

# 向量生成接口
@app.post("/generate-vectors", response_model=VectorGenerationResponse)
async def generate_vectors(request: VectorGenerationRequest):
    """生成文本的向量表示
    
    Args:
        request: 包含文本列表和向量类型的请求
        
    Returns:
        每个文本对应的向量列表
    """
    try:
        vectors_list = []
        
        # 检查请求参数
        if not request.texts:
            return VectorGenerationResponse(vectors_list=vectors_list)
        
        # 初始化OpenAI客户端
        client = get_openai_client()
        
        # 调用OpenAI兼容的embeddings API
        print(f"[DEBUG] 调用embeddings API，模型: {ALIYUN_BAILIAN_MODEL}")
        print(f"[DEBUG] 输入文本数量: {len(request.texts)}")
        
        completion = client.embeddings.create(
            model=ALIYUN_BAILIAN_MODEL,
            input=request.texts  # 支持批量输入
        )
        
        print(f"[DEBUG] API调用成功，返回embeddings数量: {len(completion.data)}")
        
        # 处理API响应
        for i, embedding in enumerate(completion.data):
            vector_data = {}
            
            # 处理稠密向量
            if request.return_dense:
                vector_data['dense'] = embedding.embedding
            
            vectors_list.append(vector_data)
        
        return VectorGenerationResponse(vectors_list=vectors_list)
    except Exception as e:
        print(f"向量生成失败详细信息: {str(e)}")
        raise HTTPException(status_code=500, detail=f"向量生成失败: {str(e)}")

# 向量生成函数（供其他模块直接调用）
def generate_embeddings(texts: List[str], return_dense: bool = True, return_sparse: bool = False, api_key: str = None, batch_size: int = 10) -> List[dict]:
    """
    生成文本的向量表示（直接调用函数版本）
    
    Args:
        texts: 文本列表
        return_dense: 是否返回稠密向量
        return_sparse: 是否返回稀疏向量
        api_key: API密钥，如果提供则优先使用，否则尝试从环境变量获取
        batch_size: 每批处理的文本数量，默认为10（阿里云API限制）
        
    Returns:
        每个文本对应的向量列表
    """
    try:
        vectors_list = []
        
        if not texts:
            return vectors_list
        
        # 初始化OpenAI客户端，传入API密钥
        client = get_openai_client(api_key=api_key)
        
        if not client:
            raise ValueError("OpenAI客户端初始化失败，无法生成向量")
        
        print(f"[DEBUG] 调用embeddings API，模型: {ALIYUN_BAILIAN_MODEL}")
        print(f"[DEBUG] 输入文本数量: {len(texts)}")
        print(f"[DEBUG] 批次大小: {batch_size}")
        
        # 将大批量请求拆分成小批次
        total_batches = (len(texts) + batch_size - 1) // batch_size
        print(f"[DEBUG] 总批次数: {total_batches}")
        
        for batch_idx in range(total_batches):
            start_idx = batch_idx * batch_size
            end_idx = min((batch_idx + 1) * batch_size, len(texts))
            batch_texts = texts[start_idx:end_idx]
            
            print(f"[DEBUG] 处理批次 {batch_idx + 1}/{total_batches}，文本索引: {start_idx}-{end_idx}")
            
            # 调用OpenAI兼容的embeddings API
            completion = client.embeddings.create(
                model=ALIYUN_BAILIAN_MODEL,
                input=batch_texts
            )
            
            print(f"[DEBUG] 批次 {batch_idx + 1} API调用成功，返回embeddings数量: {len(completion.data)}")
            
            # 处理API响应
            for embedding in completion.data:
                vector_data = {}
                
                if return_dense:
                    vector_data['dense'] = embedding.embedding
                
                vectors_list.append(vector_data)
        
        print(f"[DEBUG] 所有批次处理完成，总共生成 {len(vectors_list)} 个向量")
        
        return vectors_list
    except Exception as e:
        print(f"向量生成失败: {str(e)}")
        raise

# 示例调用代码
if __name__ == "__main__":
    # 检查OpenAI库是否安装
    if not OPENAI_AVAILABLE:
        print("提示：OpenAI库未安装，请先安装OpenAI SDK：")
        print("pip install openai")
        print("\n安装完成后重新运行此脚本")
        exit(1)
    
    # 示例1：直接调用函数
    print("示例1：直接调用函数")
    sample_texts = ["这是一个测试文本", "阿里云百炼text-embedding-v4模型"]
    try:
        vectors = generate_embeddings(sample_texts)
        for i, vec in enumerate(vectors):
            print(f"文本 {i+1} 向量维度: {len(vec['dense'])}")
            print(f"向量前5个值: {vec['dense'][:5]}")
            print(f"向量后5个值: {vec['dense'][-5:]}")
    except Exception as e:
        print(f"调用失败: {e}")
    
    # 示例2：使用OpenAI SDK直接调用（参考用户提供的示例）
    print("\n示例2：使用OpenAI SDK直接调用")
    try:
        from openai import OpenAI
        
        # 初始化客户端
        client = OpenAI(
            api_key=DASHSCOPE_API_KEY,
            base_url=DASHSCOPE_BASE_URL
        )
        
        # 调用embeddings API
        input_text = "衣服的质量杠杠的"
        completion = client.embeddings.create(
            model="text-embedding-v4",
            input=input_text
        )
        
        print(f"API调用成功，模型: {completion.model}")
        print(f"向量维度: {len(completion.data[0].embedding)}")
        print(f"向量前5个值: {completion.data[0].embedding[:5]}")
    except Exception as e:
        print(f"OpenAI SDK直接调用失败: {e}")
    
    # 示例3：启动FastAPI服务
    print("\n示例3：启动FastAPI服务")
    print("使用以下命令运行服务：")
    print("uvicorn aliyun_text_embedding_v4:app --host 0.0.0.0 --port 8000")
    
    # 示例4：curl调用示例
    print("\n示例4：curl调用示例")
    print("curl -X POST http://localhost:8000/generate-vectors \\")
    print("  -H 'Content-Type: application/json' \\")
    print("  -d '{\"texts\": [\"测试文本1\", \"测试文本2\"], \"return_dense\": true}'")
    
    # 示例5：环境变量设置示例
    print("\n示例5：环境变量设置示例")
    print("# 设置API密钥（北京地域）")
    print("export DASHSCOPE_API_KEY='your_actual_api_key'")
    print("# 或使用新加坡地域")
    print("export DASHSCOPE_API_KEY='your_actual_api_key'")
    print("export DASHSCOPE_BASE_URL='https://dashscope-intl.aliyuncs.com/compatible-mode/v1'")
