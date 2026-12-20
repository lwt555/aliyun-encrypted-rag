#!/usr/bin/env python3
"""
英文重排序器
使用sentence-transformers的cross-encoder模型进行英文文本重排序
"""

from typing import List, Dict, Any
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import numpy as np
import os
import logging

# 导入设备管理工具
from device_utils import get_device, to_device, to_numpy
from config import USE_GPU, MIXED_PRECISION

logger = logging.getLogger(__name__)

# 模型路径
MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'english_rerank_model')

# 初始化tokenizer和model
tokenizer = None
model = None
device = None

try:
    # 获取设备
    device = get_device()
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    
    # 将模型移动到GPU
    model = model.to(device)
    model.eval()  # 设置为评估模式
    
    logger.info(f"✅ 英文重排序模型加载成功: {model.config.name_or_path}")
    logger.info(f"   设备: {device}")
    logger.info(f"   混合精度: {MIXED_PRECISION}")
except Exception as e:
    logger.error(f"❌ 英文重排序模型加载失败: {e}")
    tokenizer = None
    model = None
    device = None


class EnglishReranker:
    """
    英文重排序器
    使用cross-encoder模型对英文文本进行重排序
    """
    
    def __init__(self, api_key: str = None, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        """
        初始化英文重排序器
        
        Args:
            api_key: 未使用，保持接口兼容性
            model_name: 重排序模型名称或路径
        """
        global tokenizer, model, device
        
        if tokenizer is None or model is None:
            # 如果模型未加载成功，尝试从HF下载
            logger.info(f"📥 正在下载英文重排序模型: {model_name}")
            
            # 获取设备
            if device is None:
                device = get_device()
            
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForSequenceClassification.from_pretrained(model_name)
            
            # 将模型移动到GPU
            model = model.to(device)
            model.eval()
            
            # 保存模型到本地
            model.save_pretrained(MODEL_PATH)
            tokenizer.save_pretrained(MODEL_PATH)
            
            logger.info(f"✅ 英文重排序模型下载并保存成功到: {MODEL_PATH}")
            logger.info(f"   设备: {device}")
        
        self.model = model
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.device = device
        
    def rerank_documents(self, query: str, documents: List[Dict], top_k: int = 20, batch_size: int = 32) -> List[Dict]:
        """
        使用cross-encoder模型对文档进行重排序
        
        Args:
            query: 查询文本
            documents: 待重排的文档列表，每个文档包含content字段
            top_k: 返回结果数量
            batch_size: 批次大小，控制GPU内存使用，默认32
            
        Returns:
            List[Dict]: 重排后的文档列表，包含重排分数
        """
        if not documents:
            return []
        
        # 确保模型在正确的设备上
        # 处理cuda和cuda:0的差异
        if str(self.model.device) != str(self.device):
            self.model = self.model.to(self.device)
        
        # 准备输入对
        input_pairs = [[query, doc["content"]] for doc in documents]
        
        # 批次处理，避免GPU内存不足
        all_scores = []
        with torch.no_grad():
            # 遍历所有批次
            for i in range(0, len(input_pairs), batch_size):
                # 处理当前批次
                batch_pairs = input_pairs[i:i+batch_size]
                
                # 直接在tokenizer中指定device
                inputs = self.tokenizer(
                    batch_pairs,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                    max_length=512
                )
                
                # 确保所有输入张量都在同一设备上
                for key, value in inputs.items():
                    if isinstance(value, torch.Tensor):
                        inputs[key] = value.to(self.device)
                
                # 混合精度推理(如果启用)
                if MIXED_PRECISION and self.device.type == "cuda":
                    with torch.cuda.amp.autocast():
                        outputs = self.model(**inputs)
                else:
                    outputs = self.model(**inputs)
                
                # 转换为numpy数组
                batch_scores = outputs.logits.squeeze().cpu().detach().numpy()
                
                # 处理单文档情况和0维数组
                if np.isscalar(batch_scores):
                    # 如果是标量，转换为列表
                    batch_scores = [batch_scores]
                elif hasattr(batch_scores, 'ndim') and batch_scores.ndim == 0:
                    # 如果是0维数组，转换为列表
                    batch_scores = [float(batch_scores)]
                elif isinstance(batch_scores, torch.Tensor):
                    # 如果仍然是张量，转换为numpy数组
                    batch_scores = batch_scores.cpu().detach().numpy()
                
                # 将批次分数添加到总分数列表
                all_scores.extend(batch_scores)
        
        # 将分数添加到文档中
        for i, doc in enumerate(documents):
            doc["score_rerank"] = float(all_scores[i])
        
        # 按分数降序排序
        reranked_docs = sorted(documents, key=lambda x: x["score_rerank"], reverse=True)
        
        # 返回前top_k个结果
        return reranked_docs[:min(top_k, len(reranked_docs))]
    
    def calculate_final_score(self, reranked_docs: List[Dict], rerank_weight: float = 0.6) -> List[Dict]:
        """
        计算最终分数，兼容原有代码
        
        Args:
            reranked_docs: 重排后的文档列表
            rerank_weight: 重排分数权重
            
        Returns:
            List[Dict]: 包含最终分数的文档列表
        """
        final_results = []
        for doc in reranked_docs:
            doc_copy = doc.copy()
            # 使用重排分数作为最终分数
            doc_copy["final_score"] = doc_copy.get("score_rerank", 0.0)
            doc_copy["relevance_score"] = doc_copy["final_score"]
            final_results.append(doc_copy)
        return final_results


if __name__ == "__main__":
    # 测试模型
    test_query = "what is non controlling interest on balance sheet"
    test_docs = [
        {"content": "Non-controlling interest (NCI) is the portion of equity ownership in a subsidiary not attributable to the parent company."},
        {"content": "On the balance sheet, non-controlling interest is shown as a separate line item in the equity section."},
        {"content": "Non-controlling interest represents the minority shareholders' ownership in a subsidiary."},
        {"content": "The balance sheet provides a snapshot of a company's financial position at a specific point in time."},
        {"content": "Equity section of the balance sheet includes common stock, retained earnings, and non-controlling interest."}
    ]
    
    try:
        reranker = EnglishReranker()
        results = reranker.rerank_documents(test_query, test_docs, top_k=3)
        print(f"\n测试结果:")
        for i, result in enumerate(results, 1):
            print(f"\n{i}. 分数: {result['score_rerank']:.4f}")
            print(f"   内容: {result['content']}")
    except Exception as e:
        print(f"测试失败: {e}")
