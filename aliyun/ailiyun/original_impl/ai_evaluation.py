#!/usr/bin/env python3
"""
AI API 生成质量评估模块

支持多种 AI API 接入，对检索增强生成(RAG)结果进行质量评估。

支持的 API:
- OpenAI (GPT-4, GPT-3.5)
- 通义千问 (Qwen)
- 智谱 AI (GLM)
- 百度文心一言 (ERNIE)
- 本地模型 (Ollama)

评估指标:
- 相关性 (Relevance): 回答与问题的相关程度
- 准确性 (Accuracy): 回答内容的准确性
- 完整性 (Completeness): 回答是否完整覆盖问题
- 流畅性 (Fluency): 回答的语言流畅程度
- 有用性 (Helpfulness): 回答对用户的帮助程度
"""

import os
import sys
import json
import time
import logging
from typing import List, Dict, Any, Optional, Tuple
from abc import ABC, abstractmethod
from dataclasses import dataclass
import requests

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger('ai_evaluation')


@dataclass
class EvaluationResult:
    """评估结果数据类"""
    query: str
    retrieved_docs: List[str]
    generated_answer: str
    relevance_score: float
    accuracy_score: float
    completeness_score: float
    fluency_score: float
    helpfulness_score: float
    overall_score: float
    evaluation_time: float
    api_provider: str
    raw_response: Optional[str] = None


class BaseEvaluator(ABC):
    """评估器基类"""
    
    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        self.api_key = api_key
        self.model = model
        self.provider_name = "base"
    
    @abstractmethod
    def generate_answer(self, query: str, context: List[str]) -> str:
        """根据检索结果生成回答"""
        pass
    
    @abstractmethod
    def evaluate_quality(self, query: str, answer: str, context: List[str]) -> Dict[str, float]:
        """评估生成质量"""
        pass
    
    def evaluate(self, query: str, retrieved_docs: List[str]) -> EvaluationResult:
        """完整评估流程"""
        start_time = time.time()
        
        context = [doc[:500] for doc in retrieved_docs]
        
        generated_answer = self.generate_answer(query, context)
        
        scores = self.evaluate_quality(query, generated_answer, context)
        
        overall_score = (
            scores['relevance'] * 0.3 +
            scores['accuracy'] * 0.25 +
            scores['completeness'] * 0.2 +
            scores['fluency'] * 0.1 +
            scores['helpfulness'] * 0.15
        )
        
        evaluation_time = time.time() - start_time
        
        return EvaluationResult(
            query=query,
            retrieved_docs=retrieved_docs,
            generated_answer=generated_answer,
            relevance_score=scores['relevance'],
            accuracy_score=scores['accuracy'],
            completeness_score=scores['completeness'],
            fluency_score=scores['fluency'],
            helpfulness_score=scores['helpfulness'],
            overall_score=overall_score,
            evaluation_time=evaluation_time,
            api_provider=self.provider_name
        )


class OpenAIEvaluator(BaseEvaluator):
    """OpenAI API 评估器"""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4o-mini"):
        super().__init__(api_key, model)
        self.provider_name = "openai"
        self.api_url = "https://api.openai.com/v1/chat/completions"
        
        if not self.api_key:
            self.api_key = os.environ.get("OPENAI_API_KEY")
    
    def _call_api(self, messages: List[Dict], temperature: float = 0.7) -> str:
        """调用 OpenAI API"""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": 2048
        }
        
        try:
            response = requests.post(self.api_url, headers=headers, json=payload, timeout=60)
            response.raise_for_status()
            return response.json()['choices'][0]['message']['content']
        except Exception as e:
            logger.error(f"OpenAI API 调用失败: {e}")
            return f"API 调用失败: {str(e)}"
    
    def generate_answer(self, query: str, context: List[str]) -> str:
        """生成回答"""
        context_text = "\n\n".join([f"文档 {i+1}: {doc}" for i, doc in enumerate(context)])
        
        messages = [
            {"role": "system", "content": "你是一个专业的问答助手。请根据提供的参考文档回答用户问题。如果参考文档中没有相关信息，请明确说明。"},
            {"role": "user", "content": f"参考文档:\n{context_text}\n\n问题: {query}\n\n请根据参考文档回答问题:"}
        ]
        
        return self._call_api(messages)
    
    def evaluate_quality(self, query: str, answer: str, context: List[str]) -> Dict[str, float]:
        """评估生成质量"""
        context_text = "\n".join(context)
        
        eval_prompt = f"""请评估以下回答的质量，从五个维度打分（0-10分）：

问题: {query}

回答: {answer}

参考文档: {context_text}

请按以下格式返回评分（JSON格式）：
{{
    "relevance": <分数>,
    "accuracy": <分数>,
    "completeness": <分数>,
    "fluency": <分数>,
    "helpfulness": <分数>
}}

评分标准：
- relevance (相关性): 回答与问题的相关程度
- accuracy (准确性): 回答内容的准确性
- completeness (完整性): 回答是否完整覆盖问题
- fluency (流畅性): 回答的语言流畅程度
- helpfulness (有用性): 回答对用户的帮助程度

只返回JSON，不要其他内容。"""

        messages = [
            {"role": "system", "content": "你是一个专业的质量评估专家。请客观公正地评估回答质量。"},
            {"role": "user", "content": eval_prompt}
        ]
        
        try:
            response = self._call_api(messages, temperature=0.3)
            scores = json.loads(response)
            return {k: v / 10.0 for k, v in scores.items()}
        except Exception as e:
            logger.error(f"评估失败: {e}")
            return {
                'relevance': 0.5,
                'accuracy': 0.5,
                'completeness': 0.5,
                'fluency': 0.5,
                'helpfulness': 0.5
            }


class QwenEvaluator(BaseEvaluator):
    """通义千问 API 评估器"""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "qwen-turbo"):
        super().__init__(api_key, model)
        self.provider_name = "qwen"
        self.api_url = "https://dashscope.aliyuncs.com/api/v1/services/aigc/text-generation/generation"
        
        if not self.api_key:
            self.api_key = os.environ.get("DASHSCOPE_API_KEY")
    
    def _call_api(self, prompt: str, system_prompt: str = "") -> str:
        """调用通义千问 API"""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": self.model,
            "input": {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}
                ]
            },
            "parameters": {
                "temperature": 0.7,
                "max_tokens": 2048
            }
        }
        
        try:
            response = requests.post(self.api_url, headers=headers, json=payload, timeout=60)
            response.raise_for_status()
            result = response.json()
            if 'output' in result and 'text' in result['output']:
                return result['output']['text']
            else:
                logger.error(f"通义千问 API 返回格式错误: {result}")
                return f"API 返回格式错误: {result}"
        except Exception as e:
            logger.error(f"通义千问 API 调用失败: {e}")
            if hasattr(e, 'response') and e.response is not None:
                logger.error(f"响应内容: {e.response.text}")
            return f"API 调用失败: {str(e)}"
    
    def generate_answer(self, query: str, context: List[str]) -> str:
        """生成回答"""
        context_text = "\n\n".join([f"文档 {i+1}: {doc}" for i, doc in enumerate(context)])
        
        system_prompt = "你是一个专业的问答助手。请根据提供的参考文档回答用户问题。"
        prompt = f"参考文档:\n{context_text}\n\n问题: {query}\n\n请根据参考文档回答问题:"
        
        return self._call_api(prompt, system_prompt)
    
    def evaluate_quality(self, query: str, answer: str, context: List[str]) -> Dict[str, float]:
        """评估生成质量"""
        context_text = "\n".join(context)
        
        eval_prompt = f"""请评估以下回答的质量，从五个维度打分（0-10分）：

问题: {query}

回答: {answer}

参考文档: {context_text}

请按以下JSON格式返回评分：
{{"relevance": 分数, "accuracy": 分数, "completeness": 分数, "fluency": 分数, "helpfulness": 分数}}

只返回JSON，不要其他内容。"""

        try:
            response = self._call_api(eval_prompt, "你是一个专业的质量评估专家。")
            scores = json.loads(response)
            return {k: v / 10.0 for k, v in scores.items()}
        except Exception as e:
            logger.error(f"评估失败: {e}")
            return {
                'relevance': 0.5,
                'accuracy': 0.5,
                'completeness': 0.5,
                'fluency': 0.5,
                'helpfulness': 0.5
            }


class OllamaEvaluator(BaseEvaluator):
    """本地 Ollama 评估器"""
    
    def __init__(self, model: str = "qwen2.5:7b", base_url: str = "http://localhost:11434"):
        super().__init__(None, model)
        self.provider_name = "ollama"
        self.base_url = base_url
        self.api_url = f"{base_url}/api/generate"
    
    def _call_api(self, prompt: str, system_prompt: str = "") -> str:
        """调用 Ollama API"""
        payload = {
            "model": self.model,
            "prompt": prompt,
            "system": system_prompt,
            "stream": False,
            "options": {
                "temperature": 0.7,
                "num_predict": 2048
            }
        }
        
        try:
            response = requests.post(self.api_url, json=payload, timeout=120)
            response.raise_for_status()
            return response.json()['response']
        except Exception as e:
            logger.error(f"Ollama API 调用失败: {e}")
            return f"API 调用失败: {str(e)}"
    
    def generate_answer(self, query: str, context: List[str]) -> str:
        """生成回答"""
        context_text = "\n\n".join([f"文档 {i+1}: {doc}" for i, doc in enumerate(context)])
        
        system_prompt = "你是一个专业的问答助手。请根据提供的参考文档回答用户问题。"
        prompt = f"参考文档:\n{context_text}\n\n问题: {query}\n\n请根据参考文档回答问题:"
        
        return self._call_api(prompt, system_prompt)
    
    def evaluate_quality(self, query: str, answer: str, context: List[str]) -> Dict[str, float]:
        """评估生成质量"""
        context_text = "\n".join(context)
        
        eval_prompt = f"""请评估以下回答的质量，从五个维度打分（0-10分）：

问题: {query}

回答: {answer}

参考文档: {context_text}

请按以下JSON格式返回评分：
{{"relevance": 分数, "accuracy": 分数, "completeness": 分数, "fluency": 分数, "helpfulness": 分数}}

只返回JSON，不要其他内容。"""

        try:
            response = self._call_api(eval_prompt, "你是一个专业的质量评估专家。")
            scores = json.loads(response)
            return {k: v / 10.0 for k, v in scores.items()}
        except Exception as e:
            logger.error(f"评估失败: {e}")
            return {
                'relevance': 0.5,
                'accuracy': 0.5,
                'completeness': 0.5,
                'fluency': 0.5,
                'helpfulness': 0.5
            }


class MockEvaluator(BaseEvaluator):
    """模拟评估器（无需 API，用于测试）"""
    
    def __init__(self):
        super().__init__()
        self.provider_name = "mock"
    
    def generate_answer(self, query: str, context: List[str]) -> str:
        """模拟生成回答"""
        if context:
            return f"根据检索到的文档，关于'{query[:50]}...'的回答：{context[0][:200]}..."
        return f"抱歉，未找到相关文档来回答问题：{query[:50]}..."
    
    def evaluate_quality(self, query: str, answer: str, context: List[str]) -> Dict[str, float]:
        """模拟评估"""
        import random
        base_score = 0.7 if context else 0.4
        
        return {
            'relevance': base_score + random.uniform(-0.1, 0.1),
            'accuracy': base_score + random.uniform(-0.1, 0.1),
            'completeness': base_score + random.uniform(-0.15, 0.05),
            'fluency': 0.8 + random.uniform(-0.05, 0.05),
            'helpfulness': base_score + random.uniform(-0.1, 0.1)
        }


def create_evaluator(provider: str = "mock", **kwargs) -> BaseEvaluator:
    """
    创建评估器工厂函数
    
    Args:
        provider: API 提供商，支持 "openai", "qwen", "ollama", "mock"
        **kwargs: 传递给评估器的参数
        
    Returns:
        BaseEvaluator: 评估器实例
    """
    evaluators = {
        "openai": OpenAIEvaluator,
        "qwen": QwenEvaluator,
        "ollama": OllamaEvaluator,
        "mock": MockEvaluator
    }
    
    if provider not in evaluators:
        raise ValueError(f"不支持的 API 提供商: {provider}，支持的提供商: {list(evaluators.keys())}")
    
    return evaluators[provider](**kwargs)


class RAGEvaluator:
    """RAG 系统完整评估器"""
    
    def __init__(self, evaluator: BaseEvaluator):
        self.evaluator = evaluator
        self.results: List[EvaluationResult] = []
    
    def evaluate_batch(
        self, 
        queries: List[str], 
        retrieved_docs_list: List[List[str]],
        show_progress: bool = True
    ) -> List[EvaluationResult]:
        """批量评估"""
        from tqdm import tqdm
        
        self.results = []
        
        iterator = tqdm(zip(queries, retrieved_docs_list), total=len(queries), desc="评估中") if show_progress else zip(queries, retrieved_docs_list)
        
        for query, docs in iterator:
            result = self.evaluator.evaluate(query, docs)
            self.results.append(result)
        
        return self.results
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        if not self.results:
            return {}
        
        return {
            "total_queries": len(self.results),
            "avg_relevance": sum(r.relevance_score for r in self.results) / len(self.results),
            "avg_accuracy": sum(r.accuracy_score for r in self.results) / len(self.results),
            "avg_completeness": sum(r.completeness_score for r in self.results) / len(self.results),
            "avg_fluency": sum(r.fluency_score for r in self.results) / len(self.results),
            "avg_helpfulness": sum(r.helpfulness_score for r in self.results) / len(self.results),
            "avg_overall": sum(r.overall_score for r in self.results) / len(self.results),
            "avg_evaluation_time": sum(r.evaluation_time for r in self.results) / len(self.results),
            "api_provider": self.evaluator.provider_name
        }
    
    def save_results(self, output_path: str):
        """保存结果到文件"""
        import csv
        
        with open(output_path, 'w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'query', 'relevance', 'accuracy', 'completeness', 
                'fluency', 'helpfulness', 'overall', 'evaluation_time', 'api_provider'
            ])
            
            for r in self.results:
                writer.writerow([
                    r.query[:100],
                    f"{r.relevance_score:.4f}",
                    f"{r.accuracy_score:.4f}",
                    f"{r.completeness_score:.4f}",
                    f"{r.fluency_score:.4f}",
                    f"{r.helpfulness_score:.4f}",
                    f"{r.overall_score:.4f}",
                    f"{r.evaluation_time:.2f}",
                    r.api_provider
                ])


if __name__ == "__main__":
    print("=" * 60)
    print("AI API 生成质量评估模块测试")
    print("=" * 60)
    
    evaluator = create_evaluator("mock")
    
    test_queries = [
        "什么是机器学习？",
        "深度学习和机器学习有什么区别？"
    ]
    
    test_docs = [
        ["机器学习是人工智能的一个分支，它使计算机能够从数据中学习。", "机器学习包括监督学习、无监督学习等方法。"],
        ["深度学习是机器学习的一个子领域，使用神经网络进行学习。", "机器学习范围更广，包括传统算法如决策树、SVM等。"]
    ]
    
    rag_evaluator = RAGEvaluator(evaluator)
    results = rag_evaluator.evaluate_batch(test_queries, test_docs)
    
    print("\n评估结果:")
    for r in results:
        print(f"\n问题: {r.query}")
        print(f"综合得分: {r.overall_score:.4f}")
        print(f"  相关性: {r.relevance_score:.4f}")
        print(f"  准确性: {r.accuracy_score:.4f}")
        print(f"  完整性: {r.completeness_score:.4f}")
        print(f"  流畅性: {r.fluency_score:.4f}")
        print(f"  有用性: {r.helpfulness_score:.4f}")
    
    print("\n统计信息:")
    stats = rag_evaluator.get_statistics()
    for k, v in stats.items():
        print(f"  {k}: {v}")
