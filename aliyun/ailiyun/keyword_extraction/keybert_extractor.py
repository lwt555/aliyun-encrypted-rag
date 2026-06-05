#!/usr/bin/env python3
"""
KeyBERT关键词提取器
基于BERT嵌入的关键词提取方法
"""

from typing import List, Tuple
from .base_extractor import BaseKeywordExtractor


class KeyBERTExtractor(BaseKeywordExtractor):
    """
    KeyBERT关键词提取器
    使用BERT嵌入和余弦相似度来提取文档中的关键词
    """
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", **kwargs):
        """
        初始化KeyBERT关键词提取器
        
        Args:
            model_name: Sentence-Transformer模型名称
            kwargs: 其他配置参数
        """
        super().__init__(**kwargs)
        self.model_name = model_name
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """
        加载KeyBERT模型
        """
        try:
            from keybert import KeyBERT
            self.model = KeyBERT(model=self.model_name)
            print(f"成功加载KeyBERT模型: {self.model_name}")
        except Exception as e:
            print(f"加载KeyBERT模型失败: {e}")
            self.model = None
    
    def extract_keywords(self, text: str, max_keywords: int = 10) -> List[Tuple[str, float]]:
        """
        使用KeyBERT提取关键词
        
        Args:
            text: 要提取关键词的文本
            max_keywords: 最大返回关键词数量
            
        Returns:
            List[Tuple[str, float]]: 关键词列表，每个元素是(关键词, 权重)
        """
        if not text or not isinstance(text, str) or not self.model:
            return []
        
        try:
            # 使用KeyBERT提取关键词
            keywords = self.model.extract_keywords(
                text,
                keyphrase_ngram_range=(1, 1),  # 只提取单个词
                stop_words="english",  # 使用内置停用词
                top_n=max_keywords * 2  # 提取更多关键词用于过滤
            )
            
            # 过滤和后处理，确保关键词长度为2个字
            filtered_keywords = []
            seen = set()
            
            for keyword, weight in keywords:
                # 过滤长度不是2的关键词
                if len(keyword) == 2:
                    # 去重
                    if keyword not in seen:
                        seen.add(keyword)
                        filtered_keywords.append((keyword, weight))
                # 对长关键词进行分词处理
                elif len(keyword) > 2:
                    try:
                        import jieba
                        # 使用jieba分词
                        words = jieba.lcut(keyword)
                        for word in words:
                            if len(word) == 2 and word not in seen:
                                seen.add(word)
                                filtered_keywords.append((word, weight))
                    except Exception:
                        continue
            
            # 按权重排序，取前max_keywords个
            filtered_keywords.sort(key=lambda x: x[1], reverse=True)
            return filtered_keywords[:max_keywords]
        except Exception as e:
            print(f"KeyBERT提取关键词失败: {e}")
            return []