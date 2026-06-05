#!/usr/bin/env python3
"""
传统关键词提取器
包含中英文文本的关键词提取逻辑
"""

import string
from typing import List, Tuple
from .base_extractor import BaseKeywordExtractor
from .utils.tokenization import tokenize_text, contains_cjk
from .utils.stopwords import filter_stopwords


class TraditionalExtractor(BaseKeywordExtractor):
    """
    传统关键词提取器
    支持中英文文本，根据文本类型选择不同的提取策略
    """
    
    def __init__(self, **kwargs):
        """
        初始化传统关键词提取器
        
        Args:
            kwargs: 配置参数
        """
        super().__init__(**kwargs)
    
    def extract_keywords(self, text: str, max_keywords: int = 10) -> List[Tuple[str, float]]:
        """
        提取文本关键词
        
        Args:
            text: 要提取关键词的文本
            max_keywords: 最大返回关键词数量
            
        Returns:
            List[Tuple[str, float]]: 关键词列表，每个元素是(关键词, 权重)
        """
        if not text or not isinstance(text, str):
            return []
        
        try:
            # 预处理：小写、去除大部分标点
            txt = text.lower()
            tbl = str.maketrans('', '', string.punctuation)
            txt = txt.translate(tbl)
            
            if contains_cjk(text):
                # 中文文本处理
                keywords = self._extract_chinese_keywords(txt, max_keywords)
            else:
                # 英文或其它语言处理
                keywords = self._extract_english_keywords(txt, max_keywords)
            
            return keywords[:max_keywords]
        except Exception:
            # 万一出错，回退到最简单的实现
            words = text.split()
            unique_words = list(dict.fromkeys(words))
            return [(word, 1.0) for word in unique_words[:max_keywords]]
    
    def _extract_chinese_keywords(self, text: str, max_keywords: int) -> List[Tuple[str, float]]:
        """
        提取中文文本关键词
        
        Args:
            text: 中文文本
            max_keywords: 最大返回关键词数量
            
        Returns:
            List[Tuple[str, float]]: 关键词列表
        """
        try:
            # 使用jieba分词
            words = tokenize_text(text)
            
            # 过滤停用词和短词
            filtered_words = filter_stopwords(words)
            filtered_words = [w for w in filtered_words if len(w) > 1]
            
            # 计算词频作为权重
            word_freq = {}
            for word in filtered_words:
                word_freq[word] = word_freq.get(word, 0) + 1
            
            # 按词频排序
            sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
            
            # 归一化权重
            if sorted_words:
                max_freq = sorted_words[0][1]
                return [(word, freq / max_freq) for word, freq in sorted_words[:max_keywords]]
            else:
                return []
        except Exception:
            # 回退到空格分词
            words = text.split()
            unique_words = list(dict.fromkeys(words))
            return [(word, 1.0) for word in unique_words[:max_keywords]]
    
    def _extract_english_keywords(self, text: str, max_keywords: int) -> List[Tuple[str, float]]:
        """
        提取英文文本关键词
        
        Args:
            text: 英文文本
            max_keywords: 最大返回关键词数量
            
        Returns:
            List[Tuple[str, float]]: 关键词列表
        """
        try:
            # 尝试使用 sklearn 的 TF-IDF 提取关键词
            from sklearn.feature_extraction.text import TfidfVectorizer
            
            # 配置TF-IDF向量器
            vec = TfidfVectorizer(stop_words='english', max_features=50)
            X = vec.fit_transform([text])
            
            # 获取特征词和权重
            feature_names = vec.get_feature_names_out()
            scores = X.toarray()[0]
            
            # 按权重排序
            ranked = sorted(((scores[i], feature_names[i]) for i in range(len(feature_names))), reverse=True)
            
            # 返回前max_keywords个关键词
            return [(word, score) for score, word in ranked[:max_keywords]]
        except Exception:
            # 回退到简单分词
            words = text.split()
            unique_words = list(dict.fromkeys(words))
            return [(word, 1.0) for word in unique_words[:max_keywords]]
