#!/usr/bin/env python3
"""
关键词提取器集合
提供多种关键词提取方案的统一接口
"""

from .base_extractor import BaseKeywordExtractor
from .traditional_extractor import TraditionalExtractor
from .tfidf_extractor import TFIDFExtractor
from .textrank_extractor import TextRankExtractor
from .word2vec_extractor import Word2VecExtractor

# 延迟导入KeyBERT提取器，避免启动时依赖
KeyBERTExtractor = None

# 提取器类型映射
EXTRACTOR_TYPES = {
    'traditional': TraditionalExtractor,
    'tfidf': TFIDFExtractor,
    'textrank': TextRankExtractor,
    'word2vec': Word2VecExtractor
}


def get_extractor(extractor_type: str, **kwargs) -> BaseKeywordExtractor:
    """
    获取指定类型的关键词提取器
    
    Args:
        extractor_type: 提取器类型，可选值：
            - traditional: 传统关键词提取器
            - tfidf: TF-IDF关键词提取器
            - textrank: TextRankExtractor
            - word2vec: Word2Vec词聚类提取器
            - keybert: KeyBERT关键词提取器
        kwargs: 提取器的配置参数
        
    Returns:
        BaseKeywordExtractor: 关键词提取器实例
        
    Raises:
        ValueError: 如果提取器类型不支持
    """
    global KeyBERTExtractor
    global EXTRACTOR_TYPES
    
    # 动态导入KeyBERT提取器（如果需要）
    if extractor_type == 'keybert' and KeyBERTExtractor is None:
        try:
            from .keybert_extractor import KeyBERTExtractor
            EXTRACTOR_TYPES['keybert'] = KeyBERTExtractor
        except Exception as e:
            print(f"无法导入KeyBERT提取器: {e}")
            raise ValueError(f"不支持的提取器类型: {extractor_type}")
    
    if extractor_type not in EXTRACTOR_TYPES:
        raise ValueError(f"不支持的提取器类型: {extractor_type}，支持的类型有: {list(EXTRACTOR_TYPES.keys())}")
    
    return EXTRACTOR_TYPES[extractor_type](**kwargs)





def extract_keywords(
    text: str, 
    extractor_type: str = 'tfidf',
    max_keywords: int = 10,
    **kwargs
) -> list:
    """
    提取文本关键词的便捷函数
    
    Args:
        text: 要提取关键词的文本
        extractor_type: 提取器类型
        max_keywords: 最大返回关键词数量
        kwargs: 提取器配置参数
        
    Returns:
        list: 关键词列表，每个元素是(关键词, 权重)元组
    """
    extractor = get_extractor(extractor_type, **kwargs)
    return extractor.extract_keywords(text, max_keywords)
