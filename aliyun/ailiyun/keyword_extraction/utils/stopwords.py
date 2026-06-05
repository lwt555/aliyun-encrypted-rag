#!/usr/bin/env python3
"""
停用词处理工具
提供停用词加载和检查功能
"""

import os
from typing import Set

# 默认英文停用词
ENGLISH_STOPWORDS = {
    'a', 'an', 'the', 'and', 'or', 'but', 'if', 'because', 'as', 'what', 'which', 'this',
    'that', 'these', 'those', 'then', 'just', 'so', 'than', 'such', 'both', 'through',
    'about', 'for', 'is', 'of', 'while', 'during', 'to', 'What', 'Which', 'Is', 'If',
    'While', 'This', 'That', 'These', 'Those', 'Then', 'Just', 'So', 'Than', 'Such',
    'Both', 'Through', 'About', 'For', 'Is', 'Of', 'During', 'To', 'in', 'on', 'at',
    'by', 'with', 'from', 'up', 'into', 'over', 'after', 'beneath', 'under', 'above',
    'below', 'am', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had',
    'do', 'does', 'did', 'will', 'would', 'shall', 'should', 'may', 'might', 'must',
    'can', 'could', 'he', 'she', 'it', 'they', 'we', 'you', 'i', 'me', 'my', 'mine',
    'your', 'yours', 'his', 'her', 'hers', 'its', 'their', 'theirs', 'our', 'ours',
    'who', 'whom', 'whose', 'where', 'when', 'why', 'how', 'all', 'any', 'both', 'each',
    'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not', 'only', 'own',
    'same', 'so', 'than', 'too', 'very', 'can', 'will', 'just', 'don', 'should', 'now'
}

# 默认中文停用词
CHINESE_STOPWORDS = {
    '的', '了', '和', '是', '就', '都', '而', '及', '与', '着', '或', '一个', '这个',
    '那个', '这些', '那些', '之', '其', '更', '也', '还', '再', '但', '但', '于', '以',
    '对于', '关于', '对', '在', '向', '从', '由', '往', '当', '中', '也', '又', '并',
    '或', '而', '且', '则', '因为', '所以', '虽然', '但是', '然而', '如果', '即使',
    '不仅', '而且', '只有', '才', '只要', '就', '无论', '不管', '尽管', '还是', '要么',
    '与其', '不如', '之所以', '由于', '因此', '于是', '从而', '不然', '否则', '虽然',
    '可是', '不过', '不料', '另外', '同时', '再说', '总之', '姑且', '正是', '恰恰',
    '仿佛', '好像', '似乎', '犹如', '如同', '譬如', '例如', '诸如', '像', '如',
    '要', '想', '会', '能', '可能', '可以', '应该', '应当', '必须', '需要', '得',
    '的话', '呢', '吗', '吧', '啊', '呀', '啦', '唉', '哦', '嗯', '哼', '喂', '嘿',
    '嗨', '咳', '哦', '嗯', '哼', '喂', '嘿', '嗨', '咳', '唉', '呀', '啦', '啊', '吧',
    '吗', '呢', '的', '了', '和', '是', '就', '都', '而', '及', '与', '着', '或',
    '一个', '这个', '那个', '这些', '那些', '之', '其', '更', '也', '还', '再', '但',
    '但', '于', '以', '对于', '关于', '对', '在', '向', '从', '由', '往', '当', '中',
    '也', '又', '并', '或', '而', '且', '则', '因为', '所以', '虽然', '但是', '然而',
    '如果', '即使', '不仅', '而且', '只有', '才', '只要', '就', '无论', '不管',
    '尽管', '还是', '要么', '与其', '不如', '之所以', '由于', '因此', '于是',
    '从而', '不然', '否则', '虽然', '可是', '不过', '不料', '另外', '同时', '再说',
    '总之', '姑且', '正是', '恰恰', '仿佛', '好像', '似乎', '犹如', '如同', '譬如',
    '例如', '诸如', '像', '如', '要', '想', '会', '能', '可能', '可以', '应该', '应当',
    '必须', '需要', '得', '的话', '呢', '吗', '吧', '啊', '呀', '啦', '唉', '哦',
    '嗯', '哼', '喂', '嘿', '嗨', '咳', '哦', '嗯', '哼', '喂', '嘿', '嗨', '咳', '唉',
    '呀', '啦', '啊', '吧', '吗', '呢'
}

# 合并所有停用词
DEFAULT_STOPWORDS = ENGLISH_STOPWORDS.union(CHINESE_STOPWORDS)


def get_stopwords(custom_stopwords: Set[str] = None) -> Set[str]:
    """
    获取停用词集合
    
    Args:
        custom_stopwords: 自定义停用词集合，会与默认停用词合并
        
    Returns:
        Set[str]: 停用词集合
    """
    stopwords = DEFAULT_STOPWORDS.copy()
    if custom_stopwords:
        stopwords.update(custom_stopwords)
    return stopwords


class StopwordFilter:
    """
    停用词过滤器
    """
    
    def __init__(self, custom_stopwords: Set[str] = None):
        """
        初始化停用词过滤器
        
        Args:
            custom_stopwords: 自定义停用词集合
        """
        self.stopwords = get_stopwords(custom_stopwords)
    
    def is_stopword(self, word: str) -> bool:
        """
        检查词语是否为停用词
        
        Args:
            word: 要检查的词语
            
        Returns:
            bool: 是否为停用词
        """
        return word.lower() in self.stopwords
    
    def filter_stopwords(self, words: list) -> list:
        """
        过滤停用词
        
        Args:
            words: 要过滤的词语列表
            
        Returns:
            list: 过滤后的词语列表
        """
        return [word for word in words if not self.is_stopword(word)]


# 全局停用词过滤器实例
_stopword_filter = StopwordFilter()


def is_stopword(word: str) -> bool:
    """
    检查词语是否为停用词（使用全局过滤器）
    
    Args:
        word: 要检查的词语
        
    Returns:
        bool: 是否为停用词
    """
    return _stopword_filter.is_stopword(word)


def filter_stopwords(words: list) -> list:
    """
    过滤停用词（使用全局过滤器）
    
    Args:
        words: 要过滤的词语列表
        
    Returns:
        list: 过滤后的词语列表
    """
    return _stopword_filter.filter_stopwords(words)
