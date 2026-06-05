#!/usr/bin/env python3
"""
文本分词工具
支持中英文文本分词
"""

import re
from typing import List


def contains_cjk(text: str) -> bool:
    """
    检查文本是否包含中日韩字符
    
    Args:
        text: 要检查的文本
        
    Returns:
        bool: 是否包含中日韩字符
    """
    cjk_pattern = re.compile(r'[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]')
    return bool(cjk_pattern.search(text))


def tokenize_text(text: str, use_jieba: bool = True) -> List[str]:
    """
    对文本进行分词处理
    
    Args:
        text: 要分词的文本
        use_jieba: 是否使用jieba进行中文分词
        
    Returns:
        List[str]: 分词后的词语列表
    """
    # 移除多余空白字符
    text = re.sub(r'\s+', ' ', text.strip())
    
    if contains_cjk(text) and use_jieba:
        try:
            import jieba
            # 使用精确模式分词
            words = jieba.lcut(text)
            # 过滤掉空白字符
            words = [word.strip() for word in words if word.strip()]
            return words
        except ImportError:
            # 如果没有安装jieba，回退到空格分词
            return text.split()
    else:
        # 英文或其他语言：使用空格分词，移除标点符号
        # 保留字母、数字、下划线，其余视为分隔符
        text = re.sub(r'[^a-zA-Z0-9_\s]', ' ', text)
        words = text.split()
        # 转换为小写
        words = [word.lower() for word in words if word.strip()]
        return words
