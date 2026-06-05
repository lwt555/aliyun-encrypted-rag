#!/usr/bin/env python3
"""
关键词提取器基类
定义所有关键词提取器的统一接口
"""

from abc import ABC, abstractmethod
from typing import List, Tuple


class BaseKeywordExtractor(ABC):
    """
    关键词提取器基类
    所有关键词提取器必须继承此类并实现extract_keywords方法
    """
    
    def __init__(self, **kwargs):
        """
        初始化提取器
        
        Args:
            kwargs: 提取器的配置参数
        """
        self.config = kwargs
    
    @abstractmethod
    def extract_keywords(self, text: str, max_keywords: int = 10) -> List[Tuple[str, float]]:
        """
        提取文本中的关键词
        
        Args:
            text: 要提取关键词的文本
            max_keywords: 最大返回关键词数量
            
        Returns:
            List[Tuple[str, float]]: 关键词列表，每个元素是(关键词, 权重)元组
        """
        raise NotImplementedError("子类必须实现extract_keywords方法")
    
    def get_name(self) -> str:
        """
        获取提取器名称
        
        Returns:
            str: 提取器名称
        """
        return self.__class__.__name__
