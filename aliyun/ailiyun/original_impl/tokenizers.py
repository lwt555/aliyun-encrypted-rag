#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
分词器实现

该模块提供了多种分词器的实现，支持：
- jieba分词器（默认）
- jieba-fast分词器（高性能）
- thulac分词器（高精度）

所有分词器都实现了统一的接口，便于切换和扩展。
"""

from abc import ABC, abstractmethod
from typing import List

class BaseTokenizer(ABC):
    """
    分词器抽象基类
    """
    
    @abstractmethod
    def tokenize(self, text: str) -> List[str]:
        """
        对文本进行分词
        
        Args:
            text: 要分词的文本
            
        Returns:
            分词后的词列表
        """
        pass
    
    def __call__(self, text: str) -> List[str]:
        """
        支持直接调用分词器实例进行分词
        
        Args:
            text: 要分词的文本
            
        Returns:
            分词后的词列表
        """
        return self.tokenize(text)

class JiebaTokenizer(BaseTokenizer):
    """
    基于jieba的分词器实现
    """
    
    def __init__(self, use_hmm: bool = True, cut_all: bool = False, debug: bool = False):
        """
        初始化jieba分词器
        
        Args:
            use_hmm: 是否使用HMM模型
            cut_all: 是否全模式分词
            debug: 是否开启调试模式，默认False
        """
        self.debug = debug
        try:
            import jieba
            self.jieba = jieba
            self.use_hmm = use_hmm
            self.cut_all = cut_all
            if self.debug:
                print("成功初始化jieba分词器")
        except ImportError:
            if self.debug:
                print("jieba未安装，将使用默认分词方式")
            self.jieba = None
    
    def tokenize(self, text: str) -> List[str]:
        """
        使用jieba进行分词
        
        Args:
            text: 要分词的文本
            
        Returns:
            分词后的词列表
        """
        if self.jieba is not None:
            return list(self.jieba.cut(text, HMM=self.use_hmm, cut_all=self.cut_all))
        else:
            # 使用简单的分词方式作为回退
            return text.split()

class JiebaFastTokenizer(BaseTokenizer):
    """
    基于jieba-fast的分词器实现
    
    jieba-fast是jieba的高性能版本，使用Rust实现，速度更快
    """
    
    def __init__(self, use_hmm: bool = True, debug: bool = False):
        """
        初始化jieba-fast分词器
        
        Args:
            use_hmm: 是否使用HMM模型
            debug: 是否开启调试模式，默认False
        """
        self.debug = debug
        try:
            import jieba_fast as jieba
            self.jieba = jieba
            self.use_hmm = use_hmm
            if self.debug:
                print("成功初始化jieba-fast分词器")
        except ImportError:
            if self.debug:
                print("jieba-fast未安装，将回退到jieba分词器")
            # 回退到普通jieba分词器
            self.jieba = None
            self.fallback_tokenizer = JiebaTokenizer(use_hmm=use_hmm, debug=debug)
    
    def tokenize(self, text: str) -> List[str]:
        """
        使用jieba-fast进行分词
        
        Args:
            text: 要分词的文本
            
        Returns:
            分词后的词列表
        """
        if self.jieba is not None:
            return list(self.jieba.cut(text, HMM=self.use_hmm))
        else:
            # 回退到普通jieba分词器
            return self.fallback_tokenizer.tokenize(text)

class ThulacTokenizer(BaseTokenizer):
    """
    基于thulac的分词器实现
    
    thulac是清华大学开发的分词器，具有较高的准确性
    """
    
    def __init__(self, seg_only: bool = True, debug: bool = False):
        """
        初始化thulac分词器
        
        Args:
            seg_only: 是否只分词，不分词性
            debug: 是否开启调试模式，默认False
        """
        self.debug = debug
        try:
            import thulac
            self.thulac = thulac.thulac(seg_only=seg_only)
            self.seg_only = seg_only
            if self.debug:
                print("成功初始化thulac分词器")
        except ImportError:
            if self.debug:
                print("thulac未安装，将回退到jieba分词器")
            # 回退到jieba分词器
            self.thulac = None
            self.fallback_tokenizer = JiebaTokenizer(debug=debug)
    
    def tokenize(self, text: str) -> List[str]:
        """
        使用thulac进行分词
        
        Args:
            text: 要分词的文本
            
        Returns:
            分词后的词列表
        """
        if self.thulac is not None:
            # thulac分词返回的是词和词性的元组列表，只取词
            return [word for word, pos in self.thulac.cut(text)]
        else:
            # 回退到jieba分词器
            return self.fallback_tokenizer.tokenize(text)

# 分词器工厂函数
def create_tokenizer(tokenizer_type: str = 'jieba', debug: bool = False, **kwargs) -> BaseTokenizer:
    """
    创建分词器实例
    
    Args:
        tokenizer_type: 分词器类型，可选值：
            - 'jieba': 使用jieba分词器
            - 'jieba_fast': 使用jieba-fast分词器
            - 'thulac': 使用thulac分词器
        debug: 是否开启调试模式，默认False
        **kwargs: 分词器的额外参数
        
    Returns:
        分词器实例
    """
    tokenizer_map = {
        'jieba': JiebaTokenizer,
        'jieba_fast': JiebaFastTokenizer,
        'thulac': ThulacTokenizer
    }
    
    # 将debug参数添加到kwargs中
    kwargs['debug'] = debug
    
    if tokenizer_type in tokenizer_map:
        return tokenizer_map[tokenizer_type](**kwargs)
    else:
        if debug:
            print(f"未知的分词器类型: {tokenizer_type}，将使用默认的jieba分词器")
        return JiebaTokenizer(**kwargs)
