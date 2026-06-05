#!/usr/bin/env python3
# -*- coding: utf-8 -*- 

"""
关键词提取模块

该模块提供了功能强大的关键词提取功能，支持：
- 多种分词算法（jieba、jieba-fast、thulac）
- 静态+动态近义词词典
- 基于预训练词向量的近义词发现
- 可扩展的架构设计
"""

__all__ = [
    'KeywordExtractor',
    'SynonymManager',
    'JiebaTokenizer',
    'JiebaFastTokenizer',
    'ThulacTokenizer',
    'VectorModel'
]

__version__ = '1.0.0'
