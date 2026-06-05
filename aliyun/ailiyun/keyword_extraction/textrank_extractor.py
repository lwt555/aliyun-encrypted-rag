#!/usr/bin/env python3
"""
TextRank关键词提取器
基于PageRank算法的关键词提取方法
"""

import networkx as nx
from typing import List, Tuple, Optional
from .base_extractor import BaseKeywordExtractor
from .utils.tokenization import tokenize_text
from .utils.stopwords import filter_stopwords


class TextRankExtractor(BaseKeywordExtractor):
    """
    TextRank关键词提取器
    基于PageRank算法，通过构建词语共现网络来计算词语重要性
    """
    
    def __init__(self, window_size: int = 2, damping_factor: float = 0.85, **kwargs):
        """
        初始化TextRank关键词提取器
        
        Args:
            window_size: 词语共现窗口大小
            damping_factor: PageRank阻尼系数
            kwargs: 其他配置参数
        """
        super().__init__(**kwargs)
        self.window_size = window_size
        self.damping_factor = damping_factor
    
    def extract_keywords(self, text: str, max_keywords: int = 10) -> List[Tuple[str, float]]:
        """
        使用TextRank算法提取关键词
        
        Args:
            text: 要提取关键词的文本
            max_keywords: 最大返回关键词数量
            
        Returns:
            List[Tuple[str, float]]: 关键词列表，每个元素是(关键词, 权重)
        """
        if not text or not isinstance(text, str):
            return []
        
        try:
            # 1. 分词和预处理
            words = tokenize_text(text)
            filtered_words = filter_stopwords(words)
            
            # 额外过滤掉标点符号和短词
            import string
            filtered_words = [
                word for word in filtered_words 
                if word not in string.punctuation 
                and len(word) > 1
                and not word.isdigit()
            ]
            
            if not filtered_words:
                return []
            
            # 2. 构建词语共现网络
            word_graph = self._build_word_graph(filtered_words)
            
            # 3. 计算PageRank分数
            scores = self._calculate_textrank_scores(word_graph)
            
            # 4. 排序并返回前max_keywords个关键词
            sorted_keywords = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            return sorted_keywords[:max_keywords]
        except Exception as e:
            print(f"TextRank提取关键词失败: {e}")
            return []
    
    def _build_word_graph(self, words: List[str]) -> nx.DiGraph:
        """
        构建词语共现网络
        
        Args:
            words: 分词后的词语列表
            
        Returns:
            nx.DiGraph: 词语共现网络
        """
        graph = nx.DiGraph()
        
        # 添加节点
        for word in set(words):
            graph.add_node(word)
        
        # 添加边：窗口内的词语两两连接
        for i in range(len(words)):
            # 窗口范围
            start = max(0, i - self.window_size)
            end = min(len(words), i + self.window_size + 1)
            
            # 窗口内的词语与当前词语连接
            for j in range(start, end):
                if i != j:
                    source = words[i]
                    target = words[j]
                    if source != target:  # 避免自环
                        # 增加边的权重，多次共现权重更高
                        if graph.has_edge(source, target):
                            graph[source][target]['weight'] += 1
                        else:
                            graph.add_edge(source, target, weight=1.0)
        
        return graph
    
    def _calculate_textrank_scores(self, graph: nx.DiGraph) -> dict:
        """
        计算TextRank分数
        
        Args:
            graph: 词语共现网络
            
        Returns:
            dict: 词语到分数的映射
        """
        # 使用networkx内置的pagerank算法
        scores = nx.pagerank(
            graph, 
            alpha=self.damping_factor, 
            max_iter=100, 
            tol=1e-6
        )
        return scores
