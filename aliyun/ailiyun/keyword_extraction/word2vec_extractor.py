#!/usr/bin/env python3
"""
Word2Vec词聚类关键词提取器
使用预训练Word2Vec模型和K-means聚类进行关键词提取
"""

from typing import List, Tuple, Optional
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
from .base_extractor import BaseKeywordExtractor
from .utils.tokenization import tokenize_text
from .utils.stopwords import filter_stopwords
from .utils.word_vectors import load_word2vec_model, get_word_vector


class Word2VecExtractor(BaseKeywordExtractor):
    """
    Word2Vec词聚类关键词提取器
    使用预训练Word2Vec模型将词语转换为向量，然后通过K-means聚类提取关键词
    """
    
    def __init__(self, word2vec_path: str = None, num_clusters: int = 3, **kwargs):
        """
        初始化Word2Vec关键词提取器
        
        Args:
            word2vec_path: Word2Vec模型路径
            num_clusters: 聚类数量
            kwargs: 其他配置参数
        """
        super().__init__(**kwargs)
        self.word2vec_path = word2vec_path
        self.num_clusters = num_clusters
        self.word2vec_model = load_word2vec_model(word2vec_path)
    
    def extract_keywords(self, text: str, max_keywords: int = 10) -> List[Tuple[str, float]]:
        """
        使用Word2Vec词聚类提取关键词
        
        Args:
            text: 要提取关键词的文本
            max_keywords: 最大返回关键词数量
            
        Returns:
            List[Tuple[str, float]]: 关键词列表，每个元素是(关键词, 权重)
        """
        if not text or not isinstance(text, str) or not self.word2vec_model:
            return []
        
        try:
            # 1. 分词和预处理
            words = tokenize_text(text)
            filtered_words = filter_stopwords(words)
            
            # 只保留模型中存在的词语
            valid_words = [word for word in filtered_words if word in self.word2vec_model.key_to_index]
            
            if len(valid_words) < self.num_clusters:
                # 词语数量不足聚类数量，直接返回词频排序
                return self._extract_fallback_keywords(filtered_words, max_keywords)
            
            # 2. 获取词语向量
            word_vectors = np.array([self.word2vec_model[word] for word in valid_words])
            
            # 3. K-means聚类
            kmeans = KMeans(n_clusters=min(self.num_clusters, len(valid_words)), random_state=42)
            cluster_labels = kmeans.fit_predict(word_vectors)
            
            # 4. 提取聚类中心附近的关键词
            keywords = self._extract_cluster_keywords(valid_words, word_vectors, kmeans)
            
            # 5. 排序并返回前max_keywords个关键词
            sorted_keywords = sorted(keywords.items(), key=lambda x: x[1], reverse=True)
            return sorted_keywords[:max_keywords]
        except Exception as e:
            print(f"Word2Vec提取关键词失败: {e}")
            # 回退到词频提取
            words = tokenize_text(text)
            filtered_words = filter_stopwords(words)
            return self._extract_fallback_keywords(filtered_words, max_keywords)
    
    def _extract_fallback_keywords(self, words: List[str], max_keywords: int) -> List[Tuple[str, float]]:
        """
        回退的关键词提取方法，基于词频
        
        Args:
            words: 词语列表
            max_keywords: 最大返回关键词数量
            
        Returns:
            List[Tuple[str, float]]: 关键词列表
        """
        # 计算词频
        word_freq = {}
        for word in words:
            word_freq[word] = word_freq.get(word, 0) + 1
        
        # 归一化权重
        if word_freq:
            max_freq = max(word_freq.values())
            for word in word_freq:
                word_freq[word] = word_freq[word] / max_freq
        
        # 排序并返回
        sorted_keywords = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
        return sorted_keywords[:max_keywords]
    
    def _extract_cluster_keywords(self, words: List[str], word_vectors: np.ndarray, kmeans: KMeans) -> dict:
        """
        从聚类结果中提取关键词
        
        Args:
            words: 词语列表
            word_vectors: 词语向量矩阵
            kmeans: K-means聚类模型
            
        Returns:
            dict: 关键词到权重的映射
        """
        cluster_centers = kmeans.cluster_centers_
        cluster_labels = kmeans.labels_
        
        # 计算每个词语到其聚类中心的相似度作为权重
        keyword_scores = {}
        for i, word in enumerate(words):
            cluster_idx = cluster_labels[i]
            center = cluster_centers[cluster_idx]
            word_vec = word_vectors[i]
            
            # 计算余弦相似度
            similarity = cosine_similarity([word_vec], [center])[0][0]
            
            # 更新关键词分数
            if word in keyword_scores:
                keyword_scores[word] = max(keyword_scores[word], similarity)
            else:
                keyword_scores[word] = similarity
        
        return keyword_scores
