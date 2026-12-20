#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
关键词提取核心类

该类整合了分词、TF-IDF计算和近义词扩展功能，提供了完整的关键词提取解决方案。
"""

from typing import List, Dict, Optional, Tuple
import re
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from .tokenizers import BaseTokenizer, create_tokenizer
from .synonym_manager import SynonymManager
from .vector_model import VectorModel

class KeywordExtractor:
    """
    关键词提取器
    
    该类整合了以下功能：
    - 多种分词算法
    - TF-IDF关键词计算
    - 静态+动态近义词词典
    - 基于预训练词向量的近义词发现
    """
    
    def __init__(self, 
                 tokenizer_type: str = 'jieba',
                 max_keywords: int = 10,
                 use_synonyms: bool = True,
                 use_vector_similarity: bool = True,
                 vector_topn: int = 3,
                 vector_model_path: str = None,
                 vector_model_type: str = 'word2vec',
                 synonym_manager: SynonymManager = None,
                 debug: bool = False):
        """
        初始化关键词提取器
        
        Args:
            tokenizer_type: 分词器类型
            max_keywords: 最大关键词数量
            use_synonyms: 是否使用近义词扩展
            use_vector_similarity: 是否使用词向量相似度扩展
            vector_topn: 词向量扩展的数量
            vector_model_path: 预训练词向量模型路径
            vector_model_type: 词向量模型类型
            synonym_manager: 近义词管理器实例
            debug: 是否开启调试模式，默认False
        """
        # 配置参数
        self.tokenizer_type = tokenizer_type
        self.max_keywords = max_keywords
        self.use_synonyms = use_synonyms
        self.use_vector_similarity = use_vector_similarity
        self.vector_topn = vector_topn
        self.debug = debug  # 添加调试模式参数
        
        # 初始化分词器
        self.tokenizer: BaseTokenizer = create_tokenizer(tokenizer_type, debug=debug)
        
        # 初始化词向量模型（如果提供了路径）
        self.vector_model = None
        if vector_model_path:
            self.vector_model = VectorModel(vector_model_path, vector_model_type, debug=debug)
        
        # 初始化近义词管理器
        if synonym_manager:
            self.synonym_manager = synonym_manager
        else:
            self.synonym_manager = SynonymManager(vector_model=self.vector_model, debug=debug)
        
        # 如果使用词向量相似度但未提供向量模型，更新use_vector_similarity为False
        if self.use_vector_similarity and not self.vector_model:
            if self.debug:
                print("未提供词向量模型，将关闭词向量相似度扩展")
            self.use_vector_similarity = False
        
        # 初始化TF-IDF向量器
        self.tfidf_vectorizer = TfidfVectorizer(
            tokenizer=lambda text: [word.strip() for word in self.tokenizer.tokenize(text) if word.strip() not in self.stopwords and len(word.strip()) > 1],
            ngram_range=(1, 2),
            max_df=1.0,
            min_df=1,
            max_features=5000
        )
        
        # 停用词表
        self.stopwords = {
            '的', '了', '和', '是', '就', '都', '而', '及', '与', '到', '在', '从',
            '向', '对', '对于', '关于', '之', '以', '为', '被', '由', '让', '把',
            '通过', '经过', '因为', '所以', '虽然', '但是', '如果', '那么', '然而',
            '否则', '不过', '此外', '另外', '同时', '还有', '而且', '或者', '以及',
            '这里', '那里', '这些', '那些', '这个', '那个', '它们', '他们', '我们',
            '你们', '自己', '本身', '只有', '只要', '没有', '不', '没', '无', '非',
            '能够', '可以', '应该', '应当', '必须', '需要', '可能', '也许', '大概',
            '大约', '几乎', '差不多', '好像', '似乎', '显得', '觉得', '认为', '以为',
            '知道', '了解', '明白', '清楚', '看到', '听到', '说到', '做到', '得到'
        }
    
    def _preprocess_text(self, text: str) -> str:
        """
        文本预处理
        
        Args:
            text: 原始文本
            
        Returns:
            预处理后的文本
        """
        # 移除标点符号和特殊字符
        text = re.sub(r'[\s+\!"\#\$\%\&\'\(\)\*\+\,\-\.\/\:\;\<\=\>\?\@\[\\\]\^\_\`\{\|\}\~]', ' ', text)
        # 移除多余空格
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    def _filter_words(self, words: List[str]) -> List[str]:
        """
        过滤停用词和短词
        
        Args:
            words: 分词后的词列表
            
        Returns:
            过滤后的词列表
        """
        return [word for word in words if word not in self.stopwords and len(word) > 1]
    
    def extract_keywords(self, text: str, 
                        max_keywords: int = None,
                        use_synonyms: bool = None,
                        use_vector_similarity: bool = None,
                        vector_topn: int = None) -> List[str]:
        """
        提取关键词
        
        Args:
            text: 要提取关键词的文本
            max_keywords: 最大关键词数量
            use_synonyms: 是否使用近义词扩展
            use_vector_similarity: 是否使用词向量相似度扩展
            vector_topn: 词向量扩展的数量
            
        Returns:
            关键词列表
        """
        # 使用默认参数或传入的参数
        max_keywords = max_keywords or self.max_keywords
        use_synonyms = use_synonyms if use_synonyms is not None else self.use_synonyms
        use_vector_similarity = use_vector_similarity if use_vector_similarity is not None else self.use_vector_similarity
        vector_topn = vector_topn or self.vector_topn
        
        # 文本预处理
        cleaned_text = self._preprocess_text(text)
        if not cleaned_text:
            return []
        
        # TF-IDF关键词提取
        try:
            # 拟合TF-IDF模型
            self.tfidf_vectorizer.fit_transform([cleaned_text])
            
            # 获取特征词和IDF值
            feature_names = self.tfidf_vectorizer.get_feature_names_out()
            
            # 重新转换文本，获取TF-IDF向量
            tfidf_vector = self.tfidf_vectorizer.transform([cleaned_text]).toarray()[0]
            
            # 计算每个词的TF-IDF得分
            word_scores = list(zip(feature_names, tfidf_vector))
            word_scores.sort(key=lambda x: x[1], reverse=True)
            
            # 提取前N个关键词
            top_keywords = [word for word, score in word_scores[:max_keywords] if score > 0]
            
            # 如果没有提取到关键词，使用词频统计作为回退
            if not top_keywords:
                top_keywords = self._extract_keywords_fallback(cleaned_text, max_keywords)
            
            # 近义词扩展
            if use_synonyms:
                expanded_keywords = self._expand_with_synonyms(top_keywords, use_vector_similarity, vector_topn)
                return expanded_keywords[:max_keywords * 2]  # 扩展后返回更多关键词
            else:
                return top_keywords
                
        except Exception as e:
            if self.debug:
                print(f"TF-IDF提取失败，使用回退方法: {e}")
            return self._extract_keywords_fallback(cleaned_text, max_keywords)
    
    def _extract_keywords_fallback(self, text: str, max_keywords: int) -> List[str]:
        """
        关键词提取回退方法：基于词频
        
        Args:
            text: 文本
            max_keywords: 最大关键词数量
            
        Returns:
            关键词列表
        """
        # 分词
        words = self.tokenizer.tokenize(text)
        
        # 过滤停用词和短词
        filtered_words = self._filter_words(words)
        
        if not filtered_words:
            return []
        
        # 计算词频
        word_counts = Counter(filtered_words)
        
        # 提取前N个高频词
        top_words = [word for word, count in word_counts.most_common(max_keywords)]
        
        return top_words
    
    def _expand_with_synonyms(self, keywords: List[str], 
                             use_vector_similarity: bool, 
                             vector_topn: int) -> List[str]:
        """
        使用近义词扩展关键词
        
        Args:
            keywords: 原始关键词列表
            use_vector_similarity: 是否使用词向量相似度
            vector_topn: 词向量扩展数量
            
        Returns:
            扩展后的关键词列表
        """
        expanded_keywords = []
        seen_words = set()
        
        for keyword in keywords:
            # 去除关键词前后空格
            keyword = keyword.strip()
            
            if keyword in seen_words:
                continue
            
            # 添加原始关键词
            expanded_keywords.append(keyword)
            seen_words.add(keyword)
            
            # 从静态/动态词典获取近义词
            synonyms = self.synonym_manager.get_expanded_synonyms(
                keyword, 
                use_vector=use_vector_similarity, 
                vector_topn=vector_topn
            )
            
            # 添加近义词
            for synonym in synonyms:
                synonym = synonym.strip()
                if synonym not in seen_words:
                    expanded_keywords.append(synonym)
                    seen_words.add(synonym)
            
            # 反向查找：检查当前关键词是否是其他词的近义词
            for base_word in self.synonym_manager.get_all_words():
                if base_word in seen_words:
                    continue
                    
                base_synonyms = self.synonym_manager.get_expanded_synonyms(
                    base_word, 
                    use_vector=use_vector_similarity, 
                    vector_topn=vector_topn
                )
                
                if keyword in base_synonyms:
                    # 当前关键词是base_word的近义词，添加base_word及其近义词
                    expanded_keywords.append(base_word)
                    seen_words.add(base_word)
                    
                    for base_syn in base_synonyms:
                        base_syn = base_syn.strip()
                        if base_syn not in seen_words:
                            expanded_keywords.append(base_syn)
                            seen_words.add(base_syn)
        
        return expanded_keywords
    
    def add_synonym(self, word: str, synonyms: List[str]):
        """
        添加自定义近义词
        
        Args:
            word: 目标词
            synonyms: 近义词列表
        """
        self.synonym_manager.add_synonym(word, synonyms)
    
    def remove_synonym(self, word: str, synonym: str):
        """
        删除某个词的特定近义词
        
        Args:
            word: 目标词
            synonym: 要删除的近义词
        """
        self.synonym_manager.remove_synonym(word, synonym)
    
    def set_tokenizer(self, tokenizer_type: str):
        """
        切换分词器
        
        Args:
            tokenizer_type: 分词器类型
        """
        self.tokenizer = create_tokenizer(tokenizer_type, debug=self.debug)
        # 重新初始化TF-IDF向量器
        self.tfidf_vectorizer = TfidfVectorizer(
            tokenizer=lambda text: [word.strip() for word in self.tokenizer.tokenize(text) if word.strip() not in self.stopwords and len(word.strip()) > 1],
            ngram_range=(1, 2),
            max_df=1.0,
            min_df=1,
            max_features=5000
        )
    
    def load_vector_model(self, model_path: str, model_type: str = 'word2vec'):
        """
        加载预训练词向量模型
        
        Args:
            model_path: 模型路径
            model_type: 模型类型
        """
        self.vector_model = VectorModel(model_path, model_type, debug=self.debug)
        # 更新近义词管理器的向量模型
        self.synonym_manager.set_vector_model(self.vector_model)
        # 更新配置
        self.use_vector_similarity = True
    
    def get_keywords_with_scores(self, text: str, 
                               max_keywords: int = None) -> List[Tuple[str, float]]:
        """
        提取关键词并返回得分
        
        Args:
            text: 要提取关键词的文本
            max_keywords: 最大关键词数量
            
        Returns:
            关键词列表，包含词和得分
        """
        max_keywords = max_keywords or self.max_keywords
        
        # 文本预处理
        cleaned_text = self._preprocess_text(text)
        if not cleaned_text:
            return []
        
        try:
            # 拟合TF-IDF模型
            self.tfidf_vectorizer.fit_transform([cleaned_text])
            
            # 获取原始特征词并直接处理空格问题
            raw_feature_names = self.tfidf_vectorizer.get_feature_names_out()
            # 重新转换文本，获取TF-IDF向量
            tfidf_vector = self.tfidf_vectorizer.transform([cleaned_text]).toarray()[0]
            # 处理特征词，去除空格并构建映射
            feature_map = {}
            for i, raw_word in enumerate(raw_feature_names):
                # 去除所有空格，包括前缀、后缀和中间的空格
                cleaned_word = ''.join(raw_word.split())
                # 如果有相同的cleaned_word，保留得分最高的
                if cleaned_word not in feature_map or tfidf_vector[i] > feature_map[cleaned_word]:
                    feature_map[cleaned_word] = tfidf_vector[i]
            
            # 将映射转换为列表
            word_scores = sorted(feature_map.items(), key=lambda x: x[1], reverse=True)
            
            # 提取前N个关键词，确保没有空格前缀
            final_keywords = []
            for word, score in word_scores:
                # 去除所有空格
                cleaned_word = word.strip()
                if cleaned_word and score > 0 and cleaned_word not in [kw[0] for kw in final_keywords]:
                    final_keywords.append((cleaned_word, score))
                    if len(final_keywords) >= max_keywords:
                        break
            return final_keywords
            
        except Exception as e:
            if self.debug:
                print(f"TF-IDF提取失败，返回空结果: {e}")
            return []
    
    def batch_extract_keywords(self, texts: List[str], 
                              max_keywords: int = None,
                              use_synonyms: bool = None) -> List[List[str]]:
        """
        批量提取关键词
        
        Args:
            texts: 文本列表
            max_keywords: 最大关键词数量
            use_synonyms: 是否使用近义词扩展
            
        Returns:
            关键词列表的列表
        """
        return [self.extract_keywords(text, max_keywords, use_synonyms) for text in texts]
    
    def set_stopwords(self, stopwords: List[str]):
        """
        设置自定义停用词表
        
        Args:
            stopwords: 停用词列表
        """
        self.stopwords = set(stopwords)
    
    def add_stopwords(self, stopwords: List[str]):
        """
        添加停用词
        
        Args:
            stopwords: 要添加的停用词列表
        """
        self.stopwords.update(stopwords)
    
    def remove_stopwords(self, stopwords: List[str]):
        """
        删除停用词
        
        Args:
            stopwords: 要删除的停用词列表
        """
        for word in stopwords:
            if word in self.stopwords:
                self.stopwords.remove(word)
