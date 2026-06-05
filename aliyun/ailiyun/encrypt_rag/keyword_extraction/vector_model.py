#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
词向量模型

该模块提供了预训练词向量的加载和相似度计算功能，支持：
- 加载Word2Vec、GloVe等预训练模型
- 基于向量相似度查找近义词
- 支持动态加载和卸载模型
- 对OOV（未登录词）的处理
"""

from typing import List, Optional
import os
import numpy as np

class VectorModel:
    """
    预训练词向量模型
    """
    
    def __init__(self, model_path: str = None, model_type: str = 'word2vec', debug: bool = False):
        """
        初始化词向量模型
        
        Args:
            model_path: 预训练模型路径
            model_type: 模型类型，可选值：
                - 'word2vec': Word2Vec模型
                - 'glove': GloVe模型
                - 'fasttext': FastText模型
            debug: 是否开启调试模式，默认False
        """
        self.model_path = model_path
        self.model_type = model_type
        self.model = None
        self.is_loaded = False
        self.vocab = set()
        self.debug = debug  # 添加调试模式参数
        
        # 尝试加载模型
        if model_path:
            self.load_model()
    
    def load_model(self, model_path: str = None, model_type: str = None):
        """
        加载预训练词向量模型
        
        Args:
            model_path: 预训练模型路径
            model_type: 模型类型
        """
        self.model_path = model_path or self.model_path
        self.model_type = model_type or self.model_type
        
        if not self.model_path:
            if self.debug:
                print("未指定模型路径，无法加载词向量模型")
            return False
        
        if not os.path.exists(self.model_path):
            if self.debug:
                print(f"模型文件不存在: {self.model_path}")
            return False
        
        try:
            if self.model_type == 'word2vec':
                self._load_word2vec_model()
            elif self.model_type == 'glove':
                self._load_glove_model()
            elif self.model_type == 'fasttext':
                self._load_fasttext_model()
            else:
                if self.debug:
                    print(f"不支持的模型类型: {self.model_type}")
                return False
            
            self.is_loaded = True
            if self.debug:
                print(f"成功加载{self.model_type}模型: {self.model_path}")
            return True
        except Exception as e:
            if self.debug:
                print(f"加载模型失败: {e}")
            self.is_loaded = False
            return False
    
    def _load_word2vec_model(self):
        """
        加载Word2Vec模型
        """
        try:
            from gensim.models import Word2Vec
            self.model = Word2Vec.load(self.model_path)
            self.vocab = set(self.model.wv.key_to_index.keys())
        except ImportError:
            if self.debug:
                print("gensim未安装，无法加载Word2Vec模型")
            raise
    
    def _load_glove_model(self):
        """
        加载GloVe模型
        """
        try:
            from gensim.models import KeyedVectors
            self.model = KeyedVectors.load_word2vec_format(self.model_path, binary=False, no_header=True)
            self.vocab = set(self.model.key_to_index.keys())
        except ImportError:
            if self.debug:
                print("gensim未安装，无法加载GloVe模型")
            raise
    
    def _load_fasttext_model(self):
        """
        加载FastText模型
        """
        try:
            from gensim.models import FastText
            self.model = FastText.load(self.model_path)
            self.vocab = set(self.model.wv.key_to_index.keys())
        except ImportError:
            if self.debug:
                print("gensim未安装，无法加载FastText模型")
            raise
    
    def get_similar_words(self, word: str, topn: int = 5) -> List[str]:
        """
        根据词向量相似度获取近义词
        
        Args:
            word: 目标词
            topn: 返回的近义词数量
            
        Returns:
            近义词列表
        """
        if not self.is_loaded or not self.model:
            if self.debug:
                print("词向量模型未加载，无法获取近义词")
            return []
        
        if word not in self.vocab:
            if self.debug:
                print(f"词 '{word}' 不在词向量模型的词汇表中")
            return []
        
        try:
            similar_words = self.model.wv.most_similar(word, topn=topn)
            # 返回前n个相似度最高的词，只返回词，不返回相似度
            return [similar_word for similar_word, similarity in similar_words]
        except Exception as e:
            if self.debug:
                print(f"获取近义词失败: {e}")
            return []
    
    def get_word_vector(self, word: str) -> Optional[np.ndarray]:
        """
        获取某个词的词向量
        
        Args:
            word: 目标词
            
        Returns:
            词向量，如果词不在词汇表中则返回None
        """
        if not self.is_loaded or not self.model:
            if self.debug:
                print("词向量模型未加载，无法获取词向量")
            return None
        
        if word not in self.vocab:
            if self.debug:
                print(f"词 '{word}' 不在词向量模型的词汇表中")
            return None
        
        try:
            return self.model.wv[word]
        except Exception as e:
            if self.debug:
                print(f"获取词向量失败: {e}")
            return None
    
    def calculate_similarity(self, word1: str, word2: str) -> float:
        """
        计算两个词之间的相似度
        
        Args:
            word1: 第一个词
            word2: 第二个词
            
        Returns:
            相似度值，范围[-1, 1]
        """
        if not self.is_loaded or not self.model:
            if self.debug:
                print("词向量模型未加载，无法计算相似度")
            return 0.0
        
        if word1 not in self.vocab or word2 not in self.vocab:
            if self.debug:
                print(f"词 '{word1}' 或 '{word2}' 不在词向量模型的词汇表中")
            return 0.0
        
        try:
            return self.model.wv.similarity(word1, word2)
        except Exception as e:
            if self.debug:
                print(f"计算相似度失败: {e}")
            return 0.0
    
    def unload_model(self):
        """
        卸载词向量模型，释放内存
        """
        if self.is_loaded:
            self.model = None
            self.vocab = set()
            self.is_loaded = False
            if self.debug:
                print("已卸载词向量模型，释放内存")
    
    def __del__(self):
        """
        析构函数，卸载模型
        """
        self.unload_model()
    
    def has_word(self, word: str) -> bool:
        """
        检查词是否在词汇表中
        
        Args:
            word: 要检查的词
            
        Returns:
            是否在词汇表中
        """
        return word in self.vocab
    
    def get_vocab_size(self) -> int:
        """
        获取词汇表大小
        
        Returns:
            词汇表大小
        """
        return len(self.vocab)
    
    def get_vectors_dim(self) -> int:
        """
        获取词向量维度
        
        Returns:
            词向量维度
        """
        if not self.is_loaded or not self.model:
            return 0
        
        try:
            return self.model.wv.vector_size
        except Exception as e:
            if self.debug:
                print(f"获取词向量维度失败: {e}")
            return 0
