#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
近义词管理类

该类负责近义词的加载、管理和扩展，支持：
- 静态近义词词典加载
- 动态近义词添加/删除
- 基于预训练词向量的近义词发现
- 批量近义词扩展
"""

import json
import os
from typing import List, Dict, Optional

class SynonymManager:
    """
    近义词管理器
    """
    
    def __init__(self, 
                 static_dict_path: str = None, 
                 dynamic_dict_path: str = None,
                 vector_model = None,
                 debug: bool = False):
        """
        初始化近义词管理器
        
        Args:
            static_dict_path: 静态近义词词典路径
            dynamic_dict_path: 动态近义词词典路径
            vector_model: 预训练词向量模型
            debug: 是否开启调试模式，默认False
        """
        # 设置默认路径
        default_dir = os.path.dirname(os.path.abspath(__file__))
        self.static_dict_path = static_dict_path or os.path.join(default_dir, 'static_synonyms.json')
        self.dynamic_dict_path = dynamic_dict_path or os.path.join(default_dir, 'dynamic_synonyms.json')
        self.vector_model = vector_model
        self.debug = debug  # 添加调试模式参数
        
        # 初始化近义词词典
        self.synonyms: Dict[str, List[str]] = {}
        
        # 加载静态词典
        self._load_static_dict()
        
        # 加载动态词典
        self._load_dynamic_dict()
    
    def _load_static_dict(self):
        """
        加载静态近义词词典
        """
        try:
            with open(self.static_dict_path, 'r', encoding='utf-8') as f:
                static_synonyms = json.load(f)
            self.synonyms.update(static_synonyms)
            if self.debug:
                print(f"成功加载静态近义词词典，包含 {len(static_synonyms)} 个词条")
        except Exception as e:
            if self.debug:
                print(f"加载静态近义词词典失败: {e}")
    
    def _load_dynamic_dict(self):
        """
        加载动态近义词词典
        """
        try:
            if os.path.exists(self.dynamic_dict_path):
                with open(self.dynamic_dict_path, 'r', encoding='utf-8') as f:
                    dynamic_synonyms = json.load(f)
                self.synonyms.update(dynamic_synonyms)
                if self.debug:
                    print(f"成功加载动态近义词词典，包含 {len(dynamic_synonyms)} 个词条")
            else:
                # 创建空的动态词典文件
                with open(self.dynamic_dict_path, 'w', encoding='utf-8') as f:
                    json.dump({}, f, ensure_ascii=False, indent=2)
                if self.debug:
                    print(f"创建新的动态近义词词典文件")
        except Exception as e:
            if self.debug:
                print(f"加载动态近义词词典失败: {e}")
    
    def _save_dynamic_dict(self):
        """
        保存动态近义词词典
        """
        try:
            # 获取动态添加的近义词（即不在静态词典中的部分）
            # 先加载静态词典
            with open(self.static_dict_path, 'r', encoding='utf-8') as f:
                static_synonyms = json.load(f)
            
            # 提取动态添加的近义词
            dynamic_synonyms = {}
            for word, syns in self.synonyms.items():
                if word not in static_synonyms:
                    dynamic_synonyms[word] = syns
                else:
                    # 如果是静态词，但近义词被修改了，也保存到动态词典
                    static_syns = set(static_synonyms[word])
                    current_syns = set(syns)
                    if current_syns != static_syns:
                        dynamic_synonyms[word] = syns
            
            with open(self.dynamic_dict_path, 'w', encoding='utf-8') as f:
                json.dump(dynamic_synonyms, f, ensure_ascii=False, indent=2)
            if self.debug:
                print(f"成功保存动态近义词词典，包含 {len(dynamic_synonyms)} 个词条")
        except Exception as e:
            if self.debug:
                print(f"保存动态近义词词典失败: {e}")
    
    def add_synonym(self, word: str, synonyms: List[str]):
        """
        添加近义词
        
        Args:
            word: 目标词
            synonyms: 近义词列表
        """
        if word in self.synonyms:
            # 合并近义词，去重
            existing_synonyms = set(self.synonyms[word])
            existing_synonyms.update(synonyms)
            self.synonyms[word] = list(existing_synonyms)
        else:
            self.synonyms[word] = synonyms
        
        # 保存到动态词典
        self._save_dynamic_dict()
    
    def remove_synonym(self, word: str, synonym: str):
        """
        删除某个词的特定近义词
        
        Args:
            word: 目标词
            synonym: 要删除的近义词
        """
        if word in self.synonyms:
            if synonym in self.synonyms[word]:
                self.synonyms[word].remove(synonym)
                # 如果该词没有近义词了，删除该词
                if not self.synonyms[word]:
                    del self.synonyms[word]
                # 保存到动态词典
                self._save_dynamic_dict()
                return True
        return False
    
    def remove_word(self, word: str):
        """
        删除整个词条
        
        Args:
            word: 要删除的词
        """
        if word in self.synonyms:
            del self.synonyms[word]
            # 保存到动态词典
            self._save_dynamic_dict()
            return True
        return False
    
    def get_synonyms(self, word: str) -> List[str]:
        """
        获取某个词的近义词
        
        Args:
            word: 目标词
            
        Returns:
            近义词列表
        """
        return self.synonyms.get(word, [])
    
    def expand_with_vector_similarity(self, word: str, topn: int = 5) -> List[str]:
        """
        基于词向量相似度扩展近义词
        
        Args:
            word: 目标词
            topn: 返回的近义词数量
            
        Returns:
            基于相似度的近义词列表
        """
        if not self.vector_model:
            if self.debug:
                print("词向量模型未初始化，无法基于向量相似度扩展近义词")
            return []
        
        try:
            return self.vector_model.get_similar_words(word, topn=topn)
        except Exception as e:
            if self.debug:
                print(f"基于词向量扩展近义词失败: {e}")
            return []
    
    def get_expanded_synonyms(self, word: str, use_vector: bool = True, vector_topn: int = 3) -> List[str]:
        """
        获取扩展后的近义词（结合静态词典和词向量相似度）
        
        Args:
            word: 目标词
            use_vector: 是否使用词向量相似度扩展
            vector_topn: 词向量扩展的数量
            
        Returns:
            扩展后的近义词列表
        """
        synonyms = set(self.get_synonyms(word))
        
        # 如果使用词向量扩展
        if use_vector:
            vector_synonyms = self.expand_with_vector_similarity(word, topn=vector_topn)
            synonyms.update(vector_synonyms)
        
        # 去重并返回
        return list(synonyms)
    
    def batch_add_synonyms(self, synonym_pairs: Dict[str, List[str]]):
        """
        批量添加近义词
        
        Args:
            synonym_pairs: 近义词对字典，格式 {word: [synonym1, synonym2, ...]}
        """
        for word, synonyms in synonym_pairs.items():
            self.add_synonym(word, synonyms)
    
    def get_all_words(self) -> List[str]:
        """
        获取所有词条
        
        Returns:
            所有词条列表
        """
        return list(self.synonyms.keys())
    
    def clear_dynamic_dict(self):
        """
        清空动态近义词词典
        """
        # 重新加载静态词典
        self.synonyms.clear()
        self._load_static_dict()
        # 清空动态词典文件
        with open(self.dynamic_dict_path, 'w', encoding='utf-8') as f:
            json.dump({}, f, ensure_ascii=False, indent=2)
        if self.debug:
            print("已清空动态近义词词典")
    
    def set_vector_model(self, vector_model):
        """
        设置词向量模型
        
        Args:
            vector_model: 预训练词向量模型
        """
        self.vector_model = vector_model
        if self.debug:
            print("词向量模型已设置")
