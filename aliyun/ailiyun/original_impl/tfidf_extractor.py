import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Tuple, Dict
import jieba
import os
import json

class TFIDFExtractor:
    """
    TF-IDF关键词提取器，支持近义词匹配
    """
    
    def __init__(self, use_synonyms=True):
        """
        初始化TF-IDF提取器
        
        Args:
            use_synonyms: 是否使用近义词匹配
        """
        self.tfidf_vectorizer = TfidfVectorizer(
            tokenizer=self._tokenize,
            stop_words=None,  # 移除stop_words参数，改为在分词后手动过滤
            max_df=0.8,
            min_df=1,
            ngram_range=(1, 2),
            max_features=5000
        )
        self.stop_words = self._load_stopwords()
        
        self.use_synonyms = use_synonyms
        self.synonym_dict = self._load_synonyms()
        self.vocabulary = None
        self.tfidf_matrix = None
        self.documents = []
        
    def _tokenize(self, text: str) -> List[str]:
        """
        中文分词，去除标点和特殊字符，并过滤停用词
        
        Args:
            text: 中文文本
            
        Returns:
            分词后的词列表
        """
        import unicodedata
        import jieba

        # 移除标点符号和特殊字符（支持 Unicode），将这些字符替换为空格
        text = ''.join(
            ch if not (ch.isspace() or unicodedata.category(ch).startswith(('P', 'S'))) else ' '
            for ch in text
        )
        text = ' '.join(text.split()).strip()
        
        # 分词
        words = list(jieba.cut(text))
        
        # 移除空格、空字符串、单字符词和停用词
        filtered_words = []
        for word in words:
            word = word.strip()
            if word and len(word) > 1 and word not in self.stop_words:
                filtered_words.append(word)
        
        return filtered_words
    
    def _load_stopwords(self) -> List[str]:
        """
        加载停用词
        
        Returns:
            停用词列表
        """
        stopwords = [
            '的', '了', '和', '是', '就', '都', '而', '及', '与', '到', '在', '从',
            '向', '对', '对于', '关于', '之', '以', '为', '被', '由', '让', '把',
            '通过', '经过', '因为', '所以', '虽然', '但是', '如果', '那么', '然而',
            '否则', '不过', '此外', '另外', '同时', '还有', '而且', '或者', '以及',
            '这里', '那里', '这些', '那些', '这个', '那个', '它们', '他们', '我们',
            '你们', '自己', '本身', '只有', '只要', '没有', '不', '没', '无', '非',
            '能够', '可以', '应该', '应当', '必须', '需要', '可能', '也许', '大概',
            '大约', '几乎', '差不多', '好像', '似乎', '显得', '觉得', '认为', '以为',
            '知道', '了解', '明白', '清楚', '看到', '听到', '说到', '做到', '得到',
            '出现', '发生', '产生', '变成', '成为', '作为', '当作', '属于', '归',
            '包括', '包含', '有', '存在', '位于', '处于', '在于', '基于', '根据',
            '按照', '依照', '遵照', '遵循', '依据', '依赖', '依靠', '凭借', '借助',
            '利用', '使用', '采用', '运用', '应用', '通过', '经过', '经历', '体验',
            '感受', '感觉', '觉得', '认为', '以为', '知道', '了解', '明白', '清楚',
            '认识', '理解', '懂得', '掌握', '学会', '明白', '清楚', '了解', '知道',
            '认识', '理解', '懂得', '掌握', '学会', '明白', '清楚', '了解', '知道',
            '认识', '理解', '懂得', '掌握', '学会'
        ]
        return stopwords
    
    def _load_synonyms(self) -> Dict[str, List[str]]:
        """
        加载近义词词典
        
        Returns:
            近义词词典，格式：{原词: [近义词1, 近义词2, ...]}
        """
        # 简单的近义词词典，实际应用中可以替换为更复杂的词典
        synonyms = {
            '人工智能': ['AI', '智能', '智能系统', '机器学习'],
            '机器学习': ['ML', '学习算法', '数据学习'],
            '深度学习': ['DL', '深度神经网络', '神经网络'],
            '数据': ['资料', '信息', '数据资料'],
            '算法': ['计算方法', '数学算法'],
            '模型': ['模式', '架构', '框架'],
            '训练': ['学习', '培养', '练习'],
            '测试': ['检验', '验证', '测评'],
            '结果': ['成果', '效果', '结论'],
            '应用': ['使用', '运用', '应用场景'],
            '技术': ['科技', '技艺', '技能'],
            '系统': ['体系', '系统架构'],
            '开发': ['研发', '开发设计', '创造'],
            '设计': ['规划', '设计方案', '构思'],
            '实现': ['完成', '达到', '实现目标'],
            '优化': ['改进', '优化方案', '提升'],
            '性能': ['表现', '性能指标', '效率'],
            '效率': ['速率', '效果', '效能'],
            '准确性': ['精确性', '正确性', '准确率'],
            '精度': ['精确程度', '精细度'],
            '创新': ['革新', '创新思维', '创新能力'],
            '研究': ['探究', '研究分析', '调研'],
            '分析': ['解析', '分析研究', '剖析'],
            '评估': ['评价', '评估分析', '估算'],
            '预测': ['预估', '预测分析', '预报'],
            '决策': ['决定', '决策分析', '抉择'],
            '可视化': ['视觉化', '图形化', '可视化展示']
        }
        return synonyms
    
    def add_synonym(self, word: str, synonyms: List[str]) -> None:
        """
        添加近义词
        
        Args:
            word: 原词
            synonyms: 近义词列表
        """
        if word in self.synonym_dict:
            self.synonym_dict[word].extend(synonyms)
            self.synonym_dict[word] = list(set(self.synonym_dict[word]))
        else:
            self.synonym_dict[word] = synonyms
    
    def fit(self, documents: List[str]) -> 'TFIDFExtractor':
        """
        拟合TF-IDF模型
        
        Args:
            documents: 文档列表
            
        Returns:
            拟合后的提取器
        """
        self.documents = documents
        self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(documents)
        self.vocabulary = self.tfidf_vectorizer.vocabulary_
        return self
    
    def transform(self, documents: List[str]) -> np.ndarray:
        """
        将文档转换为TF-IDF向量
        
        Args:
            documents: 文档列表
            
        Returns:
            TF-IDF向量矩阵
        """
        return self.tfidf_vectorizer.transform(documents).toarray()
    
    def fit_transform(self, documents: List[str]) -> np.ndarray:
        """
        拟合并转换文档
        
        Args:
            documents: 文档列表
            
        Returns:
            TF-IDF向量矩阵
        """
        return self.fit(documents).transform(documents)
    
    def extract_keywords(self, text: str, max_keywords: int = 10) -> List[Tuple[str, float]]:
        """
        提取单篇文本的关键词
        
        Args:
            text: 要提取关键词的文本
            max_keywords: 返回的最大关键词数量
            
        Returns:
            关键词列表，格式：[(关键词1, 权重1), (关键词2, 权重2), ...]
        """
        import unicodedata

        # 预处理文本：移除标点和特殊字符（使用 Unicode 类别判断）
        cleaned_text = ''.join(
            ch if not (ch.isspace() or unicodedata.category(ch).startswith(('P', 'S'))) else ' '
            for ch in text
        )
        cleaned_text = ' '.join(cleaned_text.split()).strip()
        
        # 重新初始化向量器，确保使用最新的分词方法
        self.tfidf_vectorizer = TfidfVectorizer(
            tokenizer=self._tokenize,
            stop_words=None,  # 移除stop_words参数，改为在分词后手动过滤
            max_df=0.8,
            min_df=1,
            ngram_range=(1, 2),
            max_features=5000
        )
        self.stop_words = self._load_stopwords()
        
        # 拟合模型
        self.fit([cleaned_text])
        
        # 转换文本为TF-IDF向量
        tfidf_vector = self.tfidf_vectorizer.transform([cleaned_text]).toarray()[0]
        
        # 获取词和对应的权重
        word_weights = []
        for word, idx in self.vocabulary.items():
            weight = tfidf_vector[idx]
            if weight > 0:
                # 过滤掉包含标点和符号的关键词
                import unicodedata as _ud
                if not any(_ud.category(ch).startswith(('P', 'S')) for ch in word):
                    word_weights.append((word, weight))
        
        # 按权重排序
        word_weights.sort(key=lambda x: x[1], reverse=True)
        
        # 返回前max_keywords个关键词
        return word_weights[:max_keywords]
    
    def extract_keywords_with_synonyms(self, text: str, max_keywords: int = 10, expand_synonyms: bool = True) -> List[Tuple[str, float]]:
        """
        提取关键词并支持近义词扩展
        
        Args:
            text: 要提取关键词的文本
            max_keywords: 返回的最大关键词数量
            expand_synonyms: 是否扩展近义词
            
        Returns:
            关键词列表，包含原词和近义词
        """
        # 提取原始关键词
        keywords = self.extract_keywords(text, max_keywords)
        
        if not expand_synonyms or not self.use_synonyms:
            return keywords
        
        # 扩展近义词
        expanded_keywords = []
        seen_words = set()
        
        for keyword, weight in keywords:
            # 添加原词
            if keyword not in seen_words:
                expanded_keywords.append((keyword, weight))
                seen_words.add(keyword)
            
            # 添加近义词
            if keyword in self.synonym_dict:
                for synonym in self.synonym_dict[keyword]:
                    if synonym not in seen_words:
                        # 近义词权重略低于原词
                        expanded_keywords.append((synonym, weight * 0.8))
                        seen_words.add(synonym)
        
        # 按权重重新排序并返回
        expanded_keywords.sort(key=lambda x: x[1], reverse=True)
        return expanded_keywords[:max_keywords * 2]  # 返回更多关键词，因为包含了近义词
    
    def get_similar_words(self, word: str, top_n: int = 5) -> List[Tuple[str, float]]:
        """
        获取相似词
        
        Args:
            word: 目标词
            top_n: 返回的最大相似词数量
            
        Returns:
            相似词列表，格式：[(相似词1, 相似度1), (相似词2, 相似度2), ...]
        """
        if word not in self.vocabulary:
            return []
        
        # 获取词的索引
        word_idx = self.vocabulary[word]
        
        # 获取词向量
        if self.tfidf_matrix is None:
            return []
        
        # 计算与其他词的相似度
        word_vector = self.tfidf_matrix[:, word_idx].toarray().flatten()
        similarities = []
        
        for vocab_word, idx in self.vocabulary.items():
            if vocab_word == word:
                continue
            
            vocab_vector = self.tfidf_matrix[:, idx].toarray().flatten()
            similarity = cosine_similarity([word_vector], [vocab_vector])[0][0]
            similarities.append((vocab_word, similarity))
        
        # 按相似度排序并返回
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_n]
    
    def expand_query_with_synonyms(self, query: str) -> List[str]:
        """
        使用近义词扩展查询
        
        Args:
            query: 查询文本
            
        Returns:
            扩展后的查询列表
        """
        if not self.use_synonyms:
            return [query]
        
        # 分词
        words = self._tokenize(query)
        
        # 扩展近义词
        expanded_words = []
        for word in words:
            expanded_words.append(word)
            if word in self.synonym_dict:
                expanded_words.extend(self.synonym_dict[word])
        
        # 去重
        expanded_words = list(set(expanded_words))
        
        return expanded_words
    
    def save_vocabulary(self, file_path: str) -> None:
        """
        保存词汇表到文件
        
        Args:
            file_path: 保存路径
        """
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(self.vocabulary, f, ensure_ascii=False, indent=2)
    
    def load_vocabulary(self, file_path: str) -> 'TFIDFExtractor':
        """
        从文件加载词汇表
        
        Args:
            file_path: 加载路径
            
        Returns:
            加载后的提取器
        """
        with open(file_path, 'r', encoding='utf-8') as f:
            self.vocabulary = json.load(f)
        return self
