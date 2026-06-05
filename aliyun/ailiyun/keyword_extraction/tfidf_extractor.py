#!/usr/bin/env python3
"""
TF-IDF关键词提取器
基于词频-逆文档频率的关键词提取方法
"""

from typing import List, Tuple, Optional, Dict
from sklearn.feature_extraction.text import TfidfVectorizer
from .base_extractor import BaseKeywordExtractor
from .utils.tokenization import tokenize_text
from .utils.stopwords import filter_stopwords


class TFIDFExtractor(BaseKeywordExtractor):
    """
    TF-IDF关键词提取器
    使用词频-逆文档频率算法提取文本关键词，并支持近义词扩展
    """
    
    # 类级别的模型缓存，格式: {config_key: vectorizer_instance}
    _vectorizer_cache = {}
    
    def __init__(self, corpus: Optional[List[str]] = None, use_synonyms: bool = True, **kwargs):
        """
        初始化TF-IDF关键词提取器
        
        Args:
            corpus: 用于训练TF-IDF模型的语料库
            use_synonyms: 是否使用近义词扩展，默认True
            kwargs: 配置参数
        """
        super().__init__(**kwargs)
        self.corpus = corpus or []
        self.vectorizer = None
        self.use_synonyms = use_synonyms
        # 内置近义词词典
        self.synonym_dict = {
            '人工智能': ['AI', '智能', '智能系统', '机器学习', '深度学习'],
            '机器学习': ['ML', '学习算法', '数据学习', '人工智能'],
            '深度学习': ['DL', '深度神经网络', '神经网络', '机器学习'],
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
            '可视化': ['视觉化', '图形化', '可视化展示'],
            '加密': ['加密技术', '加密算法', '数据加密', '信息加密'],
            '安全': ['信息安全', '网络安全', '数据安全', '安全防护'],
            '云计算': ['云服务', '云平台', '云存储'],
            '区块链': ['分布式账本', '区块链技术'],
            '大数据': ['海量数据', '大数据分析'],
            '网络': ['互联网', '网络技术', '网络服务'],
            '应用': ['应用场景', '实际应用', '行业应用'],
            '开发': ['开发设计', '开发过程', '开发团队'],
            '测试': ['测试过程', '测试用例', '测试结果'],
            '维护': ['维护过程', '维护工作', '系统维护'],
            '优化': ['优化过程', '优化方案', '性能优化'],
            '部署': ['部署过程', '部署方案', '系统部署']
        }
        self._initialize_vectorizer()
    
    def _get_config_key(self):
        """
        生成基于配置的唯一键，用于缓存和查找向量器
        
        Returns:
            int: 配置的哈希值
        """
        # 确定配置参数
        max_features = 5000
        ngram_range = (1, 2)
        min_df = 1 if self.corpus and len(self.corpus) > 1 else 0.0
        max_df = 0.95 if self.corpus and len(self.corpus) > 1 else 1.0
        
        # 生成唯一哈希键
        return hash((
            tuple(self.corpus),
            max_features,
            ngram_range,
            min_df,
            max_df
        ))
    
    @classmethod
    def clear_cache(cls):
        """
        清空类级别的模型缓存
        """
        cls._vectorizer_cache.clear()
        print("TF-IDF向量器缓存已清空")
    
    def _initialize_vectorizer(self):
        """
        初始化TF-IDF向量器，优先使用缓存
        """
        try:
            # 生成配置键
            config_key = self._get_config_key()
            
            # 检查缓存中是否已有相同配置的向量器
            if config_key in TFIDFExtractor._vectorizer_cache:
                self.vectorizer = TFIDFExtractor._vectorizer_cache[config_key]
                return
            
            # 对于单文档情况，调整参数
            if not self.corpus or len(self.corpus) == 1:
                vectorizer = TfidfVectorizer(
                    tokenizer=tokenize_text,
                    token_pattern=None,  # 显式设置，避免警告
                    stop_words=None,  # 我们自己处理停用词
                    max_features=5000,
                    ngram_range=(1, 2),  # 支持1-gram和2-gram
                    min_df=0.0,
                    max_df=1.0
                )
            else:
                vectorizer = TfidfVectorizer(
                    tokenizer=tokenize_text,
                    token_pattern=None,  # 显式设置，避免警告
                    stop_words=None,  # 我们自己处理停用词
                    max_features=5000,
                    ngram_range=(1, 2),  # 支持1-gram和2-gram
                    min_df=1,
                    max_df=0.95
                )
            
            # 如果有语料库，预先拟合
            if self.corpus:
                vectorizer.fit(self.corpus)
            
            # 缓存新初始化的向量器
            TFIDFExtractor._vectorizer_cache[config_key] = vectorizer
            self.vectorizer = vectorizer
        except Exception as e:
            print(f"初始化TF-IDF向量器失败: {e}")
            self.vectorizer = None
    
    def extract_keywords(self, text: str, max_keywords: int = 10) -> List[Tuple[str, float]]:
        """
        使用TF-IDF算法提取关键词
        
        Args:
            text: 要提取关键词的文本
            max_keywords: 最大返回关键词数量
            
        Returns:
            List[Tuple[str, float]]: 关键词列表，每个元素是(关键词, 权重)
        """
        if not text or not isinstance(text, str):
            return []
        
        try:
            # 处理单文档情况 - 创建临时向量器，避免修改共享向量器
            if not self.corpus:
                # 为单文档创建临时向量器
                temp_vectorizer = TfidfVectorizer(
                    tokenizer=tokenize_text,
                    token_pattern=None,
                    stop_words=None,
                    max_features=5000,
                    ngram_range=(1, 2),
                    min_df=0.0,
                    max_df=1.0
                )
                # 拟合当前文本
                X = temp_vectorizer.fit_transform([text])
                # 获取特征词和权重
                feature_names = temp_vectorizer.get_feature_names_out()
                scores = X.toarray()[0]
            else:
                # 使用预训练的向量器
                if not self.vectorizer:
                    return []
                # 转换文本为TF-IDF向量
                X = self.vectorizer.transform([text])
                # 获取特征词和权重
                feature_names = self.vectorizer.get_feature_names_out()
                scores = X.toarray()[0]
            
            # 按权重排序
            ranked = sorted(
                ((scores[i], feature_names[i]) for i in range(len(feature_names)) if scores[i] > 0),
                reverse=True
            )
            
            # 过滤掉停用词和短词
            keyword_pairs = []
            for score, word in ranked:
                if word.strip() and len(word) > 1:
                    keyword_pairs.append((word, score))
                    if len(keyword_pairs) >= max_keywords:
                        break
            
            return keyword_pairs
        except Exception as e:
            print(f"TF-IDF提取关键词失败: {e}")
            return []
    
    def update_corpus(self, corpus: List[str]):
        """
        更新语料库并重新拟合模型
        
        Args:
            corpus: 新的语料库
        """
        self.corpus = corpus
        self._initialize_vectorizer()
