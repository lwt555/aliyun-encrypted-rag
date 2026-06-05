#!/usr/bin/env python3
"""
词向量工具
提供Word2Vec模型加载和使用功能
"""

from typing import Dict, List, Optional, Tuple
import numpy as np


def load_word2vec_model(model_path: str = None) -> Optional[object]:
    """
    加载预训练的Word2Vec模型
    
    Args:
        model_path: Word2Vec模型路径
        
    Returns:
        Optional[object]: 加载的Word2Vec模型，如果加载失败返回None
    """
    if not model_path:
        print("未提供Word2Vec模型路径")
        return None
    
    try:
        from gensim.models import KeyedVectors
        # 加载模型
        model = KeyedVectors.load_word2vec_format(model_path, binary=True)
        print(f"成功加载Word2Vec模型: {model_path}")
        print(f"模型包含 {len(model.key_to_index)} 个词语")
        return model
    except ImportError:
        print("未安装gensim库，请先安装: pip install gensim")
        return None
    except Exception as e:
        print(f"加载Word2Vec模型失败: {e}")
        return None


def get_word_vector(word: str, model: object, default_vector: np.ndarray = None) -> Optional[np.ndarray]:
    """
    获取词语的向量表示
    
    Args:
        word: 要获取向量的词语
        model: Word2Vec模型
        default_vector: 如果词语不在模型中，返回的默认向量
        
    Returns:
        Optional[np.ndarray]: 词语的向量表示，如果获取失败返回默认向量或None
    """
    if not model:
        return default_vector
    
    try:
        return model[word]
    except KeyError:
        return default_vector
    except Exception as e:
        print(f"获取词语向量失败: {e}")
        return default_vector


def get_similar_words(word: str, model: object, topn: int = 10) -> List[Tuple[str, float]]:
    """
    获取与目标词语相似的词语
    
    Args:
        word: 目标词语
        model: Word2Vec模型
        topn: 返回相似词语的数量
        
    Returns:
        List[Tuple[str, float]]: 相似词语列表，每个元素是(词语, 相似度)
    """
    if not model:
        return []
    
    try:
        return model.most_similar(word, topn=topn)
    except KeyError:
        return []
    except Exception as e:
        print(f"获取相似词语失败: {e}")
        return []


def calculate_word_similarity(word1: str, word2: str, model: object) -> float:
    """
    计算两个词语的相似度
    
    Args:
        word1: 第一个词语
        word2: 第二个词语
        model: Word2Vec模型
        
    Returns:
        float: 两个词语的相似度，范围[-1, 1]
    """
    if not model:
        return 0.0
    
    try:
        return model.similarity(word1, word2)
    except KeyError:
        return 0.0
    except Exception as e:
        print(f"计算词语相似度失败: {e}")
        return 0.0
