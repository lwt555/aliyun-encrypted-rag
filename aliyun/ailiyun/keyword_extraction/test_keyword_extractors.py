#!/usr/bin/env python3
"""
关键词提取器测试脚本
测试各种关键词提取方案的效果
"""

import time
import sys
import os

# 添加父目录到Python路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from keyword_extraction import extract_keywords, get_extractor

# 测试文本
TEST_TEXT = """北京智源研究院推出了第三代通用文本嵌入模型BGE-M3，该模型在多个基准测试中表现优异。
BGE-M3支持多语言文本嵌入，适用于各种下游任务，如文本检索、聚类和分类等。
该模型采用了先进的预训练技术，能够捕捉文本的深层语义信息。
向量加密技术是保护数据隐私的重要手段，正交矩阵加密方法能够保持向量的内积和范数不变，
支持在密态下进行相似度计算。这种加密方式在安全检索系统中得到广泛应用，
能够有效保护用户数据的隐私。"""

# 英文测试文本
ENGLISH_TEST_TEXT = """BGE-M3 is a powerful text embedding model that supports multiple languages and tasks.
It demonstrates excellent performance across various benchmark tests.
Vector encryption technology is an important means to protect data privacy.
Orthogonal matrix encryption methods can maintain the inner product and norm of vectors unchanged,
supporting similarity calculations in the encrypted state."""


def test_all_extractors():
    """
    测试所有关键词提取器
    """
    print("====================================")
    print("关键词提取器测试")
    print("====================================\n")
    
    extractor_types = ['traditional', 'bge_m3', 'tfidf', 'textrank', 'keybert']
    max_keywords = 10
    
    # 测试中文文本
    print("📝 测试中文文本:")
    print("原文: ", TEST_TEXT[:100], "...\n")
    
    for extractor_type in extractor_types:
        print(f"🔧 {extractor_type.upper()} 提取器:")
        try:
            start_time = time.time()
            keywords = extract_keywords(TEST_TEXT, extractor_type=extractor_type, max_keywords=max_keywords)
            end_time = time.time()
            
            print(f"   耗时: {end_time - start_time:.4f}秒")
            print(f"   关键词: {[(word, round(weight, 4)) for word, weight in keywords]}")
        except Exception as e:
            print(f"   ❌ 测试失败: {e}")
        print()
    
    # 测试英文文本
    print("📝 测试英文文本:")
    print("原文: ", ENGLISH_TEST_TEXT[:100], "...\n")
    
    for extractor_type in extractor_types:
        print(f"🔧 {extractor_type.upper()} 提取器:")
        try:
            start_time = time.time()
            keywords = extract_keywords(ENGLISH_TEST_TEXT, extractor_type=extractor_type, max_keywords=max_keywords)
            end_time = time.time()
            
            print(f"   耗时: {end_time - start_time:.4f}秒")
            print(f"   关键词: {[(word, round(weight, 4)) for word, weight in keywords]}")
        except Exception as e:
            print(f"   ❌ 测试失败: {e}")
        print()
    
    print("====================================")
    print("测试完成！")
    print("====================================")


def test_extractor_instance():
    """
    测试直接使用提取器实例
    """
    print("\n====================================")
    print("直接使用提取器实例测试")
    print("====================================\n")
    
    # 测试BGE-M3提取器
    print("🔧 BGEM3Extractor 实例测试:")
    try:
        from keyword_extraction import BGEM3Extractor
        extractor = BGEM3Extractor()
        keywords = extractor.extract_keywords(TEST_TEXT, max_keywords=5)
        print(f"   关键词: {[(word, round(weight, 4)) for word, weight in keywords]}")
    except Exception as e:
        print(f"   ❌ 测试失败: {e}")
    
    # 测试TF-IDF提取器
    print("\n🔧 TFIDFExtractor 实例测试:")
    try:
        from keyword_extraction import TFIDFExtractor
        extractor = TFIDFExtractor()
        keywords = extractor.extract_keywords(TEST_TEXT, max_keywords=5)
        print(f"   关键词: {[(word, round(weight, 4)) for word, weight in keywords]}")
    except Exception as e:
        print(f"   ❌ 测试失败: {e}")
    
    print("\n====================================")
    print("实例测试完成！")
    print("====================================")


if __name__ == "__main__":
    test_all_extractors()
    test_extractor_instance()
