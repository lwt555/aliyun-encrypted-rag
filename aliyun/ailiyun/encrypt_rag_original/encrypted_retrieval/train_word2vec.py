#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
训练一个小型的Word2Vec模型，用于测试关键词提取器的词向量功能
"""

from gensim.models import Word2Vec
from jieba import cut
import os

# 准备中文语料库（使用简单的示例文本）
corpus_texts = [
    "加密技术在云计算中的应用越来越广泛，特别是在数据安全和隐私保护方面。",
    "人工智能技术的发展，尤其是大模型的出现，正在改变我们的生活方式。",
    "区块链技术具有去中心化、不可篡改等特点，被广泛应用于金融、供应链等领域。",
    "大数据分析可以帮助企业更好地了解客户需求，优化产品设计和营销策略。",
    "网络安全是当今数字化时代面临的重要挑战，需要不断更新安全防护措施。",
    "云计算提供了灵活的资源分配和高效的计算能力，受到企业的广泛青睐。",
    "机器学习算法可以从大量数据中学习规律，用于预测和决策支持。",
    "自然语言处理技术使计算机能够理解和生成人类语言，应用于聊天机器人、翻译等领域。",
    "数据挖掘是从大量数据中提取有用信息的过程，有助于发现隐藏的模式和关系。",
    "物联网技术将各种设备连接到互联网，实现智能感知和远程控制。"
]

# 分词处理
corpus = [list(cut(text)) for text in corpus_texts]
print(f"分词完成，语料库大小: {len(corpus)} 个文档")

# 训练Word2Vec模型
print("开始训练Word2Vec模型...")
model = Word2Vec(
    sentences=corpus,
    vector_size=100,      # 向量维度
    window=5,             # 窗口大小
    min_count=1,          # 最小词频
    workers=4,            # 线程数
    epochs=100            # 迭代次数
)

# 保存模型
model_path = 'models/word2vec.model'
os.makedirs(os.path.dirname(model_path), exist_ok=True)
model.save(model_path)
print(f"模型训练完成，保存到: {model_path}")
print(f"词汇表大小: {len(model.wv.key_to_index)} 个词")
print(f"词向量维度: {model.wv.vector_size}")

# 测试模型
print("\n测试模型相似度:")
test_words = ['加密', '云计算', '人工智能', '安全']
for word in test_words:
    if word in model.wv:
        similar_words = model.wv.most_similar(word, topn=3)
        print(f"'{word}' 的相似词: {[(w, round(s, 3)) for w, s in similar_words]}")
    else:
        print(f"'{word}' 不在词汇表中")

print("\n模型训练和测试完成！")
