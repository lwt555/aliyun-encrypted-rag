#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
增大语料库的示例脚本

该脚本展示了如何收集和处理更大的语料库用于训练词向量模型
"""

import os
import re
import jieba
from gensim.models import Word2Vec


def load_local_corpus(directory='corpus'):
    """
    加载本地语料库文件
    
    Args:
        directory: 语料库目录
        
    Returns:
        分词后的语料库列表
    """
    corpus = []
    
    if not os.path.exists(directory):
        print(f"语料库目录 {directory} 不存在")
        return corpus
    
    # 遍历目录下所有文本文件
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith(('.txt', '.md', '.json', '.csv')):
                file_path = os.path.join(root, file)
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        content = f.read()
                        # 文本预处理
                        content = preprocess_text(content)
                        # 分词
                        words = list(jieba.cut(content))
                        if words:
                            corpus.append(words)
                            print(f"加载文件: {file_path}, 分词后词数: {len(words)}")
                except Exception as e:
                    print(f"处理文件 {file_path} 失败: {e}")
    
    print(f"\n本地语料库加载完成，共 {len(corpus)} 个文档")
    return corpus


def generate_synthetic_corpus(num_docs=100):
    """
    生成合成语料库
    
    Args:
        num_docs: 生成的文档数量
        
    Returns:
        分词后的语料库列表
    """
    corpus = []
    
    # 领域相关词汇
    domain_words = [
        '加密', '云计算', '人工智能', '安全', '技术', '数据', '算法', '模型',
        '训练', '测试', '系统', '开发', '设计', '性能', '效率', '准确性',
        '创新', '研究', '分析', '评估', '可视化', '经济', '市场', '投资',
        '风险', '医疗', '健康', '教育', '科技', '管理', '战略', '竞争',
        '优势', '机遇', '合作', '产业', '结构', '服务', '产品', '用户',
        '体验', '反馈', '优化', '成本', '效益', '运营', '合规', '文化',
        '团队', '绩效', '激励', '生态', '价值', '创造', '传递', '知识',
        '共享', '平台', '数字', '转型', '绿色', '可持续', '密码', '密钥',
        '对称', '非对称', '哈希', '签名', '证书', 'SSL', '区块链', '云计算',
        '审计', '防火墙', '入侵', '漏洞', '威胁', '权限', '认证', '授权',
        '日志', '监控', '告警', '备份', '恢复', '隔离', '虚拟化', '容器',
        '微服务', 'API', 'DevSecOps', '零信任', '量子'
    ]
    
    # 生成合成文档
    for i in range(num_docs):
        # 随机选择10-50个领域词汇组成文档
        import random
        doc_words = random.sample(domain_words, random.randint(10, 50))
        # 随机排序
        random.shuffle(doc_words)
        # 加入一些连接词
        connectors = ['是', '在', '和', '的', '为', '被', '由', '让', '把', '通过', '经过', '因为', '所以', '虽然', '但是', '如果', '那么']
        for j in range(len(doc_words)):
            if random.random() < 0.3:  # 30%的概率添加连接词
                doc_words.insert(j, random.choice(connectors))
        # 组合成文本
        text = ''.join(doc_words)
        # 分词
        corpus.append(list(jieba.cut(text)))
    
    print(f"生成合成语料库完成，共 {len(corpus)} 个文档")
    return corpus


def preprocess_text(text):
    """
    文本预处理
    
    Args:
        text: 原始文本
        
    Returns:
        预处理后的文本
    """
    # 移除HTML标签
    text = re.sub(r'<[^>]+>', '', text)
    # 移除特殊字符和数字
    text = re.sub(r'[0-9]+', '', text)
    text = re.sub(r'[^\u4e00-\u9fa5\s]', '', text)
    # 移除多余空格
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def train_larger_model(corpus, output_path='models/word2vec_large.model'):
    """
    使用更大的语料库训练词向量模型
    
    Args:
        corpus: 分词后的语料库
        output_path: 模型输出路径
        
    Returns:
        训练好的模型
    """
    print(f"开始训练模型，语料库大小: {len(corpus)} 个文档")
    
    # 训练Word2Vec模型
    model = Word2Vec(
        sentences=corpus,
        vector_size=200,      # 增大向量维度
        window=10,             # 增大窗口大小
        min_count=5,          # 增大最小词频
        workers=4,            # 线程数
        epochs=200            # 增加迭代次数
    )
    
    # 保存模型
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    model.save(output_path)
    print(f"模型训练完成，保存到: {output_path}")
    print(f"词汇表大小: {len(model.wv.key_to_index)} 个词")
    print(f"词向量维度: {model.wv.vector_size}")
    
    return model


def expand_corpus():
    """
    主函数：增大语料库并训练模型
    """
    print("=== 开始增大语料库 ===")
    
    # 1. 加载本地语料库
    local_corpus = load_local_corpus()
    
    # 2. 生成合成语料库
    synthetic_corpus = generate_synthetic_corpus(num_docs=500)
    
    # 3. 合并语料库
    combined_corpus = local_corpus + synthetic_corpus
    
    # 4. 去重处理
    # 转换为字符串列表以便去重
    unique_corpus_str = list(set([' '.join(doc) for doc in combined_corpus]))
    # 转换回分词列表
    unique_corpus = [doc.split() for doc in unique_corpus_str]
    
    print(f"合并后语料库大小: {len(unique_corpus)} 个文档")
    
    # 5. 训练模型
    if unique_corpus:
        train_larger_model(unique_corpus)
    else:
        print("语料库为空，无法训练模型")
    
    print("=== 语料库增大完成 ===")


if __name__ == "__main__":
    expand_corpus()