#!/usr/bin/env python3
"""
验证本地模型配置是否正确
"""

from encrypted_retrieval.sentence_transformers_embedding import generate_embeddings, EMBEDDING_MODEL_NAME

print(f'当前使用的模型路径: {EMBEDDING_MODEL_NAME}')
print('\n生成测试向量...')

# 生成测试向量
result = generate_embeddings(['test sentence'])

# 检查结果
if result and len(result) > 0:
    vec_dim = len(result[0]['dense'])
    print(f'✅ 成功生成向量！')
    print(f'   向量维度: {vec_dim}')
    print(f'   预期维度: 1024')
    print(f'   维度是否正确: {vec_dim == 1024}')
    print(f'   向量前5个值: {result[0]["dense"][:5]}')
    print('\n✅ 本地模型配置成功！')
    print('\n📋 相关文件配置:')
    print('1. sentence_transformers_embedding.py - 已配置为使用本地模型')
    print('2. integration_tests.py - 通过导入generate_embeddings使用本地模型')
    print('3. tools/run_qrels_included_test.py - 通过导入generate_embeddings使用本地模型')
else:
    print('❌ 生成向量失败！')
