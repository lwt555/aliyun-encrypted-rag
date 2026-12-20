#!/usr/bin/env python3
"""
生成查询向量并保存到数据盘
"""
import os
import sys
import json
import numpy as np
from tqdm import tqdm

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)

from tests.integration_tests import NQDataLoader
from encrypted_retrieval.sentence_transformers_embedding import generate_embeddings

def main():
    # 使用项目相对路径
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    data_dir = os.path.join(project_root, 'nq')
    output_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'temp_query_vectors')
    os.makedirs(output_dir, exist_ok=True)
    
    loader = NQDataLoader(data_dir)
    
    for dataset_name in ['60k', '120k', '180k', '240k', '300k']:
        queries_path = os.path.join(data_dir, f'queries_{dataset_name}.json')
        if not os.path.exists(queries_path):
            print(f"跳过 {dataset_name}: 文件不存在")
            continue
        
        with open(queries_path, 'r', encoding='utf-8') as f:
            queries = json.load(f)
        print(f"\n处理 {dataset_name}: {len(queries)} 个查询")
        
        query_texts = [q.get('text', '') for q in queries]
        vectors_list = []
        
        batch_size = 32
        for i in tqdm(range(0, len(query_texts), batch_size), desc=f"生成{dataset_name}查询向量"):
            batch = query_texts[i:i+batch_size]
            batch_vecs = generate_embeddings(batch, return_dense=True)
            vectors_list.extend(batch_vecs)
        
        qvecs = np.array([v['dense'] for v in vectors_list])
        
        output_file = os.path.join(output_dir, f'query_vectors_{dataset_name}.npy')
        np.save(output_file, qvecs)
        print(f"✅ 已保存 {dataset_name} 查询向量到: {output_file}, shape: {qvecs.shape}")

if __name__ == '__main__':
    main()
