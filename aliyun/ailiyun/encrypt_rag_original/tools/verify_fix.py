#!/usr/bin/env python3
"""
验证修复后的cluster_id对齐和映射成功率
"""
import os
import json
import sys
import numpy as np
import logging

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(ROOT, 'test_reports', 'test_logs', 'verify_fix.log'), encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

DATA_DIR = os.path.join(os.path.dirname(ROOT), 'datasets', 'nq')


def verify_fix():
    """验证修复效果"""
    logger.info("=" * 80)
    logger.info("验证: 修复后的cluster_id对齐和映射成功率")
    logger.info("=" * 80)
    
    # 加载语料库
    corpus_json = os.path.join(DATA_DIR, 'corpus.json')
    with open(corpus_json, 'r', encoding='utf-8') as f:
        corpus_data = json.load(f)
    
    # 采样前100个文档
    sample_size = 100
    corpus_sample = corpus_data[:sample_size]
    logger.info(f"采样文档数: {len(corpus_sample)}")
    
    # 生成向量
    try:
        from encrypted_retrieval.aliyun_text_embedding_v4 import generate_embeddings
    except Exception as e:
        logger.error(f"无法导入embedding模块: {e}")
        return None
    
    doc_texts = [doc.get('text', doc.get('content', '')) for doc in corpus_sample]
    chunk_ids = [doc['_id'] for doc in corpus_sample]
    
    logger.info("生成embeddings...")
    vectors_list = []
    batch_size = 10
    for i in range(0, len(doc_texts), batch_size):
        batch = doc_texts[i:i+batch_size]
        batch_vectors = generate_embeddings(batch, return_dense=True)
        vectors_list.extend(batch_vectors)
    
    test_vectors = np.array([v['dense'] for v in vectors_list])
    
    # 构建聚类
    from encrypted_retrieval.vector_cluster import VectorClusterManager
    cluster = VectorClusterManager(max_cluster_size=20, tree_depth=3, branching_factor=5)
    
    logger.info("开始聚类...")
    cluster.cluster_vectors(test_vectors)
    
    # 检查cluster_id_list
    if hasattr(cluster, 'cluster_id_list'):
        cluster_id_list = cluster.cluster_id_list
        unique_ids = len(set(cluster_id_list))
        logger.info(f"cluster_id_list长度: {len(cluster_id_list)}")
        logger.info(f"cluster_id_list唯一值数量: {unique_ids}")
        
        if unique_ids == len(cluster_id_list):
            logger.info(f"  ✓ cluster_id_list全部唯一")
        else:
            logger.warning(f"  ✗ cluster_id_list存在重复！")
            return None
    else:
        logger.error("cluster_id_list不存在！")
        return None
    
    # 构建索引
    text_info_list = [{'content': t} for t in doc_texts]
    cluster.build_index(chunk_ids, text_info_list)
    
    # 构建hierarchical_tree
    clusters_map = {}
    if cluster.index_data:
        for entry in cluster.index_data:
            cid = int(entry.get('cluster_id'))
            encrypted_id = entry.get('encrypted_content_id')
            vec_idx = entry.get('vector_index')
            content = text_info_list[vec_idx].get('content', '') if vec_idx is not None and vec_idx < len(text_info_list) else ''
            clusters_map.setdefault(cid, []).append({'chunk_id': encrypted_id, 'content': content})
    
    hierarchical_tree = {
        'tree': cluster.hierarchical_tree,
        'centroids': cluster.cluster_centers,
        'cluster_ids': cluster_id_list,
        'index_data': cluster.index_data,
        'clusters': clusters_map
    }
    
    logger.info(f"\nhierarchical_tree键: {list(hierarchical_tree.keys())}")
    logger.info(f"  centroids长度: {len(hierarchical_tree['centroids'])}")
    logger.info(f"  cluster_ids长度: {len(hierarchical_tree['cluster_ids'])}")
    logger.info(f"  clusters键数量: {len(hierarchical_tree['clusters'])}")
    
    # 测试映射成功率
    logger.info(f"\n测试映射成功率:")
    
    # 模拟一些文档的cluster_id
    test_mappings = []
    for i in range(min(20, len(cluster.index_data))):
        entry = cluster.index_data[i]
        doc_id = entry.get('encrypted_content_id')
        cluster_id = int(entry.get('cluster_id'))
        
        # 检查该cluster_id是否在clusters_map中
        if cluster_id in clusters_map:
            cluster_members = clusters_map[cluster_id]
            member_ids = [m['chunk_id'] for m in cluster_members]
            
            # 检查doc_id是否在簇成员中
            is_found = doc_id in member_ids
            test_mappings.append({
                'doc_id': doc_id,
                'cluster_id': cluster_id,
                'is_found': is_found,
                'cluster_size': len(cluster_members)
            })
        else:
            logger.warning(f"cluster_id {cluster_id} 不在clusters_map中")
    
    # 计算映射成功率
    found_count = sum(1 for m in test_mappings if m['is_found'])
    total_count = len(test_mappings)
    success_rate = found_count / total_count * 100 if total_count > 0 else 0
    
    logger.info(f"  测试映射数: {total_count}")
    logger.info(f"  找到映射数: {found_count}")
    logger.info(f"  映射成功率: {success_rate:.2f}%")
    
    # 按簇统计
    cluster_stats = {}
    for m in test_mappings:
        cid = m['cluster_id']
        if cid not in cluster_stats:
            cluster_stats[cid] = {'total': 0, 'found': 0}
        cluster_stats[cid]['total'] += 1
        if m['is_found']:
            cluster_stats[cid]['found'] += 1
    
    logger.info(f"\n按簇统计:")
    for cid, stats in sorted(cluster_stats.items()):
        rate = stats['found'] / stats['total'] * 100 if stats['total'] > 0 else 0
        logger.info(f"  cluster {cid}: {stats['found']}/{stats['total']} ({rate:.1f}%)")
    
    # 测试检索
    logger.info(f"\n测试检索:")
    from encrypted_retrieval.secure_retriever import EnhancedSecureRetriever
    
    retriever = EnhancedSecureRetriever(
        hierarchical_cluster_tree=hierarchical_tree,
        weak_encryptor=None,
        aes_encryptor=None,
        client_reranker=None,
        cache_size=100,
        enable_async=False
    )
    
    # 使用第一个文档的向量作为查询
    query_vector = test_vectors[0]
    
    # 测试粗筛
    top_clusters = retriever.coarse_search_tree(query_vector, top_k=5)
    logger.info(f"  粗筛返回簇数: {len(top_clusters)}")
    
    if len(top_clusters) == 0:
        logger.warning(f"  ✗ 粗筛返回空列表！")
        
        # 手动检查
        centroids = hierarchical_tree.get('centroids', [])
        cluster_ids = hierarchical_tree.get('cluster_ids', [])
        
        logger.info(f"  centroids长度: {len(centroids)}")
        logger.info(f"  cluster_ids长度: {len(cluster_ids)}")
        
        if len(centroids) > 0:
            logger.info(f"  第一个centroid类型: {type(centroids[0])}")
            logger.info(f"  第一个centroid形状: {centroids[0].shape if hasattr(centroids[0], 'shape') else 'N/A'}")
        
        if len(cluster_ids) > 0:
            logger.info(f"  第一个cluster_id: {cluster_ids[0]}")
            logger.info(f"  第一个cluster_id类型: {type(cluster_ids[0])}")
    else:
        logger.info(f"  ✓ 粗筛返回了 {len(top_clusters)} 个簇")
        for i, (cid, sim) in enumerate(top_clusters):
            logger.info(f"    {i+1}. cluster_id={cid}, similarity={sim:.4f}")
    
    # 测试_get_cluster_data
    if len(top_clusters) > 0:
        test_cluster_id = top_clusters[0][0]
        cluster_data = retriever._get_cluster_data(test_cluster_id)
        if cluster_data:
            logger.info(f"  ✓ 成功获取cluster {test_cluster_id}的数据")
            logger.info(f"    cluster_data keys: {list(cluster_data.keys())}")
            
            # 检查chunks
            if 'chunks' in cluster_data:
                chunks = cluster_data['chunks']
                logger.info(f"    chunks数量: {len(chunks)}")
                if len(chunks) > 0:
                    logger.info(f"    第一个chunk_id: {chunks[0].get('chunk_id', 'N/A')}")
        else:
            logger.warning(f"  ✗ 无法获取cluster {test_cluster_id}的数据")
    
    # 保存结果
    result = {
        'cluster_id_list_unique': unique_ids == len(cluster_id_list),
        'cluster_id_list_length': len(cluster_id_list),
        'mapping_success_rate': success_rate,
        'test_mappings_total': total_count,
        'test_mappings_found': found_count,
        'coarse_search_result_count': len(top_clusters),
        'cluster_stats': cluster_stats
    }
    
    report_file = os.path.join(ROOT, 'test_reports', 'test_logs', 'verify_fix_result.json')
    with open(report_file, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    
    logger.info(f"\n验证结果已保存到: {report_file}")
    
    return result


if __name__ == '__main__':
    try:
        result = verify_fix()
        logger.info("\n验证完成")
        
        if result:
            logger.info(f"\n结果摘要:")
            logger.info(f"  cluster_id_list唯一: {result['cluster_id_list_unique']}")
            logger.info(f"  映射成功率: {result['mapping_success_rate']:.2f}%")
            logger.info(f"  粗筛结果数: {result['coarse_search_result_count']}")
            
            if result['mapping_success_rate'] > 90:
                logger.info(f"\n✓ 修复成功！映射成功率 > 90%")
            elif result['mapping_success_rate'] > 50:
                logger.info(f"\n⚠ 部分修复，映射成功率 50-90%")
            else:
                logger.warning(f"\n✗ 修复失败，映射成功率 < 50%")
    except Exception as e:
        logger.error(f"验证失败: {e}", exc_info=True)
        sys.exit(1)
