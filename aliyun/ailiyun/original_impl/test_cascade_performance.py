#!/usr/bin/env python3
"""
二级级联检索性能对比测试

对比不同规模下的检索性能：
1. 线性搜索（基线）
2. 多线程并行搜索
3. 二级级联检索（推荐）
"""
import sys
import os
import numpy as np
import time

ROOT = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, ROOT)


def test_linear_search(
    he_manager,
    public_context_bytes,
    encrypted_centroids,
    encrypted_query_bytes,
    cluster_ids,
    top_k=30
):
    """测试线性搜索性能"""
    import tenseal as ts
    
    start_time = time.time()
    
    server_context = ts.context_from(public_context_bytes)
    server_qvec = ts.ckks_vector_from(server_context, encrypted_query_bytes)
    
    encrypted_scores = []
    for enc_center_bytes in encrypted_centroids:
        server_center = ts.ckks_vector_from(server_context, enc_center_bytes)
        enc_score = server_center.dot(server_qvec)
        encrypted_scores.append(enc_score.serialize())
    
    decrypted_scores = []
    for enc_score_bytes in encrypted_scores:
        score_cipher = ts.ckks_vector_from(he_manager.context, enc_score_bytes)
        decrypted_scores.append(score_cipher.decrypt()[0])
    
    similarities = list(zip(cluster_ids, decrypted_scores))
    similarities.sort(key=lambda x: x[1], reverse=True)
    top_clusters = similarities[:top_k]
    
    elapsed = time.time() - start_time
    return elapsed, len(encrypted_centroids)


def test_parallel_search(
    he_manager,
    public_context_bytes,
    encrypted_centroids,
    encrypted_query_bytes,
    cluster_ids,
    max_workers=8,
    top_k=30
):
    """测试多线程并行搜索性能"""
    from encrypted_retrieval.he_manager import HEEncryptionManager

    start_time = time.time()

    decrypted_scores = he_manager.compute_dot_products_batch(
        encrypted_query_bytes,
        encrypted_centroids,
        public_context_bytes,
        max_workers=max_workers
    )
    
    similarities = list(zip(cluster_ids, decrypted_scores))
    similarities.sort(key=lambda x: x[1], reverse=True)
    top_clusters = similarities[:top_k]
    
    elapsed = time.time() - start_time
    return elapsed, len(encrypted_centroids)


def test_two_level_cascade(
    he_manager,
    public_context_bytes,
    encrypted_super_centers,
    encrypted_sub_centers,
    super_to_sub,
    encrypted_query_bytes,
    top_k_super=3,
    top_k_final=30
):
    """测试二级级联检索性能"""
    from encrypted_retrieval.parallel_he_compute import ParallelHEComputer
    
    start_time = time.time()
    
    computer = ParallelHEComputer(
        public_context_bytes=public_context_bytes,
        he_context=he_manager.context,
        max_workers=16
    )
    
    results = computer.two_level_cascade_search(
        enc_query_bytes=encrypted_query_bytes,
        enc_super_centers=encrypted_super_centers,
        enc_sub_centers=encrypted_sub_centers,
        super_to_sub=super_to_sub,
        top_k_super=top_k_super,
        top_k_final=top_k_final,
        show_progress=False
    )
    
    elapsed = time.time() - start_time
    
    # 计算实际计算次数
    n_super = len(encrypted_super_centers)
    target_sub_indices = []
    top_super_indices = [idx for idx, _ in sorted(
        enumerate([r[1] for r in results[:top_k_super]]), 
        key=lambda x: x[1], 
        reverse=True
    )[:top_k_super]]
    
    for super_idx in top_super_indices:
        target_sub_indices.extend(super_to_sub.get(super_idx, []))
    
    n_sub = len(target_sub_indices)
    
    return elapsed, n_super + n_sub


def main():
    """运行性能对比测试"""
    print("="*70)
    print(" 二级级联检索性能对比测试")
    print("="*70)
    
    try:
        from encrypted_retrieval.he_manager import HEEncryptionManager
        from encrypted_retrieval.two_level_cluster import TwoLevelClusterBuilder
        import tenseal as ts
    except Exception as e:
        print(f"❌ 导入失败: {e}")
        return 1
    
    # 测试不同规模
    test_sizes = [100, 500, 1000, 3000]
    
    results = []
    
    for n_centroids in test_sizes:
        print(f"\n{'='*70}")
        print(f" 测试规模: {n_centroids} 个中心点")
        print(f"{'='*70}")
        
        # 初始化 HE 管理器
        he_manager = HEEncryptionManager()
        public_context_bytes = he_manager.get_public_context()
        
        # 生成模拟中心点
        print(f"生成 {n_centroids} 个模拟中心点...")
        centroids = [np.random.randn(768).astype(np.float32) for _ in range(n_centroids)]
        
        # 加密中心点
        print(f"加密中心点...")
        encrypted_centroids = []
        for c in centroids:
            enc_c = he_manager.encrypt_vector(c)
            encrypted_centroids.append(enc_c.serialize())
        
        # 构建二级聚类
        print(f"构建二级聚类...")
        builder = TwoLevelClusterBuilder(n_super_clusters=min(100, n_centroids // 10))
        super_centers, super_to_sub = builder.build(np.array(centroids), show_progress=False)
        
        # 加密超级中心点
        print(f"加密超级中心点...")
        encrypted_super_centers = []
        for sc in super_centers:
            enc_sc = he_manager.encrypt_vector(sc)
            encrypted_super_centers.append(enc_sc.serialize())
        
        # 生成查询向量
        query_vec = np.random.randn(768).astype(np.float32)
        enc_query = he_manager.encrypt_vector(query_vec)
        enc_query_bytes = enc_query.serialize()
        
        cluster_ids = list(range(n_centroids))
        
        # 测试 1: 线性搜索（仅对小规模测试）
        if n_centroids <= 1000:
            print(f"\n测试 1: 线性搜索...")
            try:
                linear_time, linear_computations = test_linear_search(
                    he_manager, public_context_bytes, encrypted_centroids,
                    enc_query_bytes, cluster_ids
                )
                print(f"   耗时: {linear_time:.3f} 秒")
                print(f"   计算次数: {linear_computations}")
            except Exception as e:
                print(f"   ❌ 失败: {e}")
                linear_time = None
        else:
            linear_time = None
            print(f"\n测试 1: 线性搜索（跳过，规模过大）")
        
        # 测试 2: 多线程并行搜索
        print(f"\n测试 2: 多线程并行搜索（8 线程）...")
        try:
            parallel_time, parallel_computations = test_parallel_search(
                he_manager, public_context_bytes, encrypted_centroids,
                enc_query_bytes, cluster_ids, max_workers=8
            )
            print(f"   耗时: {parallel_time:.3f} 秒")
            print(f"   计算次数: {parallel_computations}")
        except Exception as e:
            print(f"   ❌ 失败: {e}")
            parallel_time = None
        
        # 测试 3: 二级级联检索
        print(f"\n测试 3: 二级级联检索...")
        try:
            cascade_time, cascade_computations = test_two_level_cascade(
                he_manager, public_context_bytes, encrypted_super_centers,
                encrypted_centroids, super_to_sub, enc_query_bytes
            )
            print(f"   耗时: {cascade_time:.3f} 秒")
            print(f"   计算次数: {cascade_computations}")
        except Exception as e:
            print(f"   ❌ 失败: {e}")
            import traceback
            traceback.print_exc()
            cascade_time = None
        
        results.append({
            'n_centroids': n_centroids,
            'linear_time': linear_time,
            'parallel_time': parallel_time,
            'cascade_time': cascade_time
        })
    
    # 汇总结果
    print(f"\n{'='*70}")
    print(f" 性能对比汇总")
    print(f"{'='*70}")
    print(f"{'规模':<10} {'线性搜索':<15} {'并行搜索':<15} {'级联检索':<15}")
    print(f"{'-'*70}")
    
    for r in results:
        n = r['n_centroids']
        linear = f"{r['linear_time']:.3f}s" if r['linear_time'] else "N/A"
        parallel = f"{r['parallel_time']:.3f}s" if r['parallel_time'] else "N/A"
        cascade = f"{r['cascade_time']:.3f}s" if r['cascade_time'] else "N/A"
        print(f"{n:<10} {linear:<15} {parallel:<15} {cascade:<15}")
    
    print(f"\n{'='*70}")
    print(f" 优化效果")
    print(f"{'='*70}")
    
    if results[-1]['cascade_time'] and results[-1]['parallel_time']:
        speedup = results[-1]['parallel_time'] / results[-1]['cascade_time']
        print(f"级联检索 vs 并行搜索加速比: {speedup:.2f}x")
    
    if results[-1]['cascade_time'] and results[-1]['linear_time']:
        speedup = results[-1]['linear_time'] / results[-1]['cascade_time']
        print(f"级联检索 vs 线性搜索加速比: {speedup:.2f}x")
    
    print(f"\n✅ 测试完成")
    return 0


if __name__ == "__main__":
    sys.exit(main())
