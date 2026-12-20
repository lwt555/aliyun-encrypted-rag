#!/usr/bin/env python3
"""I2/I3 storage statistics for the recovered original implementation (CPU only)."""
import os, sys, json, math, hashlib, time
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
BASE = os.path.abspath(os.path.join(ROOT, '..'))
sys.path.insert(0, ROOT)
from encrypted_retrieval.he_manager import HEEncryptionManager
from encrypted_retrieval.encryption import AESEncryptionManager

out = {}
pool_file = os.path.join(BASE, 'experiment_prep', 'fixed_runs', 'ablation', 'candidate_pool_stats_500q.json')
if os.path.exists(pool_file):
    out['cluster_structure'] = json.load(open(pool_file, encoding='utf-8'))['cluster_structure']

# CKKS serialized sizes
he = HEEncryptionManager()
v = np.random.RandomState(0).randn(1024).astype(np.float32)
v = v / np.linalg.norm(v)
t0 = time.time()
enc = he.encrypt_vector(v)
enc_bytes = enc.serialize()
enc_time = time.time() - t0
enc2 = he.encrypt_vector(v[::-1].copy())
t0 = time.time()
enc_dot = he.compute_encrypted_dot_product(enc, enc2)
dot_bytes = enc_dot.serialize()
dot_time = time.time() - t0
score = he.decrypt_score(enc_dot)
out['ckks'] = {
    'poly_modulus_degree': 8192,
    'coeff_mod_bit_sizes': [60, 40, 40, 60],
    'global_scale': 2**40,
    'plaintext_dim': 1024,
    'encrypted_vector_bytes': len(enc_bytes),
    'encrypted_vector_KB': round(len(enc_bytes) / 1024, 2),
    'encrypted_score_bytes': len(dot_bytes),
    'encrypted_score_KB': round(len(dot_bytes) / 1024, 2),
    'encrypt_vector_s': round(enc_time, 4),
    'encrypted_dot_s': round(dot_time, 4),
    'decrypted_dot_example': float(score),
}

# AES vector ciphertext size
aes = AESEncryptionManager(user_key='test_user_key_12345678')
ct, tag = aes.encrypt_vector(v.astype(np.float32))
out['aes'] = {'vector_ciphertext_bytes': len(ct), 'tag_bytes': len(tag), 'total_bytes': len(ct) + len(tag)}

# representative vector counts & estimated storage (30k setup, measured)
cs = out.get('cluster_structure', {})
n_leaf = cs.get('n_leaf_clusters', 21)
n_internal = cs.get('n_internal_nodes', 5)
leaf_center_bytes = n_leaf * len(enc_bytes)
out['representatives_30k'] = {
    'n_leaf_clusters': n_leaf,
    'n_internal_nodes': n_internal,
    'n_total_nodes_including_root': cs.get('n_nodes'),
    'n_encrypted_centroids_in_original_impl': cs.get('n_cluster_centers', n_leaf),
    'note': 'original run_qrels encrypts only cluster.cluster_centers (leaf centroids); internal node centers are not encrypted/sent',
    'leaf_centroid_storage_bytes': leaf_center_bytes,
    'leaf_centroid_storage_MB': round(leaf_center_bytes / 1e6, 3),
    'if_leaf_plus_internal_all_encrypted_bytes': (n_leaf + n_internal) * len(enc_bytes),
    'if_leaf_plus_internal_all_encrypted_MB': round((n_leaf + n_internal) * len(enc_bytes) / 1e6, 3),
}

# Merkle proof size for a tree of 30,000 leaves (SHA256 hex sibling)
for n in (30000, 180000):
    depth = math.ceil(math.log2(n))
    raw_bytes = depth * 32
    hex_json_bytes = depth * (64 + 3 + 8)  # sibling hex + direction + JSON-ish overhead estimate
    out.setdefault('merkle_proof', {})[str(n)] = {
        'depth': depth,
        'raw_sibling_bytes': raw_bytes,
        'json_list_approx_bytes': hex_json_bytes,
    }

# existing store snapshot numbers (from CHECKLIST_V2_GAP_REPORT, not re-measured here)
out['existing_store_snapshots'] = {
    'source': 'experiment_prep/CHECKLIST_V2_GAP_REPORT.md',
    '12k': {'records': 16000, 'store_write_MB': 20.1, 'per_record_bytes': 1318, 'content_cipher_mean_bytes': 488},
    '60k': {'records': 64000, 'store_write_MB': 83.8, 'per_record_bytes': 1345, 'content_cipher_mean_bytes': 469},
    '120k': {'records': 124000, 'store_write_MB': 163.2, 'per_record_bytes': 1351, 'content_cipher_mean_bytes': 469},
    '180k': 'not measured',
    'note': 'store_write.json is metadata + text content_cipher; he_vector is null; not the 1024-d vector ciphertext accounting',
}
p = os.path.join(BASE, 'experiment_prep', 'STORAGE_STATS_2026-12-19.json')
json.dump(out, open(p, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
print(json.dumps(out, indent=2, ensure_ascii=False))
print('WROTE', p)
