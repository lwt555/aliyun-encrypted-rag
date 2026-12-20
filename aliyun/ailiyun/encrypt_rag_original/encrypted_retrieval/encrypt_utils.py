#!/usr/bin/env python3
"""Encrypt utilities for BGE-M3 pipeline

提供：
- 随机正交矩阵生成 / 保存 / 加载
- 稠密向量加密（Q @ v）以及快速结构化变换（占位）
- token id 的可搜索加密（简单 HMAC 映射）
- 向量二进制序列化（base64）
"""
import os
import base64
import hmac
import hashlib
import numpy as np
from typing import Dict, Tuple, List
import json
import math
import os
import requests


def make_random_orthogonal(d: int, seed: int | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((d, d)).astype(np.float32)
    q, r = np.linalg.qr(A)
    # ensure determinant +1
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def save_matrix(Q: np.ndarray, path: str) -> None:
    dirname = os.path.dirname(path)
    if dirname and not os.path.exists(dirname):
        os.makedirs(dirname, exist_ok=True)
    np.save(path, Q)


def load_matrix(path: str) -> np.ndarray:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return np.load(path)


def encrypt_dense(vec: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Apply orthogonal encryption: enc = Q @ vec

    vec: shape (d,) or (n, d)
    Q: shape (d, d)
    Returns numpy float32 array of same shape as vec
    """
    arr = np.asarray(vec, dtype=np.float32)
    # L2 normalize before encryption to stabilize cosine similarity
    norm = np.linalg.norm(arr, axis=-1, keepdims=False)
    if arr.ndim == 1:
        if norm > 0:
            arr = arr / norm
    else:
        # norm along last axis for 2D
        norms = np.linalg.norm(arr, axis=1)
        norms = np.where(norms == 0, 1.0, norms)
        arr = (arr.T / norms).T
    if arr.ndim == 1:
        return Q.dot(arr)
    elif arr.ndim == 2:
        return (Q.dot(arr.T)).T
    else:
        raise ValueError("vec must be 1D or 2D array")


def encrypt_dense_bytes_b64(vec: np.ndarray, Q: np.ndarray) -> str:
    enc = encrypt_dense(vec, Q).astype(np.float32)
    return base64.b64encode(enc.tobytes()).decode('ascii')


def decrypt_dense_from_b64(b64s: str, dim: int) -> np.ndarray:
    bs = base64.b64decode(b64s)
    return np.frombuffer(bs, dtype=np.float32).reshape(dim,)


def obfuscate_token_id(token_id: int | str, key: bytes, length: int = 16) -> str:
    """HMAC-based obfuscation for token id. 返回 hex 字符串前缀。

    注意：key 必须保密并通过 KMS 管理。
    """
    hm = hmac.new(key, str(token_id).encode('utf-8'), hashlib.sha256).hexdigest()
    return hm[:length]


def topk_sparse(lexical_weights: Dict[int, float], k: int = 200) -> List[Tuple[str, float]]:
    items = sorted(lexical_weights.items(), key=lambda x: x[1], reverse=True)[:k]
    return items


def serialize_sparse_obf(obf_items: List[Tuple[str, float]]) -> List[Dict[str, object]]:
    return [{'token': t, 'w': float(w)} for t, w in obf_items]


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def make_leaf_hash(doc_id: str, enc_dense_b64: str, obf_sparse: List[Dict[str, object]], meta: Dict) -> str:
    # leaf = H(doc_id || H(enc_dense) || H(json(obf_sparse)) || H(json(meta)))
    enc_hash = sha256_hex(base64.b64decode(enc_dense_b64))
    sparse_json = json.dumps(obf_sparse, sort_keys=True, ensure_ascii=False).encode('utf-8')
    sparse_hash = sha256_hex(sparse_json)
    meta_json = json.dumps(meta or {}, sort_keys=True, ensure_ascii=False).encode('utf-8')
    meta_hash = sha256_hex(meta_json)
    leaf_input = (str(doc_id) + '|' + enc_hash + '|' + sparse_hash + '|' + meta_hash).encode('utf-8')
    return sha256_hex(leaf_input)


def merkle_root_from_leaves(hex_leaves: List[str]) -> str:
    # simple merkle: pairwise hash up; if odd, duplicate last
    if not hex_leaves:
        return ''
    nodes = [bytes.fromhex(h) for h in hex_leaves]
    while len(nodes) > 1:
        next_nodes = []
        for i in range(0, len(nodes), 2):
            left = nodes[i]
            right = nodes[i+1] if i+1 < len(nodes) else nodes[i]
            next_nodes.append(hashlib.sha256(left + right).digest())
        nodes = next_nodes
    return nodes[0].hex()


def merkle_proof(hex_leaves: List[str], index: int) -> List[Tuple[str, str]]:
    """Return a Merkle proof for leaf at index.

    Proof is a list of tuples (sibling_hash, position) where position is 'left' or 'right'.
    """
    if index < 0 or index >= len(hex_leaves):
        return []
    nodes = [bytes.fromhex(h) for h in hex_leaves]
    proof = []
    idx = index
    while len(nodes) > 1:
        next_nodes = []
        for i in range(0, len(nodes), 2):
            left = nodes[i]
            right = nodes[i+1] if i+1 < len(nodes) else nodes[i]
            if i == idx or i+1 == idx:
                # sibling
                if i == idx:
                    sibling = right
                    pos = 'right'
                else:
                    sibling = left
                    pos = 'left'
                proof.append((sibling.hex(), pos))
                # update idx for next level
                idx = len(next_nodes)
            next_nodes.append(hashlib.sha256(left + right).digest())
        nodes = next_nodes
    return proof


def get_secret_from_kms(name: str) -> bytes:
    """Try to retrieve secret from environment first, then from HashiCorp Vault if configured.

    Returns secret bytes.
    """
    # environment override
    v = os.environ.get(name.upper())
    if v:
        return v.encode('utf-8')

    # try Vault
    vault_addr = os.environ.get('VAULT_ADDR')
    vault_token = os.environ.get('VAULT_TOKEN')
    if vault_addr and vault_token:
        url = f"{vault_addr}/v1/secret/data/{name}"
        try:
            resp = requests.get(url, headers={'X-Vault-Token': vault_token}, timeout=5)
            if resp.status_code == 200:
                d = resp.json()
                val = d.get('data', {}).get('data', {}).get('value')
                if val:
                    return str(val).encode('utf-8')
        except Exception:
            pass

    raise FileNotFoundError(f"Secret {name} not found in ENV or Vault")



__all__ = [
    'make_random_orthogonal', 'save_matrix', 'load_matrix', 'encrypt_dense',
    'encrypt_dense_bytes_b64', 'decrypt_dense_from_b64', 'obfuscate_token_id',
    'topk_sparse', 'serialize_sparse_obf'
]
