#!/usr/bin/env python3
"""
检索结果 Merkle 完整性验证模块

提供 chunk 级别的完整性验证，确保检索结果未被篡改/替换/污染。

核心函数:
  - build_chunk_merkle_tree()   上载时构建 Merkle 树，为每个 chunk 生成证明
  - verifyMerkle()              检索返回前验证单个 chunk 的 Merkle 证明
  - verify_retrieval_results()  批量验证检索结果集

工作流:
  上载: chunks → sha256(chunk_id+content) → MerkleTree → anchor root → proof_per_chunk
  检索: results → verifyMerkle(chunk_hash, proof, root) → CONFIRMED / UNVERIFIED
"""
import hashlib
from typing import List, Dict, Optional, Tuple


# ============================================================
# Merkle 树
# ============================================================
class _Merkle:
    """内部 Merkle 树实现 (与 consortium_blockchain.MerkleTree 独立)"""

    @staticmethod
    def _hash(data: bytes) -> bytes:
        return hashlib.sha256(data).digest()

    @classmethod
    def build(cls, leaf_bytes_list: List[bytes]) -> Tuple[str, List[List[Tuple[str, str]]]]:
        """构建 Merkle 树, 返回 (root_hex, proofs_per_leaf)

        Returns:
            root_hex: Merkle 根哈希 (hex)
            proofs_per_leaf[i] = [(sibling_hex, 'L'|'R'), ...]
        """
        if not leaf_bytes_list:
            return hashlib.sha256(b"").hexdigest(), []

        n = len(leaf_bytes_list)
        layers = [[cls._hash(b) for b in leaf_bytes_list]]
        while len(layers[-1]) > 1:
            cur = layers[-1]
            nxt = []
            for i in range(0, len(cur), 2):
                left = cur[i]
                right = cur[i + 1] if i + 1 < len(cur) else left
                nxt.append(cls._hash(left + right))
            layers.append(nxt)

        root = layers[-1][0].hex()

        proofs = []
        for leaf_idx in range(n):
            proof = []
            pos = leaf_idx
            for layer in layers[:-1]:
                sibling_idx = pos + 1 if pos % 2 == 0 else pos - 1
                direction = "R" if pos % 2 == 0 else "L"
                if sibling_idx < len(layer):
                    proof.append((layer[sibling_idx].hex(), direction))
                pos //= 2
            proofs.append(proof)

        return root, proofs

    @staticmethod
    def verify(leaf_bytes: bytes, proof: List[Tuple[str, str]], root_hex: str) -> bool:
        """验证一片叶子的 Merkle 证明"""
        current = hashlib.sha256(leaf_bytes).digest()
        for sibling_hex, direction in proof:
            sibling = bytes.fromhex(sibling_hex)
            if direction == "R":
                current = hashlib.sha256(current + sibling).digest()
            else:  # L
                current = hashlib.sha256(sibling + current).digest()
        return current.hex() == root_hex


# ============================================================
# Chunk 哈希计算
# ============================================================
def chunk_content_hash(chunk_id: str, content: str, encrypted_content: str = "") -> str:
    """计算单个知识块的完整性哈希

    hash = SHA256(chunk_id + content + encrypted_content)
    """
    raw = f"{chunk_id}|{content}|{encrypted_content}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# ============================================================
# 全局 Merkle 锚定存储 (上传后存储, 检索时验证)
# ============================================================
_merkle_anchors: Dict[str, Dict] = {}
# 格式: {asset_id: {"root": hex, "proofs": {chunk_id: [(sibling, dir), ...]},
#                    "chunk_count": int, "anchored_at": iso_str, "block_height": int}}


def build_chunk_merkle_tree(
    chunks: List[Dict],
    asset_id: str,
    block_height: int = 0,
) -> Dict:
    """为一批知识块构建 Merkle 树并锚定

    Args:
        chunks: 知识块列表, 每项含 chunk_id / content / encrypted_content
        asset_id: 资产 ID
        block_height: 锚定的区块高度

    Returns:
        {"root": hex, "chunk_count": N, "proofs": {chunk_id: proof}, "asset_id": str}
    """
    from datetime import datetime

    if not chunks:
        return {"root": "", "chunk_count": 0, "proofs": {}, "asset_id": asset_id}

    leaf_bytes = [
        chunk_content_hash(
            c["chunk_id"],
            c.get("content", ""),
            c.get("encrypted_content", ""),
        ).encode()
        for c in chunks
    ]

    root, proofs_per_leaf = _Merkle.build(leaf_bytes)

    chunk_ids = [c["chunk_id"] for c in chunks]
    proof_map = {chunk_ids[i]: proofs_per_leaf[i] for i in range(len(chunks))}

    anchor = {
        "asset_id": asset_id,
        "root": root,
        "chunk_count": len(chunks),
        "proofs": proof_map,
        "anchored_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
        "block_height": block_height,
    }
    _merkle_anchors[asset_id] = anchor
    return anchor


# ============================================================
# 核心函数: verifyMerkle()
# ============================================================
def verifyMerkle(
    chunk_id: str,
    content: str,
    merkle_root: str,
    merkle_proof: List[Tuple[str, str]],
    encrypted_content: str = "",
) -> Dict:
    leaf_bytes = chunk_content_hash(chunk_id, content, encrypted_content).encode()
    if merkle_proof is None:
        return {
            "verified": False,
            "status": "UNVERIFIED",
            "chunk_id": chunk_id,
            "chunk_hash": "",
            "anchor_root": merkle_root,
            "reason": "缺少 Merkle 证明 (proof is None)",
        }
    computed_root = _compute_root_from_proof(leaf_bytes, merkle_proof)
    verified = (computed_root == merkle_root)
    return {
        "verified": verified,
        "status": "CONFIRMED" if verified else "UNVERIFIED",
        "chunk_id": chunk_id,
        "chunk_hash": hashlib.sha256(leaf_bytes).hexdigest()[:16],
        "anchor_root": merkle_root[:16] + "...",
        "computed_root": computed_root[:16] + "...",
        "reason": (
            "Merkle 验证通过 — 检索结果完整可信"
            if verified
            else "Merkle 验证失败 — 检索结果可能被篡改/替换/污染"
        ),
    }


def _compute_root_from_proof(leaf_bytes: bytes, proof: List[Tuple[str, str]]) -> str:
    """从叶子和证明路径计算 Merkle 根"""
    current = hashlib.sha256(leaf_bytes).digest()
    for sibling_hex, direction in proof:
        sibling = bytes.fromhex(sibling_hex)
        if direction == "R":
            current = hashlib.sha256(current + sibling).digest()
        else:  # L
            current = hashlib.sha256(sibling + current).digest()
    return current.hex()


# ============================================================
# 批量验证
# ============================================================
def verify_retrieval_results(
    results: List[Dict],
    asset_id: str = "",
) -> List[Dict]:
    """批量验证检索结果，为每个结果附加 integrity 字段

    Args:
        results: 检索结果列表, 每项含 chunk_id / content
        asset_id: 资产 ID (用于查找锚定根)

    Returns:
        增加 integrity / merkle_verified / merkle_proof 字段后的结果列表
    """
    anchor = _merkle_anchors.get(asset_id) if asset_id else None

    verified_count = 0
    tainted_count = 0

    for r in results:
        cid = r.get("chunk_id", "")
        content = r.get("content", "")

        if anchor and cid in anchor.get("proofs", {}):
            proof = anchor["proofs"][cid]
            result = verifyMerkle(
                chunk_id=cid,
                content=content,
                merkle_root=anchor["root"],
                merkle_proof=proof,
                encrypted_content=r.get("encrypted_content", ""),
            )
        else:
            result = {
                "verified": False,
                "status": "UNVERIFIED",
                "chunk_id": cid,
                "chunk_hash": "",
                "anchor_root": "",
                "computed_root": "",
                "reason": "无锚定记录 — 资产未注册 Merkle 锚定" if not anchor else f"chunk_id={cid} 不在锚定证明中",
            }

        r["integrity"] = result["status"]
        r["merkle_verified"] = result["verified"]
        r["merkle_proof_used"] = cid in anchor.get("proofs", {}) if anchor else False
        r["merkle_reason"] = result["reason"]

        if result["verified"]:
            verified_count += 1
        else:
            tainted_count += 1

    return results


def get_anchor(asset_id: str) -> Optional[Dict]:
    """获取指定资产的 Merkle 锚定信息"""
    return _merkle_anchors.get(asset_id)
