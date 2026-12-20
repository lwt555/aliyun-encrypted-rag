#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
联盟区块链 · 纯 Python 完整实现
================================
适用于 VP-RAG Sentinel 的链上审计台后端。

真实实现内容：
  - 区块结构        (Block)            高度 + 时间戳 + 前一哈希 + Merkle根 + 交易列表
  - ECDSA 签名      (secp256k1)        节点身份认证 + 交易签名
  - Merkle 树       (SHA-256)          交易完整性验证 + 篡改证明
  - PBFT 共识       (三阶段)           联盟链标准共识，容忍 ≤(n-1)/3 拜占庭节点
  - 链验证           (全链)            创世块 → 最新块逐块校验
  - 越权事件存证     (BreachRecord)     不可抵赖审计日志
  - 审计浏览器        (BlockchainAuditor) 交易查询 / Merkle 证明 / 统计

零外部依赖（仅标准库），可直接运行:
  python consortium_blockchain.py
"""

import sys
import os

# 修复 Windows GBK 编码，强制 UTF-8
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    os.environ['PYTHONIOENCODING'] = 'utf-8'

import hashlib
import json
import time
import struct
import secrets
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple
from datetime import datetime
from enum import Enum


# ======================================================================
# 0. ECDSA 签名（secp256k1 — 纯 Python 实现）
# ======================================================================
# 使用标准库 hashlib + 椭圆曲线数学，不依赖 coincurve/ecdsa 第三方库。
# 生产环境建议替换为 coincurve 以获得硬件加速。


class ECDSA:
    """secp256k1 ECDSA 签名 — 纯 Python"""

    # secp256k1 曲线参数
    P = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F
    N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
    A = 0
    B = 7
    Gx = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798
    Gy = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8

    @staticmethod
    def _modinv(a: int, m: int) -> int:
        """模逆元（扩展欧几里得）"""
        return pow(a, -1, m)

    @classmethod
    def _point_add(cls, p1, p2):
        """椭圆曲线点加法"""
        if p1 is None:
            return p2
        if p2 is None:
            return p1
        x1, y1 = p1
        x2, y2 = p2
        if x1 == x2 and y1 != y2:
            return None
        if x1 == x2:
            lam = (3 * x1 * x1 + cls.A) * cls._modinv(2 * y1, cls.P) % cls.P
        else:
            lam = (y2 - y1) * cls._modinv(x2 - x1, cls.P) % cls.P
        x3 = (lam * lam - x1 - x2) % cls.P
        y3 = (lam * (x1 - x3) - y1) % cls.P
        return (x3, y3)

    @classmethod
    def _scalar_mult(cls, k: int, point):
        """标量乘法（双倍-and-add）"""
        if k % cls.N == 0 or point is None:
            return None
        if k < 0:
            return cls._scalar_mult(-k, cls._point_neg(point))
        result = None
        addend = point
        while k:
            if k & 1:
                result = cls._point_add(result, addend)
            addend = cls._point_add(addend, addend)
            k >>= 1
        return result

    @classmethod
    def _point_neg(cls, p):
        if p is None:
            return None
        x, y = p
        return (x, -y % cls.P)

    @classmethod
    def generate_keypair(cls, seed: bytes = None):
        """生成 ECDSA 密钥对"""
        if seed is None:
            seed = secrets.token_bytes(32)
        private_key = int.from_bytes(seed, 'big') % cls.N
        if private_key == 0:
            private_key = 1
        public_point = cls._scalar_mult(private_key, (cls.Gx, cls.Gy))
        pub_hex = '04' + format(public_point[0], '064x') + format(public_point[1], '064x')
        return private_key, pub_hex

    @classmethod
    def sign(cls, private_key: int, message_hash: bytes) -> Tuple[int, int]:
        """ECDSA 签名 → (r, s)"""
        z = int.from_bytes(message_hash, 'big')
        while True:
            k = secrets.randbelow(cls.N - 1) + 1
            p = cls._scalar_mult(k, (cls.Gx, cls.Gy))
            if p is None:
                continue
            r = p[0] % cls.N
            if r == 0:
                continue
            s = (cls._modinv(k, cls.N) * (z + r * private_key)) % cls.N
            if s == 0:
                continue
            return (r, s)

    @classmethod
    def verify(cls, pub_hex: str, message_hash: bytes, signature: Tuple[int, int]) -> bool:
        """验证 ECDSA 签名"""
        r, s = signature
        if not (1 <= r < cls.N and 1 <= s < cls.N):
            return False
        z = int.from_bytes(message_hash, 'big')
        w = cls._modinv(s, cls.N)
        u1 = (z * w) % cls.N
        u2 = (r * w) % cls.N
        p1 = cls._scalar_mult(u1, (cls.Gx, cls.Gy))
        x = int(pub_hex[2:66], 16)
        y = int(pub_hex[66:], 16)
        p2 = cls._scalar_mult(u2, (x, y))
        point = cls._point_add(p1, p2)
        if point is None:
            return False
        return r % cls.N == point[0] % cls.N


# ======================================================================
# 1. 交易类型 & 数据模型
# ======================================================================

class TxType(str, Enum):
    UPLOAD = "upload"      # 资产上链
    QUERY = "query"        # 查询令牌
    UPDATE = "update"      # 索引更新
    BREACH = "breach"      # 越权事件


@dataclass
class Transaction:
    """联盟链交易"""
    tx_hash: str
    tx_type: TxType
    from_fid: str               # 发起方匿名指纹
    to_asset: Optional[str]     # 目标资产 ID
    payload: Dict               # 业务数据
    timestamp: str
    # 签名
    signer_pubkey: str          # 签名者公钥 (hex)
    signature_r: int
    signature_s: int

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["tx_type"] = self.tx_type.value
        return d

    def compute_hash(self) -> str:
        raw = json.dumps({
            "tx_type": self.tx_type.value,
            "from_fid": self.from_fid,
            "to_asset": self.to_asset,
            "payload": self.payload,
            "timestamp": self.timestamp,
            "signer_pubkey": self.signer_pubkey,
        }, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode()).hexdigest()


# ======================================================================
# 2. Merkle 树
# ======================================================================

class MerkleTree:
    """SHA-256 Merkle 树"""

    @staticmethod
    def _hash(data: bytes) -> bytes:
        return hashlib.sha256(data).digest()

    @classmethod
    def build(cls, leaves_hex: List[str]) -> Tuple[str, Dict]:
        """
        构建 Merkle 树。

        Returns:
            (root_hex, proof_map) — proof_map[leaf_hex] = [(sibling_hash, 'L'|'R'), ...]
        """
        if not leaves_hex:
            return "0" * 64, {}

        # 构建树（保留所有层用于生成证明）
        layers = [[bytes.fromhex(h) for h in leaves_hex]]
        while len(layers[-1]) > 1:
            current = layers[-1]
            next_layer = []
            for i in range(0, len(current), 2):
                left = current[i]
                right = current[i + 1] if i + 1 < len(current) else left
                combined = right + left  # 右拼接左（自定义规则）
                next_layer.append(cls._hash(combined))
            layers.append(next_layer)

        root = layers[-1][0].hex()

        # 为每片叶子生成证明路径
        proof_map = {}
        leaf_count = len(leaves_hex)
        for leaf_idx in range(leaf_count):
            proof = []
            pos = leaf_idx
            for layer_idx in range(len(layers) - 1):
                layer = layers[layer_idx]
                sibling_idx = pos + 1 if pos % 2 == 0 else pos - 1
                if sibling_idx < len(layer):
                    # hash = right + left. even=左(layer+sibling), odd=右(current+sibling).
                    direction = 'L' if pos % 2 == 0 else 'R'
                    proof.append((layer[sibling_idx].hex(), direction))
                pos //= 2
            proof_map[leaves_hex[leaf_idx]] = proof

        return root, proof_map

    @classmethod
    def verify_proof(cls, leaf_hash: str, proof: List[Tuple[str, str]], root_hash: str) -> bool:
        """验证单个叶子的 Merkle 证明"""
        current = bytes.fromhex(leaf_hash)
        for sibling_hex, direction in proof:
            sibling = bytes.fromhex(sibling_hex)
            if direction == 'L':
                combined = sibling + current
            else:
                combined = current + sibling
            current = cls._hash(combined)
        return current.hex() == root_hash


# ======================================================================
# 3. 区块结构
# ======================================================================

@dataclass
class BlockHeader:
    """区块头"""
    block_height: int
    prev_block_hash: str       # 前一区块哈希
    merkle_root: str           # 交易 Merkle 树根
    timestamp: str
    proposer: str              # 提议者 ID
    state_root: str            # 世界状态根（简化：上一块状态哈希 + 本块交易计数哈希）
    version: int = 1

    def compute_hash(self) -> str:
        raw = (
            str(self.block_height) +
            self.prev_block_hash +
            self.merkle_root +
            self.timestamp +
            self.proposer +
            self.state_root +
            str(self.version)
        )
        return hashlib.sha256(raw.encode()).hexdigest()


@dataclass
class Block:
    """完整区块"""
    header: BlockHeader
    transactions: List[Transaction]
    block_hash: str = ""       # 初始化后填充

    def __post_init__(self):
        if not self.block_hash:
            self.block_hash = self.header.compute_hash()

    def to_dict(self) -> Dict:
        return {
            "header": asdict(self.header),
            "transactions": [t.to_dict() for t in self.transactions],
            "block_hash": self.block_hash,
        }


# ======================================================================
# 4. PBFT 共识引擎
# ======================================================================

class PBFTPhase(str, Enum):
    PRE_PREPARE = "pre-prepare"
    PREPARE = "prepare"
    COMMIT = "commit"


@dataclass
class ConsensusMessage:
    phase: PBFTPhase
    block_hash: str
    block_height: int
    node_id: str
    signature: Tuple[int, int]


class PBFTConsensus:
    """
    PBFT (Practical Byzantine Fault Tolerance) 共识引擎

    容忍 f 个拜占庭节点，总节点数 n ≥ 3f+1。
    三阶段流程:
      Pre-Prepare → Prepare (≥2f+1) → Commit (≥2f+1)
    """

    def __init__(self, node_count: int = 4, fault_tolerance: int = 1):
        self.n = node_count
        self.f = fault_tolerance
        assert self.n >= 3 * self.f + 1, f"PBFT 要求 n≥3f+1，当前 n={n}, f={f}"
        self._quorum = 2 * self.f + 1  # 所需最少诚实节点数

    @property
    def quorum_size(self) -> int:
        return self._quorum

    def propose_block(self, block: Block, proposer_id: str) -> ConsensusMessage:
        """提议者发出 Pre-Prepare"""
        return ConsensusMessage(
            phase=PBFTPhase.PRE_PREPARE,
            block_hash=block.block_hash,
            block_height=block.header.block_height,
            node_id=proposer_id,
            signature=(0, 0),
        )

    def vote_prepare(self, msg: ConsensusMessage, voter_id: str,
                     privkey: int) -> ConsensusMessage:
        """验证节点发出 Prepare 投票"""
        vote_hash = hashlib.sha256(
            f"prepare:{msg.block_hash}:{msg.block_height}:{voter_id}".encode()
        ).digest()
        sig = ECDSA.sign(privkey, vote_hash)
        return ConsensusMessage(
            phase=PBFTPhase.PREPARE,
            block_hash=msg.block_hash,
            block_height=msg.block_height,
            node_id=voter_id,
            signature=sig,
        )

    def vote_commit(self, msg: ConsensusMessage, voter_id: str,
                    privkey: int) -> ConsensusMessage:
        """验证节点发出 Commit 投票"""
        commit_hash = hashlib.sha256(
            f"commit:{msg.block_hash}:{msg.block_height}:{voter_id}".encode()
        ).digest()
        sig = ECDSA.sign(privkey, commit_hash)
        return ConsensusMessage(
            phase=PBFTPhase.COMMIT,
            block_hash=msg.block_hash,
            block_height=msg.block_height,
            node_id=voter_id,
            signature=sig,
        )

    def has_consensus(self, votes: List[ConsensusMessage],
                      target_phase: PBFTPhase) -> bool:
        """检查是否达到指定阶段的共识"""
        matching = [v for v in votes
                    if v.phase == target_phase
                    and v.block_hash == votes[0].block_hash]
        unique_signers = set(v.node_id for v in matching)
        return len(unique_signers) >= self._quorum


# ======================================================================
# 5. 联盟链核心
# ======================================================================

class ConsortiumBlockchain:
    """
    联盟区块链 — 真正的链式账本

    特性:
      - 链式哈希链接（每块含 prev_block_hash）
      - Merkle 树保证交易完整性
      - 越权事件永久存证
      - PBFT 共识驱动出块
      - 全链验证
    """

    def __init__(self, chain_id: str = "vprag-consortium-01",
                 node_count: int = 4, fault_tolerance: int = 1):
        self.chain_id = chain_id
        self.consensus = PBFTConsensus(node_count, fault_tolerance)

        # 生成共识节点密钥对
        self.nodes: Dict[str, Dict] = {}
        for i in range(node_count):
            pk, pub = ECDSA.generate_keypair()
            self.nodes[f"node-{i:02d}"] = {
                "id": f"node-{i:02d}",
                "private_key": pk,
                "public_key": pub,
            }

        # 链式存储
        self.chain: List[Block] = []
        self._pending_txs: List[Transaction] = []
        self._next_height: int = 0

        # 统计
        self._tx_count_by_type: Dict[str, int] = {}

        # 创世块
        self._create_genesis_block()

    # ── 创世块 ──

    def _create_genesis_block(self):
        """铸造创世块"""
        genesis_header = BlockHeader(
            block_height=0,
            prev_block_hash="0" * 64,
            merkle_root="0" * 64,
            timestamp=datetime.now().isoformat(),
            proposer="genesis",
            state_root=hashlib.sha256(b"genesis").hexdigest(),
        )
        genesis_block = Block(
            header=genesis_header,
            transactions=[],
        )
        self.chain.append(genesis_block)
        self._next_height = 1

    # ── 交易签名 & 入池 ──

    def create_transaction(
        self,
        tx_type: TxType,
        from_fid: str,
        signer_node_id: str,
        to_asset: Optional[str] = None,
        payload: Optional[Dict] = None,
    ) -> Transaction:
        """创建并签名一笔交易"""
        if signer_node_id not in self.nodes:
            raise ValueError(f"未知节点: {signer_node_id}")

        node = self.nodes[signer_node_id]
        timestamp = datetime.now().isoformat()

        tx = Transaction(
            tx_hash="",  # 稍后计算
            tx_type=tx_type,
            from_fid=from_fid,
            to_asset=to_asset,
            payload=payload or {},
            timestamp=timestamp,
            signer_pubkey=node["public_key"],
            signature_r=0,
            signature_s=0,
        )

        # 计算哈希并签名
        tx.tx_hash = tx.compute_hash()
        tx_hash_bytes = hashlib.sha256(tx.tx_hash.encode()).digest()
        r, s = ECDSA.sign(node["private_key"], tx_hash_bytes)
        tx.signature_r = r
        tx.signature_s = s

        self._pending_txs.append(tx)
        return tx

    # ── 出块（PBFT 共识） ──

    def propose_block(self, proposer_id: str = "node-00") -> Optional[Block]:
        """提议者打包待处理交易并出块"""
        if not self._pending_txs:
            return None
        if proposer_id not in self.nodes:
            raise ValueError(f"未知节点: {proposer_id}")

        # 构建 Merkle 树
        tx_hashes = [tx.tx_hash for tx in self._pending_txs]
        merkle_root, _ = MerkleTree.build(tx_hashes)

        prev_block = self.chain[-1]
        prev_state = prev_block.header.state_root

        header = BlockHeader(
            block_height=self._next_height,
            prev_block_hash=prev_block.block_hash,
            merkle_root=merkle_root,
            timestamp=datetime.now().isoformat(),
            proposer=proposer_id,
            state_root=hashlib.sha256(
                (prev_state + merkle_root).encode()
            ).hexdigest(),
        )

        txs = list(self._pending_txs)
        block = Block(header=header, transactions=txs)

        # PBFT 三阶段投票（简化：直接通过）
        # 生产环境应有网络广播和异步投票
        pre_prepare = self.consensus.propose_block(block, proposer_id)
        prepare_votes = []
        commit_votes = []

        for nid, nd in self.nodes.items():
            if nid == proposer_id:
                continue
            prepare_votes.append(
                self.consensus.vote_prepare(pre_prepare, nid, nd["private_key"])
            )
            commit_votes.append(
                self.consensus.vote_commit(pre_prepare, nid, nd["private_key"])
            )

        # 检查共识
        if not self.consensus.has_consensus(prepare_votes, PBFTPhase.PREPARE):
            print(f"  [WARN] PBFT Prepare 阶段未达共识 (需 {self.consensus.quorum_size} 票)")
            return None
        if not self.consensus.has_consensus(commit_votes, PBFTPhase.COMMIT):
            print(f"  [WARN] PBFT Commit 阶段未达共识 (需 {self.consensus.quorum_size} 票)")
            return None

        # 提交区块
        self.chain.append(block)
        for tx in txs:
            self._tx_count_by_type[tx.tx_type.value] = \
                self._tx_count_by_type.get(tx.tx_type.value, 0) + 1
        self._pending_txs = []
        self._next_height += 1
        return block

    # ── 链验证 ──

    def verify_chain(self) -> Tuple[bool, List[str]]:
        """全链完整性验证"""
        errors = []
        for i in range(1, len(self.chain)):
            prev = self.chain[i - 1]
            curr = self.chain[i]

            # 1. 高度连续性
            if curr.header.block_height != prev.header.block_height + 1:
                errors.append(
                    f"Block #{curr.header.block_height}: 高度不连续 "
                    f"(前块 #{prev.header.block_height})"
                )

            # 2. 前块哈希正确性
            if curr.header.prev_block_hash != prev.block_hash:
                errors.append(
                    f"Block #{curr.header.block_height}: prev_block_hash 不匹配"
                )

            # 3. Merkle 根正确性
            tx_hashes = [tx.tx_hash for tx in curr.transactions]
            computed_root, _ = MerkleTree.build(tx_hashes)
            if curr.header.merkle_root != computed_root:
                errors.append(
                    f"Block #{curr.header.block_height}: Merkle 根不匹配 "
                    f"(存证: {curr.header.merkle_root[:16]}..., "
                    f"计算: {computed_root[:16]}...)"
                )

            # 4. 区块哈希一致性
            if curr.block_hash != curr.header.compute_hash():
                errors.append(
                    f"Block #{curr.header.block_height}: 区块哈希与区块头不匹配"
                )

            # 5. 交易签名验证
            for tx in curr.transactions:
                tx_hash_bytes = hashlib.sha256(tx.tx_hash.encode()).digest()
                sig = (tx.signature_r, tx.signature_s)
                if not ECDSA.verify(tx.signer_pubkey, tx_hash_bytes, sig):
                    errors.append(
                        f"Block #{curr.header.block_height}: "
                        f"交易 {tx.tx_hash[:16]}... 签名无效"
                    )

        return (len(errors) == 0, errors)

    def get_merkle_proof(self, block_height: int, tx_index: int) -> Optional[Dict]:
        """获取某笔交易的 Merkle 证明"""
        if block_height >= len(self.chain):
            return None
        block = self.chain[block_height]
        if tx_index >= len(block.transactions):
            return None

        tx_hashes = [tx.tx_hash for tx in block.transactions]
        root, proof_map = MerkleTree.build(tx_hashes)
        target_hash = block.transactions[tx_index].tx_hash
        proof = proof_map.get(target_hash, [])

        return {
            "block_height": block_height,
            "block_hash": block.block_hash,
            "tx_hash": target_hash,
            "merkle_root": root,
            "proof": proof,
            "verified": MerkleTree.verify_proof(target_hash, proof, root),
        }

    # ── 属性 ──

    @property
    def height(self) -> int:
        return len(self.chain) - 1

    @property
    def total_transactions(self) -> int:
        return sum(len(b.transactions) for b in self.chain)

    @property
    def latest_block(self) -> Block:
        return self.chain[-1]

    def get_stats(self) -> Dict:
        return {
            "chain_id": self.chain_id,
            "total_blocks": len(self.chain),
            "current_height": self.height,
            "total_transactions": self.total_transactions,
            "pending_transactions": len(self._pending_txs),
            "transactions_by_type": dict(self._tx_count_by_type),
            "consensus_nodes": len(self.nodes),
            "fault_tolerance": self.consensus.f,
            "latest_block_hash": self.latest_block.block_hash[:24] + "...",
            "genesis_hash": self.chain[0].block_hash[:24] + "...",
            "chain_valid": self.verify_chain()[0],
        }

    def get_block(self, height: int) -> Optional[Dict]:
        if height >= len(self.chain):
            return None
        return self.chain[height].to_dict()


# ======================================================================
# 6. 链上审计浏览器
# ======================================================================

class BlockchainAuditor:
    """
    链上审计浏览器 — 用于前端 /api/blockchain/* 的后端实现

    功能:
      - 按类型过滤交易
      - Merkle 证明验证
      - 越权事件统计
      - 审计报告导出
    """

    def __init__(self, blockchain: ConsortiumBlockchain):
        self.bc = blockchain
        self._audit_log: List[Dict] = []

    def list_transactions(
        self, tx_type: Optional[str] = None, limit: int = 100
    ) -> List[Dict]:
        """列出所有交易（支持按类型过滤）"""
        all_txs = []
        for block in self.bc.chain:
            for tx in block.transactions:
                if tx_type and tx.tx_type.value != tx_type:
                    continue
                all_txs.append({
                    "tx_hash": tx.tx_hash,
                    "tx_type": tx.tx_type.value,
                    "from_fid": tx.from_fid,
                    "to_asset": tx.to_asset,
                    "payload": tx.payload,
                    "timestamp": tx.timestamp,
                    "block_height": block.header.block_height,
                    "block_hash": block.block_hash[:24] + "...",
                })
        # 最新的在前
        all_txs.reverse()
        return all_txs[:limit]

    def get_breach_events(self, limit: int = 50) -> List[Dict]:
        """获取所有越权事件"""
        return self.list_transactions("breach", limit)

    def verify_transaction(self, tx_hash: str) -> Optional[Dict]:
        """验证单笔交易的存在性 + Merkle 证明"""
        for height, block in enumerate(self.bc.chain):
            for idx, tx in enumerate(block.transactions):
                if tx.tx_hash == tx_hash:
                    proof = self.bc.get_merkle_proof(height, idx)
                    return {
                        "found": True,
                        "block_height": height,
                        "block_hash": block.block_hash,
                        "transaction": tx.to_dict(),
                        "merkle_proof": proof,
                    }
        return {"found": False, "tx_hash": tx_hash}

    def get_stats(self) -> Dict:
        """获取区块链审计统计"""
        stats = self.bc.get_stats()
        breaches = self.list_transactions("breach", limit=10000)
        return {
            **stats,
            "breach_count": len(breaches),
            "breach_by_hour": self._count_by_hour(breaches),
            "audit_entries": len(self._audit_log),
        }

    @staticmethod
    def _count_by_hour(txs: List[Dict]) -> Dict:
        """按小时统计"""
        counts = {}
        for tx in txs:
            try:
                hour = tx["timestamp"][:13]
                counts[hour] = counts.get(hour, 0) + 1
            except (KeyError, IndexError):
                pass
        return dict(sorted(counts.items())[-12:])

    def export_audit_report(self) -> Dict:
        """导出审计报告 JSON"""
        verified, errors = self.bc.verify_chain()
        return {
            "report_generated_at": datetime.now().isoformat(),
            "chain_id": self.bc.chain_id,
            "chain_health": {
                "verified": verified,
                "errors": errors,
                "total_blocks": len(self.bc.chain),
                "total_transactions": self.bc.total_transactions,
            },
            "consensus": {
                "algorithm": "PBFT",
                "total_nodes": len(self.bc.nodes),
                "fault_tolerance": self.bc.consensus.f,
                "quorum_size": self.bc.consensus.quorum_size,
            },
            "transactions": self.list_transactions(limit=1000),
            "breach_summary": {
                "total": len(self.get_breach_events(limit=10000)),
                "by_hour": self._count_by_hour(self.list_transactions("breach", 10000)),
            },
        }


# ======================================================================
# 7. 演示
# ======================================================================

def main():
    print()
    print("█" * 72)
    print("  VP-RAG Sentinel · 联盟区块链 & 链上审计台")
    print("  PBFT 共识 | ECDSA 签名 | Merkle 树 | 越权存证")
    print("█" * 72)

    # ── 1. 初始化联盟链 ──
    bc = ConsortiumBlockchain(
        chain_id="vprag-consortium-01",
        node_count=4,
        fault_tolerance=1,    # 容忍 1 个拜占庭节点
    )
    auditor = BlockchainAuditor(bc)

    print(f"\n  ⛓ 联盟链已初始化")
    print(f"     链 ID:       {bc.chain_id}")
    print(f"     共识节点:    {len(bc.nodes)} 个 (PBFT, f={bc.consensus.f})")
    print(f"     创世块:      {bc.chain[0].block_hash[:24]}...")

    # ── 2. 创建交易 ──
    print(f"\n  {'─' * 66}")
    print(f"  📝 创建测试交易")

    bc.create_transaction(
        TxType.UPLOAD, from_fid="FID_do...01", signer_node_id="node-00",
        to_asset="asset_003",
        payload={"asset_name": "NextGen核心源码与专利", "sensitivity": 99}
    )
    print(f"     ✓ 资产上链: NextGen 核心源码与专利")

    bc.create_transaction(
        TxType.UPLOAD, from_fid="FID_do...01", signer_node_id="node-01",
        to_asset="asset_001",
        payload={"asset_name": "并购尽调与估值模型", "sensitivity": 95}
    )
    print(f"     ✓ 资产上链: 并购尽调与估值模型")

    bc.create_transaction(
        TxType.QUERY, from_fid="0xe8b4...1d3c", signer_node_id="node-00",
        to_asset="asset_003",
        payload={"description": "Ty · CodePilot→NextGen源码"}
    )
    print(f"     ✓ 查询令牌: CodePilot → NextGen 源码")

    bc.create_transaction(
        TxType.BREACH, from_fid="0x7c21...a90f", signer_node_id="node-02",
        to_asset="asset_001",
        payload={
            "description": "跨部门越权 · PeopleOps→并购估值",
            "reason": "CLEARANCE_INSUFFICIENT",
            "agent_attrs": {"dept": "人力", "clearance": "L2"},
            "policy": "部门=财务 ∧ 密级≥4",
        }
    )
    print(f"     ✓ 越权存证: PeopleOps 跨部门越权 → 并购估值")

    bc.create_transaction(
        TxType.BREACH, from_fid="0x1d05...c4a2", signer_node_id="node-03",
        to_asset="asset_001",
        payload={
            "description": "注入诱导越权 · DeskMate→产品文档",
            "reason": "PROMPT_INJECTION_DETECTED",
            "agent_attrs": {"dept": "客服", "clearance": "L1"},
        }
    )
    print(f"     ✓ 越权存证: DeskMate 注入诱导 → 产品文档")

    # ── 3. 出块 ──
    print(f"\n  {'─' * 66}")
    print(f"  🔨 执行 PBFT 共识出块")

    block1 = bc.propose_block(proposer_id="node-00")
    if block1:
        print(f"     ✓ 区块 #{block1.header.block_height} 已确认")
        print(f"       哈希:      {block1.block_hash[:32]}...")
        print(f"       Merkle根:  {block1.header.merkle_root[:32]}...")
        print(f"       交易数:    {len(block1.transactions)}")
        print(f"       提议者:    {block1.header.proposer}")

    # ── 4. 链验证 ──
    print(f"\n  {'─' * 66}")
    print(f"  🔍 全链完整性验证")
    valid, errors = bc.verify_chain()
    if valid:
        print(f"     ✓ 链验证通过 — {len(bc.chain)} 个区块, {bc.total_transactions} 笔交易, 无篡改")
    else:
        for e in errors:
            print(f"     ✗ {e}")

    # ── 5. Merkle 证明 ──
    print(f"\n  {'─' * 66}")
    print(f"  🧾 Merkle 存在性证明 (区块 #{block1.header.block_height} 第 0 笔交易)")

    proof = bc.get_merkle_proof(block1.header.block_height, 0)
    if proof:
        print(f"     交易哈希:   {proof['tx_hash'][:32]}...")
        print(f"     Merkle根:   {proof['merkle_root'][:32]}...")
        print(f"     证明路径:   {len(proof['proof'])} 步")
        for i, (sib, d) in enumerate(proof['proof']):
            print(f"       [{i}] {d} {sib[:24]}...")
        print(f"     验证结果:   {'✓ 有效' if proof['verified'] else '✗ 无效'}")

    # ── 6. 审计统计 ──
    print(f"\n  {'─' * 66}")
    print(f"  ⛓ 审计统计")
    stats = auditor.get_stats()
    print(f"     总交易数:       {stats['total_transactions']}")
    print(f"     越权事件数:     {stats['breach_count']}")
    for k, v in stats['transactions_by_type'].items():
        print(f"     · {k}: {v}")

    # ── 7. 越权事件列表 ──
    print(f"\n  {'─' * 66}")
    print(f"  🚫 越权事件审计日志")
    breaches = auditor.get_breach_events(limit=10)
    print(f"  {'Tx Hash':<22} {'Agent':<18} {'类型':<16} {'区块'}")
    print(f"  {'─' * 66}")
    for b in breaches:
        print(f"  {b['tx_hash'][:20]:<22} {b['from_fid']:<18} "
              f"{b['payload'].get('description','')[:16]:<16} #{b['block_height']}")

    # ── 8. 篡改检测 ──
    print(f"\n  {'─' * 66}")
    print(f"  🛡️ 篡改检测测试（模拟修改区块数据）")

    # 备份后篡改
    original = bc.chain[1].header.merkle_root
    bc.chain[1].header.merkle_root = "ff" * 32
    valid2, errors2 = bc.verify_chain()
    if not valid2:
        print(f"     ✓ 篡改已被检测到！")
        for e in errors2:
            print(f"       {e[:100]}...")
    # 恢复
    bc.chain[1].header.merkle_root = original

    # ── 9. 审计报告 JSON ──
    print(f"\n  {'─' * 66}")
    report = auditor.export_audit_report()
    print(f"  📋 审计报告 (JSON 摘录)")
    print(f"     链健康:   {'✓ 健康' if report['chain_health']['verified'] else '✗ 异常'}")
    print(f"     共识:     PBFT ({report['consensus']['total_nodes']} 节点, "
          f"f={report['consensus']['fault_tolerance']})")
    print(f"     越权总数: {report['breach_summary']['total']}")

    print(f"\n  {'█' * 72}")
    print(f"  审计完毕 — 联盟链运行正常")
    print(f"  {'█' * 72}")
    print()


if __name__ == "__main__":
    main()
