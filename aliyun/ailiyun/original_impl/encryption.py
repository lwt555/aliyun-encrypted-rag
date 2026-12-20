import os
import platform
import uuid
import hashlib
import string
from typing import List, Any, Tuple, Dict, Optional
import sys
import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.hazmat.backends import default_backend
import pickle
import struct

# 添加SSEPy目录到Python路径
sys.path.insert(0, os.path.abspath(r'D:\f_RAG\SSEPy'))

# 使用绝对导入
import os
import sys

# 添加当前目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 现在可以直接导入config模块
from config import SAM_KEY_ID, SAM_KEY_SECRET, CHUNK_SIZE

# 导入Pi2Lev相关模块
try:
    # 直接从实际位置导入
    import importlib.util
    
    # 尝试导入construction模块
    construction_spec = importlib.util.spec_from_file_location(
        "SSEPy.schemes.CJJ14.Pi2Lev.construction",
        r"D:\f_RAG\SSEPy\SSEPy\schemes\CJJ14\Pi2Lev\construction.py"
    )
    construction = importlib.util.module_from_spec(construction_spec)
    construction_spec.loader.exec_module(construction)
    Pi2Lev = construction.Pi2Lev
    
    # 尝试导入config模块
    config_spec = importlib.util.spec_from_file_location(
        "SSEPy.schemes.CJJ14.Pi2Lev.config",
        r"D:\f_RAG\SSEPy\SSEPy\schemes\CJJ14\Pi2Lev\config.py"
    )
    config = importlib.util.module_from_spec(config_spec)
    config_spec.loader.exec_module(config)
    DEFAULT_CONFIG = config.DEFAULT_CONFIG
    
    # 尝试导入structures模块
    structures_spec = importlib.util.spec_from_file_location(
        "SSEPy.schemes.CJJ14.Pi2Lev.structures",
        r"D:\f_RAG\SSEPy\SSEPy\schemes\CJJ14\Pi2Lev\structures.py"
    )
    structures = importlib.util.module_from_spec(structures_spec)
    structures_spec.loader.exec_module(structures)
    Pi2LevEncryptedDatabase = structures.Pi2LevEncryptedDatabase
    
    PI2LEV_AVAILABLE = True
    print("成功导入SSEPy Pi2Lev模块")
except Exception as e:
    print(f"警告：无法导入SSEPy模块，将使用模拟加密实现。错误信息：{e}")
    PI2LEV_AVAILABLE = False


class AESEncryptionManager:
    """AES-GCM加密管理器
    
    使用AES-GCM算法进行向量加密，提供安全的加密解密功能。
    注意：AES加密后向量完全失去语义相似性，需要先解密再计算相似度。
    """
    
    def __init__(self, user_key: Optional[str] = None):
        """初始化AES-GCM加密器

        Args:
            user_key: 用户私有密钥，用于派生AES密钥（可选）。

        如果未提供或无效，则尝试从环境变量 `ENCRYPTION_KEY_DEFAULT` 获取，
        若仍不可用则回退到兼容的默认值（仅测试/兼容，不推荐生产）。
        """
        # 容错：允许不提供 user_key
        if not user_key:
            user_key = os.environ.get('ENCRYPTION_KEY_DEFAULT', None)

        if not user_key or len(user_key) < 8:
            print("警告：提供的用户密钥缺失或长度不足，使用兼容默认密钥（仅测试/兼容）")
            user_key = "default_user_key_for_compatibility"

        self.user_key = user_key
        self.embedding_dim = 1024  # BGE-M3模型输出的向量维度
        
        # 从用户密钥派生AES密钥
        self._key = self._derive_key(user_key)
        
        # 初始化AES-GCM加密器
        self.aesgcm = AESGCM(self._key)
        
        # 初始化属性基加密管理器
        try:
            from access_policy.attribute_based_encryption import AttributeBasedEncryptionManager
            self.abe_manager = AttributeBasedEncryptionManager()
            self.abe_manager.setup()
        except Exception as e:
            print(f"[WARNING] 属性基加密管理器初始化失败，将使用模拟实现: {e}")
            self.abe_manager = None
        
        # 初始化Pi2Lev相关属性
        if PI2LEV_AVAILABLE:
            self.pi2lev = Pi2Lev(DEFAULT_CONFIG)
            self.pi2lev_key = self.pi2lev.KeyGen()
            self.encrypted_databases = {}
            self.encrypted_chunks = {}
        else:
            self.pi2lev = None
            self.pi2lev_key = None
            self.encrypted_databases = {}
            self.encrypted_chunks = {}
        
        # 初始化原有属性以保持兼容性
        self.vector_packager = None
        self.content_packager = None
        
        # 向量加密数据缓存（用于兼容性）
        self._encrypted_vector_cache = {}
    
    def _derive_key(self, password: str, salt: bytes = b'fixed_salt_for_vector_encryption') -> bytes:
        """从密码派生AES密钥
        
        Args:
            password: 用户密码
            salt: 盐值（固定值以确保一致性）
            
        Returns:
            bytes: 32字节的AES-256密钥
        """
        kdf = PBKDF2HMAC(
            algorithm=hashes.SHA256(),
            length=32,
            salt=salt,
            iterations=100000,
            backend=default_backend()
        )
        return kdf.derive(password.encode())
    
    def _vector_to_bytes(self, vector: np.ndarray) -> bytes:
        """将numpy数组转换为字节
        
        Args:
            vector: numpy数组
            
        Returns:
            bytes: 序列化后的字节数据
        """
        # 使用pickle序列化numpy数组
        return pickle.dumps(vector)
    
    def _bytes_to_vector(self, data: bytes) -> np.ndarray:
        """将字节转换回numpy数组
        
        Args:
            data: 字节数据
            
        Returns:
            np.ndarray: 反序列化后的numpy数组
        """
        # 使用pickle反序列化
        return pickle.loads(data)
    
    def encrypt_vector(self, vector: np.ndarray) -> Tuple[bytes, bytes]:
        """加密单个向量
        
        Args:
            vector: 要加密的向量，形状为[embedding_dim]
            
        Returns:
            Tuple[bytes, bytes]: (密文, tag)元组
            
        Raises:
            ValueError: 如果向量维度不匹配
            RuntimeError: 如果加密失败
        """
        if len(vector) != self.embedding_dim:
            raise ValueError(f"向量维度不匹配，期望{self.embedding_dim}，实际{len(vector)}")
        
        try:
            # 将向量转换为字节
            vector_bytes = self._vector_to_bytes(vector)
            
            # 生成随机nonce（12字节，AES-GCM推荐长度）
            nonce = os.urandom(12)
            
            # 使用AES-GCM加密
            ciphertext = self.aesgcm.encrypt(nonce, vector_bytes, None)
            
            # ciphertext已经包含tag，但为了兼容性，我们分离nonce和实际密文
            # AES-GCM的输出格式为：ciphertext + tag（16字节）
            # 我们将nonce和ciphertext+tag一起返回
            
            # 返回格式：nonce + ciphertext_with_tag
            # tag是最后16字节
            tag = ciphertext[-16:]
            actual_ciphertext = nonce + ciphertext[:-16]
            
            return actual_ciphertext, tag
        except Exception as e:
            raise RuntimeError(f"向量加密失败: {e}")
    
    def decrypt_vector(self, ciphertext: bytes, tag: bytes) -> np.ndarray:
        """解密单个向量
        
        Args:
            ciphertext: 密文（包含nonce）
            tag: 认证标签
            
        Returns:
            np.ndarray: 解密后的向量
            
        Raises:
            ValueError: 如果密文格式错误或认证失败
            RuntimeError: 如果解密失败
        """
        try:
            # 从密文中提取nonce（前12字节）
            if len(ciphertext) < 12:
                raise ValueError("密文长度不足，无法提取nonce")
            
            nonce = ciphertext[:12]
            actual_ciphertext = ciphertext[12:]
            
            # 重新组合为AES-GCM期望的格式：ciphertext + tag
            ciphertext_with_tag = actual_ciphertext + tag
            
            # 使用AES-GCM解密
            vector_bytes = self.aesgcm.decrypt(nonce, ciphertext_with_tag, None)
            
            # 将字节转换回向量
            vector = self._bytes_to_vector(vector_bytes)
            
            return vector
        except Exception as e:
            raise RuntimeError(f"向量解密失败: {e}")
    
    def encrypt_vectors(self, vectors: List[np.ndarray]) -> List[Tuple[bytes, bytes]]:
        """加密向量列表
        
        Args:
            vectors: 要加密的向量列表
            
        Returns:
            List[Tuple[bytes, bytes]]: (密文, tag)元组列表
            
        Raises:
            ValueError: 如果向量维度不匹配
        """
        encrypted_results = []
        
        for vector in vectors:
            encrypted_vector = self.encrypt_vector(vector)
            encrypted_results.append(encrypted_vector)
        
        return encrypted_results
    
    def decrypt_vectors(self, encrypted_data: List[Tuple[bytes, bytes]]) -> List[np.ndarray]:
        """解密向量列表
        
        Args:
            encrypted_data: 加密数据列表，每个元素为(密文, tag)元组
            
        Returns:
            List[np.ndarray]: 解密后的向量列表
            
        Raises:
            ValueError: 如果加密数据格式错误
        """
        decrypted_vectors = []
        
        for ciphertext, tag in encrypted_data:
            decrypted_vector = self.decrypt_vector(ciphertext, tag)
            decrypted_vectors.append(decrypted_vector)
        
        return decrypted_vectors
    
    def encrypt_contents(self, contents: List[str], access_policy: str = "default") -> List[str]:
        """加密文本内容
        
        Args:
            contents: 要加密的文本列表
            access_policy: 访问策略，默认为"default"
            
        Returns:
            List[str]: 加密后的文本ID列表
        """
        if not PI2LEV_AVAILABLE:
            # SSEPy不可用，使用模拟加密
            if self.abe_manager:
                return [self.abe_manager.encrypt(content, access_policy) for content in contents]
            else:
                return [f"[ENCRYPTED]{content}[/ENCRYPTED]" for content in contents]
        
        encrypted_results = []
        
        for content in contents:
            # 1. 分割文本为块（统一使用项目配置 CHUNK_SIZE）
            chunks = self._split_text(content, chunk_size=CHUNK_SIZE)
            
            # 2. 构建关键词-文本块映射
            keyword_chunk_map = {}
            current_chunks = {}
            
            for idx, chunk in enumerate(chunks):
                # 生成唯一标识符并保证固定长度以匹配 Pi2Lev 的 param_identifier_size
                raw_id = (str(uuid.uuid4()) + f"_{idx}").encode()
                if hasattr(self, 'pi2lev') and self.pi2lev is not None:
                    identifier_size = getattr(self.pi2lev.config, 'param_identifier_size', 16)
                else:
                    identifier_size = 16
                # 使用 sha256 摘要并截断/填充到 identifier_size
                digest = hashlib.sha256(raw_id).digest()
                chunk_id = digest[:identifier_size]

                # 提取关键词（字符串形式），并规范化为 bytes
                keywords = self._extract_keywords(chunk)

                # 加密文本块内容
                encrypted_chunk = self.pi2lev.config.ske.Encrypt(self.pi2lev_key.K, chunk.encode())
                
                # 使用属性基加密对文本块进行二次加密
                if self.abe_manager:
                    # 将加密后的字节转换为字符串
                    encrypted_chunk_str = encrypted_chunk.hex()
                    # 使用属性基加密二次加密
                    abe_encrypted_chunk = self.abe_manager.encrypt(encrypted_chunk_str, access_policy)
                    # 保存二次加密后的文本块
                    current_chunks[chunk_id] = abe_encrypted_chunk
                else:
                    # 直接保存加密后的文本块
                    current_chunks[chunk_id] = encrypted_chunk

                # 使用属性基加密对关键词进行加密
                for keyword in keywords:
                    if isinstance(keyword, str):
                        keyword_str = keyword
                        # 使用属性基加密关键词
                        if self.abe_manager:
                            encrypted_keyword = self.abe_manager.encrypt(keyword_str, access_policy)
                            # 属性基加密返回字典，需要转换为字节
                            if isinstance(encrypted_keyword, dict):
                                # 将字典转换为JSON字符串再编码
                                import json
                                keyword_bytes = json.dumps(encrypted_keyword).encode('utf-8')
                            else:
                                keyword_bytes = str(encrypted_keyword).encode('utf-8')
                        else:
                            keyword_bytes = keyword_str.encode('utf-8')
                    else:
                        # keyword已经是字节或可转换为字节的类型
                        if isinstance(keyword, bytes):
                            keyword_bytes = keyword
                        else:
                            keyword_bytes = str(keyword).encode('utf-8')
                    
                    if keyword_bytes not in keyword_chunk_map:
                        keyword_chunk_map[keyword_bytes] = []
                    keyword_chunk_map[keyword_bytes].append(chunk_id)
            
            # 3. 使用Pi2Lev加密关键词索引
            encrypted_db = self.pi2lev.EDBSetup(self.pi2lev_key, keyword_chunk_map)
            
            # 4. 保存加密结果，包含访问策略
            result_id = str(uuid.uuid4())
            self.encrypted_databases[result_id] = {
                "encrypted_db": encrypted_db,
                "access_policy": access_policy
            }
            self.encrypted_chunks[result_id] = current_chunks
            
            encrypted_results.append(result_id)
        
        return encrypted_results
    
    def decrypt_contents(self, encrypted_contents: List[str], user_key_id: Optional[str] = None) -> List[str]:
        """解密文本内容
        
        Args:
            encrypted_contents: 要解密的文本ID列表
            user_key_id: 用户密钥标识符，用于属性基解密
            
        Returns:
            List[str]: 解密后的文本列表
        """
        if not PI2LEV_AVAILABLE:
            # SSEPy不可用，使用模拟解密
            if self.abe_manager and user_key_id:
                # 使用属性基解密
                decrypted_results = []
                for encrypted_content in encrypted_contents:
                    try:
                        decrypted_content = self.abe_manager.decrypt(encrypted_content, user_key_id)
                        decrypted_results.append(decrypted_content)
                    except Exception as e:
                        print(f"属性基解密失败: {e}")
                        decrypted_results.append("")
                return decrypted_results
            else:
                return [content.replace("[ENCRYPTED]", "").replace("[/ENCRYPTED]", "") for content in encrypted_contents]
        
        decrypted_results = []
        
        for result_id in encrypted_contents:
            if result_id not in self.encrypted_databases or result_id not in self.encrypted_chunks:
                decrypted_results.append("")
                continue
            
            # 获取加密数据
            encrypted_db = self.encrypted_databases[result_id]
            encrypted_chunks = self.encrypted_chunks[result_id]
            
            # 从encrypted_db中提取访问策略（如果是字典形式）
            if isinstance(encrypted_db, dict):
                access_policy = encrypted_db.get("access_policy", "default")
                actual_encrypted_db = encrypted_db.get("encrypted_db", encrypted_db)
            else:
                access_policy = "default"
                actual_encrypted_db = encrypted_db
            
            # 解密所有文本块
            decrypted_chunks = []
            for chunk_id, encrypted_chunk in encrypted_chunks.items():
                # 检查是否是属性基加密的文本块
                if self.abe_manager and isinstance(encrypted_chunk, dict) and "ciphertext" in encrypted_chunk:
                    # 使用属性基解密
                    try:
                        # 使用属性基解密获取加密后的字节字符串
                        encrypted_chunk_str = self.abe_manager.decrypt(encrypted_chunk, user_key_id)
                        # 将十六进制字符串转换回字节
                        encrypted_chunk_bytes = bytes.fromhex(encrypted_chunk_str)
                        # 使用原始密钥解密
                        decrypted_chunk = self.pi2lev.config.ske.Decrypt(self.pi2lev_key.K, encrypted_chunk_bytes)
                    except Exception as e:
                        print(f"属性基解密失败: {e}")
                        continue
                else:
                    # 直接使用原始密钥解密
                    decrypted_chunk = self.pi2lev.config.ske.Decrypt(self.pi2lev_key.K, encrypted_chunk)
                
                decrypted_chunks.append(decrypted_chunk.decode())
            
            # 合并文本块
            merged_text = "".join(decrypted_chunks)
            decrypted_results.append(merged_text)
        
        return decrypted_results
    
    def search_encrypted_contents(self, encrypted_content_id: str, keywords: List[str], user_key_id: Optional[str] = None) -> str:
        """搜索加密文本内容
        
        Args:
            encrypted_content_id: 加密内容的ID
            keywords: 搜索关键词列表
            user_key_id: 用户密钥标识符，用于属性基解密
            
        Returns:
            str: 匹配的解密文本内容
        """
        if not PI2LEV_AVAILABLE:
            return ""
        
        if encrypted_content_id not in self.encrypted_databases or encrypted_content_id not in self.encrypted_chunks:
            return ""
        
        encrypted_db = self.encrypted_databases[encrypted_content_id]
        encrypted_chunks = self.encrypted_chunks[encrypted_content_id]
        
        # 从encrypted_db中提取访问策略（如果是字典形式）
        if isinstance(encrypted_db, dict):
            access_policy = encrypted_db.get("access_policy", "default")
            actual_encrypted_db = encrypted_db.get("encrypted_db", encrypted_db)
        else:
            access_policy = "default"
            actual_encrypted_db = encrypted_db
        
        all_matched_chunk_ids = set()
        
        # 搜索每个关键词
        for keyword in keywords:
            # 使用属性基加密关键词（如果需要）
            if self.abe_manager and user_key_id:
                # 尝试使用属性基加密关键词进行搜索
                try:
                    # 生成加密关键词
                    encrypted_keyword = self.abe_manager.encrypt(keyword, access_policy)
                    # 将加密关键词转换为字节
                    keyword_bytes = str(encrypted_keyword).encode()
                except Exception as e:
                    print(f"属性基加密关键词失败: {e}")
                    keyword_bytes = keyword.encode()
            else:
                keyword_bytes = keyword.encode()
            
            # 生成陷门
            token = self.pi2lev.TokenGen(self.pi2lev_key, keyword_bytes)
            # 搜索
            result = self.pi2lev.Search(actual_encrypted_db, token)
            # 获取匹配的块ID
            matched_chunk_ids = result.get_result_list()
            all_matched_chunk_ids.update(matched_chunk_ids)
        
        # 解密匹配的块
        matched_chunks = []
        for chunk_id in all_matched_chunk_ids:
            if chunk_id in encrypted_chunks:
                encrypted_chunk = encrypted_chunks[chunk_id]
                
                # 检查是否是属性基加密的文本块
                if self.abe_manager and user_key_id and isinstance(encrypted_chunk, dict) and "ciphertext" in encrypted_chunk:
                    # 使用属性基解密
                    try:
                        # 使用属性基解密获取加密后的字节字符串
                        encrypted_chunk_str = self.abe_manager.decrypt(encrypted_chunk, user_key_id)
                        # 将十六进制字符串转换回字节
                        encrypted_chunk_bytes = bytes.fromhex(encrypted_chunk_str)
                        # 使用原始密钥解密
                        decrypted_chunk = self.pi2lev.config.ske.Decrypt(self.pi2lev_key.K, encrypted_chunk_bytes)
                    except Exception as e:
                        print(f"属性基解密失败: {e}")
                        continue
                else:
                    # 直接使用原始密钥解密
                    decrypted_chunk = self.pi2lev.config.ske.Decrypt(self.pi2lev_key.K, encrypted_chunk)
                
                matched_chunks.append(decrypted_chunk.decode())
        
        return "".join(matched_chunks)
    
    def _split_text(self, text: str, chunk_size: int = None) -> List[str]:
        """语义感知文本分块 —— 优先段落 → 句子 → 固定窗口

        使用 SemanticChunker 实现三级切分策略：
        ① 按 \\n\\n 段落边界切分
        ② 段落过长 → 按中英文标点 (。！？.!?\\n) 分句
        ③ 单句仍超长 → 固定窗口滑动 (带 overlap)

        Args:
            text: 要分块的文本
            chunk_size: 每个块的目标大小（None=使用项目配置 CHUNK_SIZE）

        Returns:
            List[str]: 语义分块后的文本块列表
        """
        if not text or not text.strip():
            return []
        if chunk_size is None:
            chunk_size = CHUNK_SIZE

        try:
            from asset_upload_pipeline import SemanticChunker
            # overlap 取 chunk_size 的 1/8，保证块间平滑过渡
            overlap = max(20, chunk_size // 8)
            chunker = SemanticChunker(chunk_size=chunk_size, overlap=overlap)
            return chunker.chunk(text)
        except Exception as e:
            print(f"[WARN] SemanticChunker 不可用，回退到 document_processor: {e}")
            try:
                from document_processor import document_processor
                return document_processor._semantic_chunking(text, chunk_size, max(10, chunk_size // 10))
            except Exception as e2:
                print(f"[WARN] document_processor 也不可用，使用固定窗口切分: {e2}")
                chunks = []
                for i in range(0, len(text), chunk_size):
                    chunks.append(text[i:i + chunk_size])
                return chunks

    def _extract_keywords(self, text: str, extractor_type: str = 'tfidf', use_synonyms: bool = True) -> List[str]:
        """从文本提取关键词 —— jieba 分词 + TF-IDF 权重 + 近义词扩展

        提取流程:
         ① jieba 中文分词 (HMM 模式)
         ② sklearn TfidfVectorizer 计算词权重 (max_df=1.0, ngram 1-2, max_features 5000)
         ③ 过滤标点/特殊符号/停用词/单字词
         ④ TF-IDF 权重降序 + 可选近义词扩展 (×0.8 权重)
         ⑤ 取 TOP-10 关键词返回

        Args:
            text: 要提取关键词的文本
            extractor_type: 提取器类型:
                - 'tfidf':    TF-IDF 提取器 (默认)
                - 'textrank': TextRank 提取器 (预留)
                - 'word2vec': Word2Vec 词聚类提取器 (使用预训练模型)
            use_synonyms: 是否启用近义词匹配扩展

        Returns:
            List[str]: 关键词字符串列表 (最多 10 个)
        """
        if not text or not isinstance(text, str) or not text.strip():
            return []

        # --- 策略 1: Word2Vec 词向量模式 ---
        if extractor_type == 'word2vec':
            try:
                from keyword_extraction.extractor import KeywordExtractor
                ke = KeywordExtractor(
                    tokenizer_type='jieba',
                    use_synonyms=use_synonyms,
                    use_vector_similarity=True,
                    vector_topn=3,
                    vector_model_path='models/word2vec.model',
                    vector_model_type='word2vec',
                )
                return ke.extract_keywords(text, max_keywords=10)
            except Exception as e:
                print(f"[WARN] Word2Vec 模型不可用，回退到 TF-IDF: {e}")
                extractor_type = 'tfidf'  # 回退

        # --- 策略 2: KeywordExtractor (max_df=1.0, 正确处理单文档) ---
        if extractor_type in ('tfidf', 'textrank', 'traditional'):
            try:
                from keyword_extraction.extractor import KeywordExtractor
                ke = KeywordExtractor(
                    tokenizer_type='jieba',
                    use_synonyms=use_synonyms,
                    use_vector_similarity=False,
                )
                return ke.extract_keywords(text, max_keywords=10)
            except Exception as e:
                print(f"[WARN] KeywordExtractor 不可用，尝试 TFIDFExtractor: {e}")

        # --- 策略 3: TFIDFExtractor 直接调用 ---
        try:
            from keyword_extraction.tfidf_extractor import TFIDFExtractor
            import unicodedata

            extractor = TFIDFExtractor(use_synonyms=use_synonyms)
            # 修复单文档 max_df 问题：临时将 max_df 设为 1.0
            from sklearn.feature_extraction.text import TfidfVectorizer
            extractor.tfidf_vectorizer = TfidfVectorizer(
                tokenizer=extractor._tokenize,
                max_df=1.0,  # 单文档场景下允许所有词
                min_df=1,
                ngram_range=(1, 2),
                max_features=5000,
            )

            kw_tuples = extractor.extract_keywords(text, max_keywords=10)
            keywords = [kw[0] for kw in kw_tuples if kw[0] and len(kw[0]) > 1]
            return keywords[:10]
        except Exception as e:
            print(f"[WARN] TFIDFExtractor 也不可用: {e}")

        # --- 策略 4: 最终回退 (空格分词) ---
        try:
            words = text.split()
            stop_words = {
                "的", "了", "是", "在", "我", "有", "和", "就", "不", "人", "都",
                "一", "一个", "上", "也", "很", "到", "说", "要", "去", "你", "会",
                "着", "没有", "看", "好", "自己", "这", "那", "们", "来", "又", "里"
            }
            seen = set()
            keywords = []
            for w in words:
                w = w.strip()
                if w and len(w) > 1 and w not in stop_words and w not in seen:
                    seen.add(w)
                    keywords.append(w)
                    if len(keywords) >= 10:
                        break
            return keywords
        except Exception:
            return text.split()[:10]
    
    def persist_encrypted(self, result_id: str, directory: str) -> Tuple[str, str]:
        """持久化加密数据到磁盘
        
        Args:
            result_id: 结果ID
            directory: 存储目录
            
        Returns:
            Tuple[str, str]: (edb_path, chunks_path) 文件路径元组
            
        Raises:
            KeyError: 如果result_id不存在
            IOError: 如果写入失败
        """
        os.makedirs(directory, exist_ok=True)
        if result_id not in self.encrypted_databases or result_id not in self.encrypted_chunks:
            raise KeyError(f"No such encrypted result: {result_id}")

        edb = self.encrypted_databases[result_id]
        chunks = self.encrypted_chunks[result_id]

        # Save EDB
        edb_path = os.path.join(directory, f"{result_id}_edb.bin")
        try:
            with open(edb_path, 'wb') as f:
                # Pi2LevEncryptedDatabase provides serialize() returning bytes
                if hasattr(edb, 'serialize'):
                    f.write(edb.serialize())
                else:
                    # Fallback: pickle
                    f.write(pickle.dumps(edb))
        except Exception as e:
            raise IOError(f"Failed to write EDB to {edb_path}: {e}")

        # Save chunks (use hex string for keys)
        chunks_path = os.path.join(directory, f"{result_id}_chunks.pkl")
        try:
            serializable = {chunk_id.hex(): chunk_bytes for chunk_id, chunk_bytes in chunks.items()}
            with open(chunks_path, 'wb') as f:
                pickle.dump(serializable, f)
        except Exception as e:
            raise IOError(f"Failed to write chunks to {chunks_path}: {e}")

        return edb_path, chunks_path

    def load_encrypted(self, result_id: str, directory: str) -> bool:
        """从磁盘加载加密数据到内存
        
        Args:
            result_id: 结果ID
            directory: 存储目录
            
        Returns:
            bool: 是否成功加载
            
        Raises:
            FileNotFoundError: 如果文件不存在
            IOError: 如果读取失败
        """
        edb_path = os.path.join(directory, f"{result_id}_edb.bin")
        chunks_path = os.path.join(directory, f"{result_id}_chunks.pkl")
        if not os.path.exists(edb_path) or not os.path.exists(chunks_path):
            raise FileNotFoundError("Persisted EDB or chunks not found")

        # Load EDB
        try:
            with open(edb_path, 'rb') as f:
                data = f.read()
                # Try to deserialize using Pi2LevEncryptedDatabase if available
                if PI2LEV_AVAILABLE and 'Pi2LevEncryptedDatabase' in globals():
                    try:
                        edb = Pi2LevEncryptedDatabase.deserialize(data, getattr(self.pi2lev, 'config', None))
                    except Exception:
                        edb = pickle.loads(data)
                else:
                    edb = pickle.loads(data)
        except Exception as e:
            raise IOError(f"Failed to load EDB from {edb_path}: {e}")

        # Load chunks
        try:
            with open(chunks_path, 'rb') as f:
                serializable = pickle.load(f)
            chunks = {bytes.fromhex(k): v for k, v in serializable.items()}
        except Exception as e:
            raise IOError(f"Failed to load chunks to {chunks_path}: {e}")

        # Store in memory
        self.encrypted_databases[result_id] = edb
        self.encrypted_chunks[result_id] = chunks
        return True


# 保留旧类名以保持兼容性
class EncryptionManager(AESEncryptionManager):
    """加密解密管理器（兼容旧接口）
    
    注意：此类已使用AES-GCM替代正交矩阵加密。
    向量加密后完全失去语义相似性，需要先解密再计算相似度。
    """
    
    def __init__(self, user_key: Optional[str] = None):
        """初始化加密管理器
        
        Args:
            user_key: 用户私有密钥，如果为None则使用默认密钥
        """
        if user_key is None:
            user_key = "default_user_key_for_compatibility"
        
        super().__init__(user_key)
        
        # 保留正交矩阵属性以保持兼容性（但不使用）
        self.orthogonal_matrix = None
        
        # 初始化向量加密相关属性
        self.embedding_dim = 1024
    
    def encrypt_vectors(self, vectors: List[Any]) -> List[List[float]]:
        """加密向量列表（兼容旧接口）
        
        注意：此方法返回的是加密后的向量列表，但AES加密后的向量无法直接计算相似度。
        为了保持兼容性，此方法返回原始向量（模拟加密）。
        
        Args:
            vectors: 要加密的向量列表
            
        Returns:
            List[List[float]]: 加密后的向量列表（实际返回原始向量）
        """
        # 为了保持兼容性，这里返回原始向量
        # 实际应用中应该使用新的encrypt_vectors方法
        print("警告：使用旧接口encrypt_vectors，向量未真正加密")
        return vectors
    
    def decrypt_vectors(self, encrypted_vectors: List[Any]) -> List[List[float]]:
        """解密向量列表（兼容旧接口）
        
        Args:
            encrypted_vectors: 要解密的向量列表
            
        Returns:
            List[List[float]]: 解密后的向量列表
        """
        # 为了保持兼容性，这里直接返回输入
        print("警告：使用旧接口decrypt_vectors，向量未真正解密")
        return encrypted_vectors


# 创建全局加密管理器实例（使用默认密钥）
encryption_manager = EncryptionManager()
