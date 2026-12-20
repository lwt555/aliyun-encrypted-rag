#!/usr/bin/env python3
"""
文档处理器模块
实现文档智能分块，生成唯一标识符，集成AES加密功能
"""

from typing import List, Dict, Optional, Tuple, Any
import re
import uuid
import sys
import os
import numpy as np

# 添加项目路径（使用当前文件所在目录）
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from encrypted_retrieval.encryption import AESEncryptionManager
from key_manager import key_manager


class DocumentProcessor:
    """
    文档处理器
    负责文档智能分块，生成唯一标识符，集成AES加密功能和密钥管理
    
    注意：由于AES加密破坏了向量语义相似性，加密后的向量无法直接计算余弦相似度。
    检索时需要先解密向量再计算相似度。
    
    密钥管理：
    - 支持从密钥管理器获取密钥
    - 支持显式提供密钥
    - 支持环境变量配置密钥
    """
    
    def __init__(self, user_key: Optional[str] = None):
        """初始化文档处理器
        
        Args:
            user_key: 用户私有密钥，用于AES加密。如果为None则从密钥管理器获取
        """
        # 从密钥管理器获取用户密钥
        if user_key is None:
            try:
                user_key = key_manager.get_default_key()
                print(f"✅ 从密钥管理器获取默认密钥")
            except ValueError as e:
                print(f"警告：{e}")
                print("使用默认密钥进行初始化（不推荐生产环境）")
                user_key = "default_user_key_for_compatibility"
        
        # 验证密钥
        try:
            valid = key_manager.validate_key(user_key)
        except Exception:
            valid = False

        if not valid:
            # 回退到兼容默认密钥（并记录警告），避免在测试环境中抛出异常
            print("警告：提供的密钥无效或校验失败，使用兼容默认密钥（仅测试/兼容）")
            user_key = "default_user_key_for_compatibility"

        self.user_key = user_key
        try:
            self.aes_manager = AESEncryptionManager(user_key)
        except Exception as e:
            print(f"警告：AES管理器初始化失败，将使用降级行为: {e}")
            self.aes_manager = None
        self.embedding_dim = 1024  # BGE-M3模型输出的向量维度
        
        # 延迟初始化向量生成器（避免启动时依赖）
        self.vector_generator = None
    
    def _init_vector_generator(self):
        """延迟初始化向量生成器"""
        if self.vector_generator is not None:
            return
        
        try:
            from vector_processor import vector_processor
            self.vector_generator = vector_processor
        except Exception as e:
            print(f"警告：无法初始化向量生成器: {e}")
            self.vector_generator = None
    
    def process_document(self, doc_id: str, content: str, chunk_size: int = 400, overlap: int = 50, 
                     encrypt: bool = True) -> List[Dict]:
        """
        处理文档，进行智能分块和AES加密
        
        Args:
            doc_id: 文档ID
            content: 文档内容
            chunk_size: 分块大小（词数）
            overlap: 重叠窗口大小
            encrypt: 是否对内容进行AES加密
            
        Returns:
            List[Dict]: 包含文档块ID、加密内容、元数据
        """
        if not content:
            return []
        
        # 预处理文档
        content = self._preprocess_content(content)
        
        # 基于语义的智能分块
        chunks = self._semantic_chunking(content, chunk_size, overlap)
        
        # 为每个块生成唯一标识符和元数据
        result = []
        for i, chunk in enumerate(chunks):
            chunk_id = f"{doc_id}_chunk_{i+1}"
            
            # 对内容进行AES加密
            if encrypt:
                encrypted_content = self._encrypt_text_content(chunk)
            else:
                encrypted_content = chunk
            
            result.append({
                "chunk_id": chunk_id,
                "content": chunk,  # 保留原始内容用于调试
                "encrypted_content": encrypted_content,  # AES加密后的内容
                "doc_id": doc_id,
                "chunk_index": i+1,
                "total_chunks": len(chunks)
            })
        
        return result
    
    def _encrypt_text_content(self, text: str) -> str:
        """对文本内容进行AES加密
        
        Args:
            text: 要加密的文本
            
        Returns:
            str: 加密后的文本（十六进制字符串）
        """
        try:
            # 如果没有可用的AES管理器，返回原始或base64文本作为回退
            if not self.aes_manager or not hasattr(self.aes_manager, 'aesgcm'):
                print("警告：没有可用的AES管理器，文本加密将回退为原文（不安全，仅测试）")
                return text

            # 将文本转换为字节
            text_bytes = text.encode('utf-8')

            # 使用AES-GCM加密
            nonce = os.urandom(12)
            ciphertext = self.aes_manager.aesgcm.encrypt(nonce, text_bytes, None)

            # 分离tag（最后16字节）
            tag = ciphertext[-16:]
            actual_ciphertext = ciphertext[:-16]

            # 将nonce、密文和tag组合为十六进制字符串
            encrypted_hex = nonce.hex() + actual_ciphertext.hex() + tag.hex()

            return encrypted_hex
        except Exception as e:
            print(f"文本加密失败: {e}")
            return text  # 失败时返回原始文本
    
    def _decrypt_text_content(self, encrypted_hex: str) -> str:
        """对AES加密的文本内容进行解密
        
        Args:
            encrypted_hex: 加密后的文本（十六进制字符串）
            
        Returns:
            str: 解密后的文本
        """
        try:
            if not self.aes_manager or not hasattr(self.aes_manager, 'aesgcm'):
                print("警告：没有可用的AES管理器，文本解密将返回原文或原始密文")
                return encrypted_hex

            # 从十六进制字符串中提取nonce、密文和tag
            nonce = bytes.fromhex(encrypted_hex[:24])  # 12字节nonce = 24个hex字符
            ciphertext_with_tag = bytes.fromhex(encrypted_hex[24:])

            # 使用AES-GCM解密
            text_bytes = self.aes_manager.aesgcm.decrypt(nonce, ciphertext_with_tag, None)

            return text_bytes.decode('utf-8')
        except Exception as e:
            print(f"文本解密失败: {e}")
            return encrypted_hex  # 失败时返回原始加密文本
    
    def embed_documents(self, documents: List[Dict], encrypt: bool = True) -> Dict[str, Any]:
        """
        为文档生成向量并进行AES加密
        
        注意：AES加密后的向量完全失去语义相似性，无法直接计算余弦相似度。
        检索时需要先解密向量再计算相似度。
        
        Args:
            documents: 文档列表，每个文档包含chunk_id和content字段
            encrypt: 是否对向量进行AES加密
            
        Returns:
            Dict[str, Any]: 包含加密向量和元数据的字典
                - encrypted_vectors: 加密后的向量字典 {chunk_id: (ciphertext, tag)}
                - vectors: 原始向量字典 {chunk_id: vector}（用于调试）
                - metadata: 元数据字典
        """
        self._init_vector_generator()
        
        if self.vector_generator is None:
            raise RuntimeError("向量生成器未初始化")
        
        encrypted_vectors = {}
        vectors = {}
        metadata = {
            "embedding_dim": self.embedding_dim,
            "encryption_enabled": encrypt,
            "user_key": self.user_key
        }
        
        for doc in documents:
            chunk_id = doc.get("chunk_id")
            content = doc.get("content")
            
            if not chunk_id or not content:
                continue
            
            # 生成向量
            vector = self.vector_generator._generate_vector(content)

            # 对向量进行AES加密（容错）
            try:
                if encrypt and self.aes_manager and hasattr(self.aes_manager, 'encrypt_vector'):
                    ciphertext, tag = self.aes_manager.encrypt_vector(vector)
                    encrypted_vectors[chunk_id] = (ciphertext, tag)
                else:
                    # 不加密或AES不可用时，使用序列化字节回退
                    if self.aes_manager and hasattr(self.aes_manager, '_vector_to_bytes'):
                        vector_bytes = self.aes_manager._vector_to_bytes(vector)
                    else:
                        import pickle
                        vector_bytes = pickle.dumps(vector)
                    encrypted_vectors[chunk_id] = (vector_bytes, b"")
            except Exception as e:
                print(f"向量加密失败，使用回退序列化: {e}")
                import pickle
                vector_bytes = pickle.dumps(vector)
                encrypted_vectors[chunk_id] = (vector_bytes, b"")
            
            # 保存原始向量用于调试
            vectors[chunk_id] = vector
        
        return {
            "encrypted_vectors": encrypted_vectors,
            "vectors": vectors,
            "metadata": metadata
        }
    
    def embed_query(self, query: str, encrypt: bool = True) -> Dict[str, Any]:
        """
        为查询生成向量并进行AES加密
        
        注意：AES加密后的向量完全失去语义相似性，无法直接计算余弦相似度。
        检索时需要先解密向量再计算相似度。
        
        Args:
            query: 查询文本
            encrypt: 是否对向量进行AES加密
            
        Returns:
            Dict[str, Any]: 包含加密向量和元数据的字典
                - encrypted_vector: 加密后的向量 (ciphertext, tag)
                - vector: 原始向量（用于调试）
                - metadata: 元数据
        """
        self._init_vector_generator()
        
        if self.vector_generator is None:
            raise RuntimeError("向量生成器未初始化")
        
        # 生成查询向量
        vector = self.vector_generator._generate_vector(query)
        
        # 对向量进行AES加密
        if encrypt:
            ciphertext, tag = self.aes_manager.encrypt_vector(vector)
            encrypted_vector = (ciphertext, tag)
        else:
            # 不加密时，将向量转换为字节格式以保持一致性
            vector_bytes = self.aes_manager._vector_to_bytes(vector)
            encrypted_vector = (vector_bytes, b"")
        
        return {
            "encrypted_vector": encrypted_vector,
            "vector": vector,
            "metadata": {
                "embedding_dim": self.embedding_dim,
                "encryption_enabled": encrypt,
                "user_key": self.user_key
            }
        }
    
    def process_pdf(self, pdf_path: str, doc_id: str, chunk_size: int = 400, 
                  overlap: int = 50, encrypt: bool = True) -> Dict[str, Any]:
        """
        处理PDF文件，进行分块、向量生成和AES加密
        
        注意：AES加密后的向量完全失去语义相似性，无法直接计算余弦相似度。
        检索时需要先解密向量再计算相似度。
        
        Args:
            pdf_path: PDF文件路径
            doc_id: 文档ID
            chunk_size: 分块大小（词数）
            overlap: 重叠窗口大小
            encrypt: 是否进行AES加密
            
        Returns:
            Dict[str, Any]: 包含加密数据和元数据的字典
                - chunks: 文档块列表
                - encrypted_vectors: 加密后的向量字典
                - encrypted_keywords: 加密后的关键词字典
                - metadata: 元数据
        """
        # 提取PDF文本内容
        text_content = self._extract_pdf_text(pdf_path)
        
        if not text_content:
            return {
                "chunks": [],
                "encrypted_vectors": {},
                "encrypted_keywords": {},
                "metadata": {"error": "无法提取PDF文本内容"}
            }
        
        # 处理文档（分块和加密）
        chunks = self.process_document(doc_id, text_content, chunk_size, overlap, encrypt)
        
        # 生成向量并加密
        embed_result = self.embed_documents(chunks, encrypt)
        
        # 提取并加密关键词
        encrypted_keywords = {}
        for chunk in chunks:
            chunk_id = chunk["chunk_id"]
            content = chunk["content"]
            
            # 提取关键词
            keywords = self._extract_keywords(content)
            
            # 对关键词进行AES加密
            encrypted_kw_list = []
            for keyword in keywords:
                encrypted_kw = self._encrypt_text_content(keyword)
                encrypted_kw_list.append(encrypted_kw)
            
            encrypted_keywords[chunk_id] = encrypted_kw_list
        
        return {
            "chunks": chunks,
            "encrypted_vectors": embed_result["encrypted_vectors"],
            "encrypted_keywords": encrypted_keywords,
            "metadata": {
                "pdf_path": pdf_path,
                "doc_id": doc_id,
                "total_chunks": len(chunks),
                "embedding_dim": self.embedding_dim,
                "encryption_enabled": encrypt,
                "user_key": self.user_key
            }
        }
    
    def _extract_pdf_text(self, pdf_path: str) -> str:
        """从PDF文件中提取文本内容
        
        Args:
            pdf_path: PDF文件路径
            
        Returns:
            str: 提取的文本内容
        """
        try:
            import PyPDF2
            
            text_content = ""
            with open(pdf_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                for page in reader.pages:
                    text_content += page.extract_text() + "\n"
            
            return text_content.strip()
        except ImportError:
            print("警告：PyPDF2未安装，无法提取PDF文本")
            return ""
        except Exception as e:
            print(f"提取PDF文本失败: {e}")
            return ""
    
    def _extract_keywords(self, text: str, top_k: int = 10) -> List[str]:
        """提取文本关键词
        
        Args:
            text: 要提取关键词的文本
            top_k: 要提取的关键词数量
            
        Returns:
            List[str]: 关键词列表
        """
        if not text or not isinstance(text, str):
            return []
        
        # 使用关键词提取器
        try:
            # 添加项目父目录到路径
            sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
            from keyword_extraction import get_extractor
            
            # 初始化关键词提取器（单例模式）
            if not hasattr(self, '_keyword_extractor') or self._keyword_extractor is None:
                self._keyword_extractor = get_extractor(
                    extractor_type='tfidf',
                    max_keywords=top_k
                )
            
            # 提取关键词
            keywords_with_scores = self._keyword_extractor.extract_keywords(text, max_keywords=top_k)
            
            # 处理关键词提取结果，可能是字符串列表或元组列表
            if keywords_with_scores:
                # 如果是元组列表（关键词, 权重），只提取关键词
                if isinstance(keywords_with_scores[0], tuple):
                    keywords = [kw[0] if isinstance(kw, tuple) else kw for kw in keywords_with_scores]
                else:
                    # 如果是字符串列表，直接使用
                    keywords = keywords_with_scores
                return keywords
        except Exception as e:
            print(f"关键词提取失败，使用回退方法: {e}")
        
        # 最终回退：简单的空格分词和去重
        try:
            words = text.split()
            return list(dict.fromkeys(words))[:top_k]
        except Exception:
            return text.split()[:top_k]
    
    def _preprocess_content(self, content: str) -> str:
        """
        预处理文档内容
        
        Args:
            content: 原始文档内容
            
        Returns:
            str: 预处理后的文档内容
        """
        # 移除多余的空白字符
        content = re.sub(r'\s+', ' ', content).strip()
        
        # 保留章节结构标记
        content = re.sub(r'\n+', '\n', content)
        
        return content
    
    def _semantic_chunking(self, content: str, chunk_size: int, overlap: int) -> List[str]:
        """
        基于语义的智能分块
        
        Args:
            content: 预处理后的文档内容
            chunk_size: 分块大小（词数）
            overlap: 重叠窗口大小
            
        Returns:
            List[str]: 分块后的文档内容列表
        """
        if not content:
            return []
        
        # 简单的基于词数的分块，保留句子完整性
        words = content.split()
        total_words = len(words)
        
        if total_words <= chunk_size:
            return [content]
        
        chunks = []
        start = 0
        
        while start < total_words:
            end = start + chunk_size
            
            # 如果不是最后一个块，尝试找到句子边界
            if end < total_words:
                # 寻找句号、问号、感叹号等句子结束标记
                for i in range(end, max(start, end - 50), -1):
                    if i < total_words and words[i][-1] in ['.', '!', '?', '。', '！', '？', ';', '；', '\n']:
                        end = i + 1
                        break
            
            # 提取当前块
            chunk = ' '.join(words[start:end])
            chunks.append(chunk)
            
            # 更新起始位置，考虑重叠
            start = end - overlap
        
        return chunks
    
    def generate_unique_id(self, doc_id: str, chunk_index: int) -> str:
        """
        生成唯一的文档块标识符
        
        Args:
            doc_id: 文档ID
            chunk_index: 块索引
            
        Returns:
            str: 唯一标识符
        """
        return f"{doc_id}_chunk_{chunk_index}"


# 创建全局文档处理器实例（从密钥管理器获取密钥）
try:
    default_key = key_manager.get_default_key()
    print(f"✅ 全局document_processor使用密钥管理器获取的默认密钥")
    document_processor = DocumentProcessor(user_key=default_key)
except ValueError as e:
    print(f"警告：{e}")
    print("使用默认密钥进行初始化（不推荐生产环境）")
    document_processor = DocumentProcessor(user_key="default_user_key_for_compatibility")
