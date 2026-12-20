from encrypted_retrieval.document_processor import document_processor
from encrypted_retrieval.encryption import encryption_manager, AESEncryptionManager
from encrypted_retrieval.vector_db import VectorDBManager
from typing import Optional, List, Dict, Any

class RAGQA:
    """RAG问答模块，负责用户问题处理、加密搜索和解密生成回答
    
    支持两种模式：
    1. 服务端模式：服务端完成所有检索、解密和答案生成
    2. 客户端重排序模式：服务端提供加密聚类块，客户端进行解密和重排序
    """
    
    def __init__(self, user_key: Optional[str] = None, 
                 enable_client_reranking: bool = False,
                 rerank_api_key: Optional[str] = None,
                 rerank_model_name: str = "qwen3-rerank"):
        """初始化RAG问答模块
        
        Args:
            user_key: 用户私有AES密钥（用于客户端重排序模式）
            enable_client_reranking: 是否启用客户端重排序模式
            rerank_api_key: 重排API密钥（用于客户端Reranker）
            rerank_model_name: 重排模型名称
        """
        self.vector_db = VectorDBManager()
        self.user_key = user_key
        self.enable_client_reranking = enable_client_reranking
        self.rerank_api_key = rerank_api_key
        self.rerank_model_name = rerank_model_name
        
        # 客户端重排序模式下的加密管理器（使用用户密钥）
        self.client_encryption_manager = None
        if self.enable_client_reranking and self.user_key:
            self.client_encryption_manager = AESEncryptionManager(self.user_key)
            print("✅ 客户端加密管理器初始化成功（使用用户密钥）")
        
        self.client_reranker = None
        if self.enable_client_reranking:
            self._init_client_reranker()
    
    def _init_client_reranker(self):
        """初始化客户端重排序器"""
        if not self.user_key:
            raise ValueError("启用客户端重排序模式需要提供用户密钥")
        
        try:
            from client_reranker import ClientSideReranker
            self.client_reranker = ClientSideReranker(
                user_key=self.user_key,
                rerank_api_key=self.rerank_api_key,
                rerank_model_name=self.rerank_model_name
            )
            print("✅ 客户端重排序器初始化成功")
        except Exception as e:
            print(f"❌ 客户端重排序器初始化失败: {e}")
            raise
    
    def retrieve_clusters(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        """检索加密聚类块（用于客户端重排序模式）
        
        Args:
            query: 用户查询文本
            limit: 检索结果数量
            
        Returns:
            加密的聚类块列表（使用用户AES密钥加密）
        """
        print(f"检索聚类块: {query}")
        
        query_vector = document_processor.embed_query(query)
        print(f"查询向量化完成，向量维度: {len(query_vector)}")
        
        search_results = self.vector_db.search(query_vector, limit=limit)
        print(f"搜索完成，返回 {len(search_results[0])} 条结果")
        
        if not search_results or len(search_results[0]) == 0:
            return []
        
        if not self.client_encryption_manager:
            raise ValueError("客户端加密管理器未初始化，无法提供客户端可解密的聚类块")
        
        encrypted_clusters = []
        for hit in search_results[0]:
            content_id = hit.entity.get("content_id")
            score = hit.score
            
            # 获取加密块字典
            encrypted_chunks_dict = encryption_manager.encrypted_chunks.get(content_id, {})
            
            # 服务端解密块，然后用用户AES密钥重新加密
            client_encrypted_chunks = {}
            for chunk_id, encrypted_chunk in encrypted_chunks_dict.items():
                try:
                    # 解密原始块（使用服务端密钥）
                    if isinstance(encrypted_chunk, bytes):
                        # 使用Pi2Lev解密
                        decrypted_chunk = encryption_manager.pi2lev.config.ske.Decrypt(
                            encryption_manager.pi2lev_key.K, 
                            encrypted_chunk
                        ).decode('utf-8')
                        
                        # 使用用户AES密钥重新加密
                        nonce = self.client_encryption_manager.aesgcm.generate_nonce()
                        ciphertext = self.client_encryption_manager.aesgcm.encrypt(
                            nonce, 
                            decrypted_chunk.encode('utf-8'), 
                            None
                        )
                        
                        # 保存为 nonce + ciphertext_with_tag 格式
                        client_encrypted_chunks[chunk_id] = nonce + ciphertext
                    else:
                        print(f"⚠️ 跳过非字节格式的块: {chunk_id}")
                except Exception as e:
                    print(f"⚠️ 处理块 {chunk_id} 失败: {e}")
                    continue
            
            cluster = {
                "content_id": content_id,
                "encrypted_chunks": client_encrypted_chunks,
                "score": float(score)
            }
            
            encrypted_clusters.append(cluster)
        
        print(f"✅ 检索到 {len(encrypted_clusters)} 个加密聚类块（已用用户密钥重新加密）")
        return encrypted_clusters
    
    def answer_query(self, query: str, limit: int = 5, 
                     use_client_reranking: Optional[bool] = None) -> str:
        """回答用户查询
        
        Args:
            query: 用户查询文本
            limit: 检索结果数量
            use_client_reranking: 是否使用客户端重排序（None则使用初始化时的设置）
            
        Returns:
            生成的回答
        """
        determine_mode = use_client_reranking if use_client_reranking is not None else self.enable_client_reranking
        
        if determine_mode:
            return self._answer_with_client_reranking(query, limit)
        else:
            return self._answer_server_side(query, limit)
    
    def _answer_server_side(self, query: str, limit: int) -> str:
        """服务端模式：服务端完成所有检索、解密和答案生成
        
        Args:
            query: 用户查询文本
            limit: 检索结果数量
            
        Returns:
            生成的回答
        """
        print(f"处理查询（服务端模式）: {query}")
        
        query_vector = document_processor.embed_query(query)
        print(f"查询向量化完成，向量维度: {len(query_vector)}")
        
        search_results = self.vector_db.search(query_vector, limit=limit)
        print(f"搜索完成，返回 {len(search_results[0])} 条结果")
        
        if not search_results or len(search_results[0]) == 0:
            return "抱歉，我没有找到相关信息来回答您的问题。"
        
        encrypted_content_ids = [hit.entity.get("content_id") for hit in search_results[0]]
        
        decrypted_contents = encryption_manager.decrypt_contents(encrypted_content_ids)
        print("搜索结果解密完成")
        
        keywords = self._extract_keywords(query)
        if keywords:
            keyword_matched_contents = []
            for content_id in encrypted_content_ids:
                matched_content = encryption_manager.search_encrypted_contents(content_id, keywords)
                if matched_content:
                    keyword_matched_contents.append(matched_content)
            
            if keyword_matched_contents:
                decrypted_contents = keyword_matched_contents
        
        context = "".join([f"内容 {i+1}: {content}\n" for i, content in enumerate(decrypted_contents)])
        answer = self.generate_answer(query, context)
        
        return answer
    
    def _answer_with_client_reranking(self, query: str, limit: int) -> str:
        """客户端重排序模式：服务端提供加密聚类块，客户端进行解密和重排序
        
        Args:
            query: 用户查询文本
            limit: 检索结果数量
            
        Returns:
            生成的回答
        """
        print(f"处理查询（客户端重排序模式）: {query}")
        
        if not self.client_reranker:
            raise ValueError("客户端重排序器未初始化")
        
        encrypted_clusters = self.retrieve_clusters(query, limit)
        
        if not encrypted_clusters:
            return "抱歉，我没有找到相关信息来回答您的问题。"
        
        return self.generate_client_side_answer(query, encrypted_clusters)
    
    def process_on_client(self, query: str, encrypted_clusters: List[Dict[str, Any]], 
                          top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        """模拟客户端处理：解密和重排序（用于测试）
        
        Args:
            query: 用户查询文本
            encrypted_clusters: 服务端返回的加密聚类块列表
            top_k: 返回的top_k结果
            
        Returns:
            重排序后的结果列表
        """
        if not self.client_reranker:
            raise ValueError("客户端重排序器未初始化")
        
        print(f"🔄 客户端处理: {len(encrypted_clusters)} 个加密聚类块")
        
        reranked_results = self.client_reranker.decrypt_and_rerank(
            encrypted_clusters, query, top_k=top_k
        )
        
        print(f"✅ 客户端处理完成，返回 {len(reranked_results)} 个结果")
        return reranked_results
    
    def generate_client_side_answer(self, query: str, 
                                     encrypted_clusters: List[Dict[str, Any]]) -> str:
        """生成包含客户端重排序步骤的答案
        
        Args:
            query: 用户查询文本
            encrypted_clusters: 服务端返回的加密聚类块列表
            
        Returns:
            生成的回答
        """
        print(f"🔄 生成客户端答案")
        
        reranked_results = self.process_on_client(query, encrypted_clusters)
        
        if not reranked_results:
            return "抱歉，我没有找到相关信息来回答您的问题。"
        
        context_parts = []
        for i, result in enumerate(reranked_results):
            relevance_score = result.get("relevance_score", 0.0)
            content = result.get("content", "")
            context_parts.append(f"内容 {i+1} (相关性: {relevance_score:.4f}):\n{content}\n")
        
        context = "".join(context_parts)
        answer = self.generate_answer(query, context)
        
        return answer
    
    def generate_hybrid_answer(self, query: str, limit: int = 5) -> Dict[str, Any]:
        """生成混合模式答案：服务端提供初步答案，客户端优化
        
        Args:
            query: 用户查询文本
            limit: 检索结果数量
            
        Returns:
            包含服务端和客户端答案的字典
        """
        print(f"🔄 生成混合模式答案")
        
        server_answer = self._answer_server_side(query, limit)
        
        encrypted_clusters = self.retrieve_clusters(query, limit)
        client_answer = self.generate_client_side_answer(query, encrypted_clusters)
        
        return {
            "server_answer": server_answer,
            "client_answer": client_answer,
            "query": query,
            "mode": "hybrid"
        }
    
    def _extract_keywords(self, text):
        """提取文本关键词
        
        Args:
            text: 要提取关键词的文本
            
        Returns:
            关键词列表
        """
        # 使用统一的关键词提取逻辑
        from encryption import encryption_manager
        keywords = encryption_manager._extract_keywords(text, use_bge_sparse=True)
        return keywords
    
    def generate_answer(self, query, context):
        """生成回答
        
        Args:
            query: 用户查询
            context: 检索到的上下文信息
            
        Returns:
            生成的回答
        """
        # 这里使用简单的模板生成回答，实际应用中应替换为真实LLM调用
        # 例如使用OpenAI、Anthropic或本地部署的LLM
        answer = f"基于检索到的信息，对您的问题 \"{query}\" 的回答如下：\n\n"
        answer += "检索到的相关信息：\n"
        answer += context + "\n\n"
        answer += "综合以上信息，我的回答是：这是一个基于加密RAG的演示回答。在实际应用中，这里会调用真实的大语言模型生成更准确、更自然的回答。"
        
        return answer
    
    def close(self):
        """关闭资源"""
        self.vector_db.close()
        
        if self.client_reranker:
            print("🔄 清理客户端重排序器资源")
            self.client_reranker.clear_cache()
            self.client_reranker = None
        
        if self.client_encryption_manager:
            print("🔄 清理客户端加密管理器")
            self.client_encryption_manager = None
    
    def cleanup_client_resources(self):
        """清理客户端资源（模型、密钥等）"""
        if self.client_reranker:
            print("🔄 清理客户端资源")
            self.client_reranker.clear_cache()
            self.client_reranker.clear_history()
            self.client_reranker = None
        
        if self.client_encryption_manager:
            print("🔄 清理客户端加密管理器")
            self.client_encryption_manager = None
        
        print("✅ 客户端资源已清理")
    
    def get_client_performance_stats(self) -> Optional[Dict[str, Any]]:
        """获取客户端性能统计信息
        
        Returns:
            性能统计字典，如果客户端重排序器未初始化则返回None
        """
        if self.client_reranker:
            return self.client_reranker.get_performance_stats()
        return None
    
    def add_document(self, file_path):
        """添加文档到知识库
        
        Args:
            file_path: PDF文件路径
        """
        # 1. 处理文档
        split_docs, embeddings, encrypted_content_ids = document_processor.process_pdf(file_path)
        
        # 2. 提取源信息
        sources = [doc.metadata.get("source", file_path) for doc in split_docs]
        
        # 3. 插入到向量数据库
        self.vector_db.insert_data(
            vectors=embeddings,
            content_ids=encrypted_content_ids,
            sources=sources
        )
        
        print(f"文档 {file_path} 已成功添加到加密知识库")


if __name__ == "__main__":
    print("=" * 80)
    print("RAG问答模块使用示例")
    print("=" * 80)
    
    user_key = "my_secret_key_123"
    rerank_api_key = "your_dashscope_api_key"
    
    print("\n【示例1：传统服务端模式（向后兼容）】")
    print("-" * 80)
    rag_server = RAGQA()
    answer1 = rag_server.answer_query("什么是加密RAG？", limit=3)
    print(f"\n服务端答案:\n{answer1}")
    rag_server.close()
    
    print("\n【示例2：客户端重排序模式】")
    print("-" * 80)
    rag_client = RAGQA(
        user_key=user_key,
        enable_client_reranking=True,
        rerank_api_key=rerank_api_key,
        rerank_model_name="qwen3-rerank"
    )
    answer2 = rag_client.answer_query("什么是加密RAG？", limit=3)
    print(f"\n客户端重排序答案:\n{answer2}")
    
    stats = rag_client.get_client_performance_stats()
    if stats:
        print(f"\n客户端性能统计: {stats}")
    rag_client.close()
    
    print("\n【示例3：动态切换模式】")
    print("-" * 80)
    rag_hybrid = RAGQA(
        user_key=user_key,
        enable_client_reranking=True,
        rerank_api_key=rerank_api_key
    )
    
    answer_server = rag_hybrid.answer_query("什么是加密RAG？", limit=3, use_client_reranking=False)
    print(f"\n服务端模式答案:\n{answer_server}")
    
    answer_client = rag_hybrid.answer_query("什么是加密RAG？", limit=3, use_client_reranking=True)
    print(f"\n客户端模式答案:\n{answer_client}")
    rag_hybrid.close()
    
    print("\n【示例4：混合模式对比】")
    print("-" * 80)
    rag_hybrid = RAGQA(
        user_key=user_key,
        enable_client_reranking=True,
        rerank_api_key=rerank_api_key
    )
    
    hybrid_result = rag_hybrid.generate_hybrid_answer("什么是加密RAG？", limit=3)
    print(f"\n查询: {hybrid_result['query']}")
    print(f"\n服务端答案:\n{hybrid_result['server_answer']}")
    print(f"\n客户端答案:\n{hybrid_result['client_answer']}")
    rag_hybrid.close()
    
    print("\n【示例5：分步处理（服务端-客户端分离）】")
    print("-" * 80)
    rag_server = RAGQA()
    rag_client = RAGQA(
        user_key=user_key,
        enable_client_reranking=True,
        rerank_api_key=rerank_api_key
    )
    
    query = "什么是加密RAG？"
    
    encrypted_clusters = rag_server.retrieve_clusters(query, limit=3)
    print(f"\n服务端检索到 {len(encrypted_clusters)} 个加密聚类块")
    
    reranked_results = rag_client.process_on_client(query, encrypted_clusters, top_k=2)
    print(f"\n客户端重排序后返回 {len(reranked_results)} 个结果")
    for i, result in enumerate(reranked_results):
        print(f"\n结果 {i+1} (相关性: {result.get('relevance_score', 0):.4f}):")
        print(f"{result.get('content', '')[:100]}...")
    
    rag_server.close()
    rag_client.close()
    
    print("\n【示例6：资源管理】")
    print("-" * 80)
    rag = RAGQA(
        user_key=user_key,
        enable_client_reranking=True,
        rerank_api_key=rerank_api_key
    )
    
    answer = rag.answer_query("什么是加密RAG？", limit=3)
    print(f"\n答案已生成")
    
    stats = rag.get_client_performance_stats()
    print(f"\n性能统计: {stats}")
    
    print("\n清理客户端资源...")
    rag.cleanup_client_resources()
    
    print("\n关闭所有资源...")
    rag.close()
    
    print("\n" + "=" * 80)
    print("所有示例执行完成")
    print("=" * 80)
