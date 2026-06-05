#!/usr/bin/env python3
"""
客户端关键词匹配器

在客户端进行关键词匹配，支持模糊匹配和同义词扩展
"""

import re
import difflib
from typing import List, Dict, Any, Optional, Set
from collections import defaultdict


class ClientKeywordMatcher:
    """客户端关键词匹配器
    
    功能：
    1. 精确匹配：关键词完全匹配
    2. 模糊匹配：支持拼写错误和部分匹配
    3. 同义词扩展：使用同义词词典扩展关键词
    4. 重要性评分：根据关键词出现频率和位置计算重要性
    """
    
    def __init__(
        self,
        min_keyword_length: int = 2,
        max_keyword_length: int = 20,
        enable_fuzzy_match: bool = True,
        enable_synonym_expansion: bool = True,
        similarity_threshold: float = 0.7,
        max_synonyms_per_keyword: int = 5,
        synonym_dict: Optional[Dict[str, List[str]]] = None,
        importance_weights: Optional[Dict[str, float]] = None
    ):
        """初始化客户端关键词匹配器
        
        Args:
            min_keyword_length: 最小关键词长度
            max_keyword_length: 最大关键词长度
            enable_fuzzy_match: 是否启用模糊匹配
            enable_synonym_expansion: 是否启用同义词扩展
            similarity_threshold: 相似度阈值（用于模糊匹配）
            max_synonyms_per_keyword: 每个关键词的最大同义词数
            synonym_dict: 同义词词典
            importance_weights: 关键词重要性权重字典
        """
        self.min_keyword_length = min_keyword_length
        self.max_keyword_length = max_keyword_length
        self.enable_fuzzy_match = enable_fuzzy_match
        self.enable_synonym_expansion = enable_synonym_expansion
        self.similarity_threshold = similarity_threshold
        self.max_synonyms_per_keyword = max_synonyms_per_keyword
        self.synonym_dict = synonym_dict or self._get_default_synonym_dict()
        self.importance_weights = importance_weights or self._get_default_importance_weights()
        
        # 性能统计
        self.match_stats = {
            "exact_matches": 0,
            "fuzzy_matches": 0,
            "synonym_expansions": 0,
            "total_queries": 0
        }
        
        print("ClientKeywordMatcher 初始化完成")
        print(f"  模糊匹配: {enable_fuzzy_match}")
        print(f"  同义词扩展: {enable_synonym_expansion}")
        print(f"  相似度阈值: {similarity_threshold}")
    
    def _get_default_synonym_dict(self) -> Dict[str, List[str]]:
        """获取默认同义词词典"""
        return {
            "人工智能": ["AI", "机器学习", "深度学习", "神经网络", "自然语言处理"],
            "算法": ["算法", "方法", "技术", "策略", "优化"],
            "数据": ["数据", "信息", "知识", "数据库", "存储", "处理"],
            "模型": ["模型", "网络", "训练", "预测", "分类", "聚类"],
            "检索": ["搜索", "查找", "匹配", "排序", "索引", "查询"],
            "加密": ["加密", "解密", "密钥", "安全", "保护", "隐私"],
            "向量": ["向量", "嵌入", "相似度", "距离", "空间", "维度"],
            "文档": ["文档", "文本", "内容", "段落", "章节", "索引"],
            "分析": ["分析", "统计", "评估", "计算", "推理", "判断"],
            "系统": ["系统", "架构", "模块", "组件", "接口", "功能"],
            "性能": ["性能", "效率", "速度", "延迟", "吞吐量", "优化"],
            "网络": ["网络", "连接", "请求", "响应", "协议", "传输"],
            "用户": ["用户", "客户端", "服务端", "查询", "结果"]
        }
    
    def _get_default_importance_weights(self) -> Dict[str, float]:
        """获取默认重要性权重"""
        return {
            "exact_match": 1.0,
            "fuzzy_match": 0.8,
            "synonym_match": 0.9,
            "position_first": 1.2,
            "position_middle": 1.0,
            "position_last": 0.8,
            "frequency_high": 1.1,
            "frequency_medium": 1.0,
            "frequency_low": 0.9
        }
    
    def match_keywords(
        self,
        content: str,
        query_keywords: List[str],
        top_k: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """匹配关键词
        
        Args:
            content: 文档内容
            query_keywords: 查询关键词列表
            top_k: 返回的top_k个匹配结果
            
        Returns:
            List[Dict]: 匹配结果列表，每个元素包含：
                - keyword: 匹配的关键词
                - match_type: 匹配类型（exact/fuzzy/synonym）
                - score: 匹配分数
                - positions: 匹配位置列表
                - importance: 重要性分数
        """
        self.match_stats["total_queries"] += 1
        
        if not content or not query_keywords:
            return []
        
        # 1. 精确匹配
        exact_matches = self._exact_match(content, query_keywords)
        
        # 2. 模糊匹配
        fuzzy_matches = []
        if self.enable_fuzzy_match:
            fuzzy_matches = self._fuzzy_match(content, query_keywords)
        
        # 3. 同义词扩展匹配
        synonym_matches = []
        if self.enable_synonym_expansion:
            synonym_matches = self._synonym_match(content, query_keywords)
        
        # 合并所有匹配结果
        all_matches = exact_matches + fuzzy_matches + synonym_matches
        
        # 计算分数
        scored_matches = self._calculate_match_scores(all_matches)
        
        # 排序并返回top_k
        scored_matches.sort(key=lambda x: x["score"], reverse=True)
        
        if top_k:
            scored_matches = scored_matches[:top_k]
        
        # 更新统计
        self.match_stats["exact_matches"] += len(exact_matches)
        self.match_stats["fuzzy_matches"] += len(fuzzy_matches)
        self.match_stats["synonym_expansions"] += len(synonym_matches)
        
        return scored_matches
    
    def _exact_match(
        self,
        content: str,
        query_keywords: List[str]
    ) -> List[Dict[str, Any]]:
        """精确匹配"""
        matches = []
        content_lower = content.lower()
        
        for keyword in query_keywords:
            keyword_lower = keyword.lower()
            
            # 检查长度限制
            if len(keyword_lower) < self.min_keyword_length or len(keyword_lower) > self.max_keyword_length:
                continue
            
            # 精确匹配
            if keyword_lower in content_lower:
                # 查找所有匹配位置
                positions = []
                start = 0
                while True:
                    pos = content_lower.find(keyword_lower, start)
                    if pos == -1:
                        break
                    positions.append(pos)
                    start = pos + len(keyword_lower)
                
                if positions:
                    # 计算重要性分数
                    importance = self._calculate_importance(
                        keyword,
                        positions,
                        "exact_match"
                    )
                    
                    matches.append({
                        "keyword": keyword,
                        "match_type": "exact",
                        "score": importance,
                        "positions": positions,
                        "importance": importance
                    })
        
        return matches
    
    def _fuzzy_match(
        self,
        content: str,
        query_keywords: List[str]
    ) -> List[Dict[str, Any]]:
        """模糊匹配"""
        matches = []
        content_lower = content.lower()
        
        for keyword in query_keywords:
            keyword_lower = keyword.lower()
            
            # 检查长度限制
            if len(keyword_lower) < self.min_keyword_length or len(keyword_lower) > self.max_keyword_length:
                continue
            
            # 使用difflib进行模糊匹配：对内容的词进行相似度比较
            # 将内容拆成词表，逐词比较相似度，若达到阈值则视为匹配
            tokens = re.findall(r"\w+", content_lower)
            seen_positions = set()
            for token in set(tokens):
                ratio = difflib.SequenceMatcher(None, keyword_lower, token).ratio()
                if ratio >= self.similarity_threshold:
                    # 查找所有该token在原文的位置
                    positions = []
                    start = 0
                    while True:
                        pos = content_lower.find(token, start)
                        if pos == -1:
                            break
                        positions.append(pos)
                        start = pos + len(token)

                    # 避免重复添加同一位置
                    new_positions = [p for p in positions if p not in seen_positions]
                    for p in new_positions:
                        seen_positions.add(p)

                    if new_positions:
                        importance = self._calculate_importance(
                            keyword,
                            new_positions,
                            "fuzzy_match"
                        )
                        matches.append({
                            "keyword": keyword,
                            "match_type": "fuzzy",
                            "score": importance * ratio,
                            "positions": new_positions,
                            "importance": importance
                        })
        
        return matches
    
    def _synonym_match(
        self,
        content: str,
        query_keywords: List[str]
    ) -> List[Dict[str, Any]]:
        """同义词扩展匹配"""
        matches = []
        content_lower = content.lower()
        
        for keyword in query_keywords:
            keyword_lower = keyword.lower()
            
            # 检查长度限制
            if len(keyword_lower) < self.min_keyword_length or len(keyword_lower) > self.max_keyword_length:
                continue
            
            # 查找同义词
            synonyms = self._find_synonyms(keyword_lower)
            
            for synonym in synonyms[:self.max_synonyms_per_keyword]:
                # 检查同义词是否在内容中
                if synonym in content_lower:
                    # 查找所有匹配位置
                    positions = []
                    start = 0
                    while True:
                        pos = content_lower.find(synonym, start)
                        if pos == -1:
                            break
                        positions.append(pos)
                        start = pos + len(synonym)
                    
                    if positions:
                        # 计算重要性分数
                        importance = self._calculate_importance(
                            keyword,
                            positions,
                            "synonym_match"
                        )
                        
                        matches.append({
                            "keyword": keyword,
                            "match_type": "synonym",
                            "score": importance,
                            "positions": positions,
                            "importance": importance
                        })
        
        return matches
    
    def _find_synonyms(self, keyword: str) -> List[str]:
        """查找同义词"""
        synonyms = []
        
        # 在同义词词典中查找
        for key, synonym_list in self.synonym_dict.items():
            if keyword == key:
                synonyms.extend(synonym_list)
            elif keyword in synonym_list:
                synonyms.append(key)
        
        # 去重
        return list(set(synonyms))
    
    def _calculate_match_scores(
        self,
        matches: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """计算匹配分数"""
        for match in matches:
            positions = match.get("positions", [])
            
            if not positions:
                match["score"] = 0.0
                continue
            
            # 基础分数
            base_score = self.importance_weights.get(match["match_type"], 1.0)
            
            # 位置加权，避免除以零
            total_length = match.get("total_length", 0)
            if not total_length or total_length <= 0:
                # 尝试使用位置估算文档长度的下限，避免除零
                try:
                    total_length = max(positions) + 1 if positions else 1
                except Exception:
                    total_length = 1

            first_pos_ratio = (1 - positions[0] / total_length) if positions else 0.0
            last_pos_ratio = (positions[-1] / total_length) if positions else 0.0
            
            # 计算最终分数
            match["score"] = base_score * (1.0 + first_pos_ratio + last_pos_ratio)
        
        return matches
    
    def _calculate_importance(
        self,
        keyword: str,
        positions: List[int],
        match_type: str
    ) -> float:
        """计算重要性分数"""
        total_length = len(positions)
        
        if total_length == 0:
            return 0.0
        
        # 获取基础权重
        base_weight = self.importance_weights.get(match_type, 1.0)
        
        # 位置权重
        if len(positions) == 1:
            pos_weight = self.importance_weights.get("position_first", 1.2)
        elif len(positions) == 2:
            pos_weight = self.importance_weights.get("position_middle", 1.0)
        else:
            pos_weight = self.importance_weights.get("position_last", 0.8)
        
        # 计算最终重要性
        importance = base_weight * pos_weight
        
        return importance
    
    def filter_keywords(
        self,
        keywords: List[str],
        min_length: Optional[int] = None,
        max_length: Optional[int] = None,
        importance_threshold: Optional[float] = None
    ) -> List[str]:
        """过滤关键词
        
        Args:
            keywords: 关键词列表
            min_length: 最小长度
            max_length: 最大长度
            importance_threshold: 重要性阈值
            
        Returns:
            List[str]: 过滤后的关键词列表
        """
        filtered = []
        
        min_len = min_length or self.min_keyword_length
        max_len = max_length or self.max_keyword_length
        threshold = importance_threshold or 0.5
        
        for keyword in keywords:
            # 长度过滤
            if len(keyword) < min_len or len(keyword) > max_len:
                continue
            
            # 重要性过滤（基于预定义的重要性权重）
            base_importance = self.importance_weights.get("exact_match", 1.0)
            if base_importance < threshold:
                continue
            
            filtered.append(keyword)
        
        return filtered
    
    def deduplicate_keywords(self, keywords: List[str]) -> List[str]:
        """去重关键词"""
        seen = set()
        unique_keywords = []
        
        for keyword in keywords:
            keyword_lower = keyword.lower()
            if keyword_lower not in seen:
                seen.add(keyword_lower)
                unique_keywords.append(keyword)
        
        return unique_keywords
    
    def get_match_stats(self) -> Dict[str, Any]:
        """获取匹配统计信息"""
        return self.match_stats.copy()
    
    def reset_stats(self):
        """重置统计信息"""
        self.match_stats = {
            "exact_matches": 0,
            "fuzzy_matches": 0,
            "synonym_expansions": 0,
            "total_queries": 0
        }
    
    def update_synonym_dict(self, new_dict: Dict[str, List[str]]):
        """更新同义词词典"""
        self.synonym_dict = new_dict
        print(f"同义词词典已更新，包含 {len(new_dict)} 个类别")
    
    def update_importance_weights(self, new_weights: Dict[str, float]):
        """更新重要性权重"""
        self.importance_weights = new_weights
        print(f"重要性权重已更新")


if __name__ == "__main__":
    print("="*70)
    print("客户端关键词匹配器示例")
    print("="*70)
    
    matcher = ClientKeywordMatcher(
        enable_fuzzy_match=True,
        enable_synonym_expansion=True,
        similarity_threshold=0.7
    )
    
    # 测试文档
    test_content = "这是一个关于人工智能和机器学习的文档。深度学习和神经网络是当前最热门的技术领域。向量嵌入和相似度计算是检索系统的核心。"
    
    # 测试查询关键词
    test_keywords = ["人工智能", "机器学习", "深度学习", "算法", "向量"]
    
    # 执行匹配
    print("\n1. 精确匹配")
    exact_matches = matcher._exact_match(test_content, test_keywords)
    for match in exact_matches:
        print(f"  关键词: {match['keyword']}, 分数: {match['score']:.3f}")
    
    print("\n2. 模糊匹配")
    fuzzy_matches = matcher._fuzzy_match(test_content, test_keywords)
    for match in fuzzy_matches:
        print(f"  关键词: {match['keyword']}, 分数: {match['score']:.3f}")
    
    print("\n3. 同义词扩展匹配")
    synonym_matches = matcher._synonym_match(test_content, test_keywords)
    for match in synonym_matches:
        print(f"  关键词: {match['keyword']}, 分数: {match['score']:.3f}")
    
    print("\n4. 综合匹配")
    all_matches = matcher.match_keywords(test_content, test_keywords, top_k=10)
    for i, match in enumerate(all_matches):
        print(f"{i+1}. 关键词: {match['keyword']}, 类型: {match['match_type']}, 分数: {match['score']:.3f}")
    
    # 显示统计
    print("\n5. 匹配统计")
    stats = matcher.get_match_stats()
    print(f"  总查询数: {stats['total_queries']}")
    print(f"  精确匹配: {stats['exact_matches']}")
    print(f"  模糊匹配: {stats['fuzzy_matches']}")
    print(f"  同义词扩展: {stats['synonym_expansions']}")
    
    print("\n" + "="*70)
    print("示例运行完成")
    print("="*70)
