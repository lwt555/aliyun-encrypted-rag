#!/usr/bin/env python3
"""
将sentence-transformers模型保存到本地目录
"""

import os
from sentence_transformers import SentenceTransformer
from config import PROJECT_ROOT

# 设置HF镜像站
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# 定义模型名称和本地保存路径
MODEL_NAME = "sentence-transformers/all-roberta-large-v1"
LOCAL_MODEL_PATH = os.path.join(PROJECT_ROOT, "english_embedding_model")

print(f"📥 开始加载模型: {MODEL_NAME}")
# 加载模型
model = SentenceTransformer(MODEL_NAME)

print(f"💾 正在保存模型到本地目录: {LOCAL_MODEL_PATH}")
# 保存模型（这会创建完整的模型文件，而不是符号链接）
model.save(LOCAL_MODEL_PATH, save_transformer=False)

print(f"✅ 模型已成功保存到本地！")
print(f"📋 验证本地模型目录内容:")
os.system(f"ls -la {LOCAL_MODEL_PATH}")
print(f"📋 验证Pooling层:")
os.system(f"ls -la {LOCAL_MODEL_PATH}/1_Pooling")
