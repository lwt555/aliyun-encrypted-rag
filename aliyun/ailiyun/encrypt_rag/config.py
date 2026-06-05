import os

# 加密配置
SAM_KEY_ID = os.getenv("SAM_KEY_ID", "LD_ID_123456")  # 默认密钥标识
SAM_KEY_SECRET = os.getenv("SAM_KEY_SECRET", "LD_Secret_0123456789")  # 默认密钥

# 模型配置
import os
# 获取项目根目录
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# 使用本地 BGE-M3 模型（1024维，多语言支持）
LOCAL_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'bge-m3')
EMBEDDING_MODEL_PATH = LOCAL_MODEL_PATH  # 本地模型路径
EMBEDDING_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.hf_cache')  # 本地缓存目录
EMBEDDING_MODEL_NAME = LOCAL_MODEL_PATH  # 使用本地路径，避免从HuggingFace下载
CHUNK_SIZE = 1000  # 文本分块大小
CHUNK_OVERLAP = 200  # 分块重叠大小

# 向量数据库配置
VECTOR_DB_HOST = "localhost"  # 向量数据库主机
VECTOR_DB_PORT = 19530  # 向量数据库端口
VECTOR_DB_NAME = "encrypt_rag_db"  # 数据库名称
VECTOR_COLLECTION_NAME = "encrypted_docs"  # 集合名称
EMBEDDING_DIMENSION = 1024  # 向量维度（BGE-M3为1024维）

# LLM配置（可根据实际情况修改）
LLM_MODEL = "gpt-3.5-turbo"  # 大语言模型
TEMPERATURE = 0.7  # 生成温度

# 阿里云百炼API配置（本地模式不使用，保留以备用）
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "")  # 阿里云百炼API密钥（本地模式不需要）
ALIYUN_BAILIAN_API_KEY = os.getenv("ALIYUN_BAILIAN_API_KEY", DASHSCOPE_API_KEY)  # 兼容旧环境变量名
DASHSCOPE_BASE_URL = os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
ALIYUN_BAILIAN_MODEL = os.getenv("ALIYUN_BAILIAN_MODEL", "text-embedding-v4")

# 日志配置
LOG_LEVEL = "INFO"

# GPU配置
USE_GPU = True  # 是否使用GPU
GPU_DEVICE = "cuda"  # GPU设备名称
MIXED_PRECISION = True  # 是否使用混合精度(需要GPU支持)
BATCH_SIZE_GPU = 32  # GPU批处理大小
GPU_MEMORY_FRACTION = 0.8  # GPU内存使用比例(0-1)
