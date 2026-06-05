# VP-RAG Sentinel 快速开始指南

## 🎯 项目简介

VP-RAG Sentinel 是一个企业级 AI Agent 零信任检索与越权访问防护平台，集成了：
- **CP-ABE 密码级隔离**：基于属性的加密，确保越权请求"算不出明文"
- **HE 密态检索**：同态加密支持密文域内积计算
- **链上越权存证**：区块链记录所有访问行为，不可篡改
- **端侧零外泄**：敏感数据解密在客户端完成，明文不出域

## 🚀 快速启动

### 1. 安装依赖

```bash
# 进入项目目录
cd /root/aliyun/ailiyun/encrypt_rag

# 安装Python依赖
pip install -r requirements.txt
```

### 2. 启动后端服务

```bash
# 方式一：使用启动脚本（推荐）
chmod +x start_server.sh
./start_server.sh

# 方式二：直接运行
python3 app.py

# 方式三：使用uvicorn
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

### 3. 访问应用

- **API文档**: http://localhost:8000/api/docs
- **交互式文档**: http://localhost:8000/api/redoc
- **前端界面**: 在浏览器中打开 `vp_rag_sentinel_frontend.html`

## 📁 项目结构

```
encrypt_rag/
├── app.py                      # FastAPI后端主服务
├── requirements.txt             # Python依赖
├── start_server.sh             # 启动脚本
├── vp_rag_sentinel_frontend.html # 前端集成界面
│
├── # 核心加密模块
├── encryption.py               # AES-GCM加密管理
├── he_manager.py              # 同态加密（CKKS）
├── attribute_based_encryption.py # 属性基加密（CP-ABE）
├── key_manager.py             # 密钥管理
│
├── # 检索和聚类模块
├── secure_retriever.py        # 安全检索器
├── client_reranker.py         # 客户端重排序
├── hierarchical_cluster.py      # 层次聚类树
├── vector_cluster.py          # 向量聚类管理
│
├── # 文档处理模块
├── document_processor.py      # 文档处理器
├── keyword_processor.py       # 关键词处理器
│
└── # 工具和测试
├── integration_tests.py       # 集成测试
└── tools/                     # 工具脚本
```

## 🔧 API接口

### Agent管理

| 方法 | 端点 | 描述 |
|------|------|------|
| GET | `/api/agents` | 获取所有注册Agent |
| GET | `/api/agents/{fid}` | 获取指定Agent详情 |
| POST | `/api/agents/register` | 注册新Agent |
| POST | `/api/agents/{fid}/approve` | 审批Agent注册 |

### 资产治理

| 方法 | 端点 | 描述 |
|------|------|------|
| GET | `/api/assets` | 获取所有资产 |
| GET | `/api/assets/{id}` | 获取资产详情 |
| POST | `/api/assets/upload` | 上传资产文档 |

### 访问控制

| 方法 | 端点 | 描述 |
|------|------|------|
| GET | `/api/policies` | 获取所有访问策略 |
| POST | `/api/policies/evaluate` | 评估访问策略 |
| POST | `/api/query/trapdoor` | 生成查询陷门 |
| POST | `/api/retrieve` | 执行密态检索 |

### 区块链

| 方法 | 端点 | 描述 |
|------|------|------|
| GET | `/api/blockchain/stats` | 获取区块链统计 |
| GET | `/api/blockchain/transactions` | 获取交易列表 |
| GET | `/api/blockchain/verify/{hash}` | 验证交易 |

### 控制台

| 方法 | 端点 | 描述 |
|------|------|------|
| POST | `/api/console/simulate` | 模拟访问裁决 |

## 💡 使用示例

### 1. 启动服务后，打开前端界面

```bash
# 在浏览器中打开
firefox vp_rag_sentinel_frontend.html
```

### 2. 选择Agent和资产进行测试

- 选择 Agent：例如 "FinOps 财务分析体" (财务/L3)
- 选择目标资产：例如 "并购尽调与估值模型" (需财务/L4)
- 点击 "执行访问裁决"

### 3. 查看裁决结果

- **放行**：属性满足策略，可以看到RAG答案
- **拦截**：属性不满足，显示越权拦截和上链记录

## 🔐 核心概念

### CP-ABE 属性基加密

```
属性格式：dept:部门, role:角色, clearance:密级, project:项目

示例属性集：
- FinOps: dept:财务, role:分析体, clearance:3, project:集团并表
- CodePilot: dept:研发, role:工程体, clearance:4, project:NextGen
```

### 访问策略表达式

```
AND组合：所有条件必须满足
"部门=='财务' AND 密级>=4"

OR组合：满足任一条件即可
"部门∈{法务, 销售}"
```

### 越权拦截原理

> 属性不满足策略的Agent在密码学上无法解密数据
> - 越权不是"被规则拦下"
> - 而是"算不出明文"

## 🧪 测试用例

### 测试策略评估

```bash
curl -X POST "http://localhost:8000/api/console/simulate" \
  -H "Content-Type: application/json" \
  -d '{
    "agent_fid": "0x3f4a…b92c",
    "asset_id": "asset_001",
    "query_text": "标的企业的估值区间是多少？"
  }'
```

### 获取区块链统计

```bash
curl http://localhost:8000/api/blockchain/stats
```

### 获取Agent列表

```bash
curl http://localhost:8000/api/agents
```

## 🐛 常见问题

### 1. 端口被占用

```bash
# 查找占用端口的进程
lsof -i :8000

# 杀死进程
kill -9 <PID>

# 或使用其他端口
python3 app.py --port 8001
```

### 2. 依赖安装失败

```bash
# 升级pip
pip install --upgrade pip

# 单独安装有问题的包
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### 3. 前端无法连接API

确保后端服务正在运行，并检查：
- 浏览器控制台是否有跨域错误
- API地址是否正确（默认：http://localhost:8000）

## 📊 性能指标

根据系统配置，推荐的性能指标：

| 指标 | 推荐值 |
|------|--------|
| 检索时延 | < 200ms |
| 向量维度 | 1024 (BGE-M3) |
| 聚类深度 | 4 层 |
| 分支因子 | 5 |
| MIA准确率 | ~50% |

## 🔒 安全特性

1. **密钥分离**：服务端仅持有公钥和密文，私钥在客户端
2. **密码学保证**：属性不满足策略 = 无法解密
3. **不可篡改**：所有访问行为上链存证
4. **防合谋**：抗合谋的属性密钥设计

## 📞 支持

如有问题，请查看：
- API文档：http://localhost:8000/api/docs
- 项目文档：项目根目录下的文档文件
- 代码注释：各模块的详细说明

---

**VP-RAG Sentinel** - 企业级AI Agent零信任检索与越权访问防护平台
