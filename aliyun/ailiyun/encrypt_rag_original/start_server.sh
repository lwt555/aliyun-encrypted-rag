#!/bin/bash
# VP-RAG Sentinel 启动脚本

echo "========================================="
echo "VP-RAG Sentinel 后端服务启动"
echo "========================================="

# 检查Python版本
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "当前Python版本: $python_version"

# 激活虚拟环境（如果存在）
if [ -d "venv" ]; then
    echo "激活虚拟环境..."
    source venv/bin/activate
fi

# 检查依赖
echo "检查依赖包..."
python3 -c "import fastapi" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "⚠️  缺少依赖，正在安装..."
    pip install -r requirements.txt
fi

# 启动服务
echo ""
echo "========================================="
echo "启动 FastAPI 服务..."
echo "========================================="
echo "📍 API文档: http://localhost:8000/api/docs"
echo "📍 交互式文档: http://localhost:8000/api/redoc"
echo "📍 前端界面: 直接在浏览器打开 vp_rag_sentinel_frontend.html"
echo ""
echo "按 Ctrl+C 停止服务"
echo "========================================="
echo ""

# 启动服务，监听所有网络接口
python3 app.py --host 0.0.0.0 --port 8000
