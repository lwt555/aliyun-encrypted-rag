#!/usr/bin/env python3
"""
属性基加密服务
提供REST API接口，用于属性基加密和解密操作
"""

import json
from flask import Flask, request, jsonify
from attribute_based_encryption import AttributeBasedEncryptionManager

# 创建Flask应用
app = Flask(__name__)

# 初始化属性基加密管理器
abe_manager = AttributeBasedEncryptionManager()

# 存储用户密钥（实际应用中应使用数据库存储）
user_keys = {}

@app.route('/api/setup', methods=['POST'])
def setup():
    """设置ABE系统
    
    Returns:
        json: 包含公钥和主密钥的响应
    """
    try:
        public_key, master_key = abe_manager.setup()
        return jsonify({
            "success": True,
            "public_key": public_key.hex(),
            "master_key": master_key.hex()
        })
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/api/keygen', methods=['POST'])
def keygen():
    """生成用户密钥
    
    Request JSON:
        {
            "attributes": ["attribute1", "attribute2", ...]
        }
    
    Returns:
        json: 包含用户密钥的响应
    """
    try:
        data = request.get_json()
        attributes = data.get("attributes", [])
        user_key_id = abe_manager.keygen(attributes)
        user_keys[user_key_id] = {
            "attributes": attributes
        }
        return jsonify({
            "success": True,
            "user_key_id": user_key_id
        })
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/api/encrypt', methods=['POST'])
def encrypt():
    """加密数据
    
    Request JSON:
        {
            "plaintext": "要加密的明文",
            "access_policy": "访问策略"
        }
    
    Returns:
        json: 包含密文的响应
    """
    try:
        data = request.get_json()
        plaintext = data.get("plaintext", "")
        access_policy = data.get("access_policy", "default")
        encrypted_data = abe_manager.encrypt(plaintext, access_policy)
        return jsonify({
            "success": True,
            "encrypted_data": encrypted_data
        })
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/api/decrypt', methods=['POST'])
def decrypt():
    """解密数据
    
    Request JSON:
        {
            "encrypted_data": {"ciphertext": "...", "access_policy": "..."},
            "user_key_id": "用户密钥标识符"
        }
    
    Returns:
        json: 包含明文的响应
    """
    try:
        data = request.get_json()
        encrypted_data = data.get("encrypted_data", {})
        user_key_id = data.get("user_key_id", "")
        plaintext = abe_manager.decrypt(encrypted_data, user_key_id)
        return jsonify({
            "success": True,
            "plaintext": plaintext
        })
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/api/user_attributes', methods=['GET'])
def get_user_attributes():
    """获取用户属性
    
    Request Parameters:
        user_key_id: 用户密钥标识符
    
    Returns:
        json: 包含用户属性的响应
    """
    try:
        user_key_id = request.args.get("user_key_id", "")
        attributes = abe_manager.get_user_attributes(user_key_id)
        return jsonify({
            "success": True,
            "attributes": attributes
        })
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/api/update_attributes', methods=['POST'])
def update_attributes():
    """更新用户属性
    
    Request JSON:
        {
            "user_key_id": "用户密钥标识符",
            "attributes": ["attribute1", "attribute2", ...]
        }
    
    Returns:
        json: 更新成功的响应
    """
    try:
        data = request.get_json()
        user_key_id = data.get("user_key_id", "")
        attributes = data.get("attributes", [])
        abe_manager.update_user_attributes(user_key_id, attributes)
        return jsonify({
            "success": True
        })
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/health', methods=['GET'])
def health_check():
    """健康检查
    
    Returns:
        json: 健康状态响应
    """
    return jsonify({
        "status": "healthy",
        "service": "ABE Service"
    })

if __name__ == "__main__":
    # 启动Flask应用，监听所有接口
    app.run(host='0.0.0.0', port=8000, debug=True)
