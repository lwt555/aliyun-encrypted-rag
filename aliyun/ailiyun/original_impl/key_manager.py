#!/usr/bin/env python3
"""
密钥管理器模块
提供安全的密钥存储、检索和管理功能
"""

import os
import json
import hashlib
import logging
from typing import Dict, Optional, List
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.hazmat.backends import default_backend
import base64


class KeyManager:
    """
    密钥管理器
    
    提供安全的密钥存储、检索和管理功能。
    支持从环境变量、配置文件或命令行参数获取密钥。
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """初始化密钥管理器
        
        Args:
            config_path: 密钥配置文件路径，如果为None则使用默认路径
        """
        self.config_path = config_path or self._get_default_config_path()
        self.keys = {}
        self._load_keys()
    
    def _get_default_config_path(self) -> str:
        """获取默认配置文件路径"""
        # 在项目根目录下创建.keys目录
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        keys_dir = os.path.join(project_root, '.keys')
        
        # 确保目录存在
        os.makedirs(keys_dir, exist_ok=True)
        
        return os.path.join(keys_dir, 'encryption_keys.json')
    
    def _load_keys(self):
        """从配置文件加载密钥"""
        if os.path.exists(self.config_path):
            try:
                with open(self.config_path, 'r', encoding='utf-8') as f:
                    self.keys = json.load(f)
                logging.getLogger(__name__).info(f"从 {self.config_path} 加载了 {len(self.keys)} 个密钥")
            except Exception as e:
                logging.getLogger(__name__).warning(f"加载密钥配置文件失败: {e}")
                self.keys = {}
        else:
            self.keys = {}
            logging.getLogger(__name__).warning(f"密钥配置文件不存在: {self.config_path}")
    
    def _save_keys(self):
        """保存密钥到配置文件"""
        try:
            # 确保目录存在
            os.makedirs(os.path.dirname(self.config_path), exist_ok=True)
            
            with open(self.config_path, 'w', encoding='utf-8') as f:
                json.dump(self.keys, f, indent=2, ensure_ascii=False)
            logging.getLogger(__name__).info(f"密钥已保存到 {self.config_path}")
        except Exception as e:
            logging.getLogger(__name__).error(f"保存密钥配置文件失败: {e}")
            raise
    
    def add_key(self, key_name: str, key_value: str, description: str = ""):
        """添加或更新密钥
        
        Args:
            key_name: 密钥名称
            key_value: 密钥值
            description: 密钥描述
        """
        if not key_name or not key_value:
            raise ValueError("密钥名称和值不能为空")
        
        if len(key_value) < 8:
            raise ValueError("密钥长度至少为8个字符")
        
        self.keys[key_name] = {
            "value": key_value,
            "description": description,
            "created_at": self._get_timestamp()
        }
        
        self._save_keys()
        print(f"✅ 密钥 '{key_name}' 已添加/更新")

    # Convenience alias and generator
    def add(self, key_name: str, length: int = 32, description: str = "") -> str:
        """
        便捷方法：生成一个随机密钥并添加到密钥库。

        Returns:
            str: 生成的密钥值
        """
        key_value = self.generate_key(length=length)
        self.add_key(key_name, key_value, description=description)
        return key_value

    def generate_key(self, length: int = 32) -> str:
        """
        生成一个强随机密钥（包含字母数字和符号），用于 AES 派生。

        Args:
            length: 密钥长度（字符数），至少为8

        Returns:
            str: 随机生成的密钥字符串
        """
        import secrets
        import string

        if length < 8:
            length = 8

        alphabet = string.ascii_letters + string.digits + string.punctuation
        # 使用 secrets.choice 生成密码级随机字符串
        key = ''.join(secrets.choice(alphabet) for _ in range(length))
        return key
    
    def get_key(self, key_name: str) -> Optional[str]:
        """获取密钥
        
        Args:
            key_name: 密钥名称
            
        Returns:
            Optional[str]: 密钥值，如果不存在则返回None
        """
        # 优先从环境变量获取
        env_key = f"ENCRYPTION_KEY_{key_name.upper()}"
        env_value = os.environ.get(env_key)
        
        if env_value:
            logging.getLogger(__name__).info(f"从环境变量获取密钥: {env_key}")
            return env_value
        
        # 从配置文件获取
        if key_name in self.keys:
            key_info = self.keys[key_name]
            logging.getLogger(__name__).info(f"从配置文件获取密钥: {key_name}")
            return key_info["value"]
        logging.getLogger(__name__).warning(f"密钥 '{key_name}' 不存在")
        return None
    
    def remove_key(self, key_name: str) -> bool:
        """删除密钥
        
        Args:
            key_name: 密钥名称
            
        Returns:
            bool: 是否成功删除
        """
        if key_name in self.keys:
            del self.keys[key_name]
            self._save_keys()
            logging.getLogger(__name__).info(f"密钥 '{key_name}' 已删除")
            return True
        else:
            logging.getLogger(__name__).warning(f"密钥 '{key_name}' 不存在")
            return False
    
    def list_keys(self) -> List[Dict]:
        """列出所有密钥
        
        Returns:
            List[Dict]: 密钥信息列表
        """
        return [
            {
                "name": key_name,
                "value": "***" * (len(key_info["value"]) // 4),  # 隐藏实际密钥值
                "description": key_info.get("description", ""),
                "created_at": key_info.get("created_at", "")
            }
            for key_name, key_info in self.keys.items()
        ]
    
    def validate_key(self, key_value: str) -> bool:
        """验证密钥是否有效
        
        Args:
            key_value: 密钥值
            
        Returns:
            bool: 密钥是否有效
        """
        if not key_value:
            return False
        
        if len(key_value) < 8:
            return False
        
        return True
    
    def hash_key(self, key_value: str) -> str:
        """生成密钥的哈希值（用于验证）
        
        Args:
            key_value: 密钥值
            
        Returns:
            str: 密钥的SHA256哈希值
        """
        return hashlib.sha256(key_value.encode()).hexdigest()
    
    def _get_timestamp(self) -> str:
        """获取当前时间戳"""
        from datetime import datetime
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    def get_default_key(self) -> str:
        """获取默认密钥
        
        Returns:
            str: 默认密钥值
            
        Raises:
            ValueError: 如果没有配置默认密钥
        """
        default_key = self.get_key("default")
        
        if default_key is None:
            raise ValueError("未配置默认密钥，请使用 add_key() 添加密钥或设置环境变量 ENCRYPTION_KEY_DEFAULT")
        
        return default_key
    
    def export_keys(self, export_path: str, encrypt: bool = True):
        """导出密钥到文件
        
        Args:
            export_path: 导出文件路径
            encrypt: 是否加密导出的密钥
        """
        if not self.keys:
            print("❌ 没有密钥可导出")
            return
        
        export_data = {
            "keys": self.keys,
            "exported_at": self._get_timestamp(),
            "version": "1.0"
        }
        
        try:
            with open(export_path, 'w', encoding='utf-8') as f:
                if encrypt:
                    # 使用Fernet加密导出数据
                    fernet = self._create_fernet_from_default_key()
                    encrypted_data = fernet.encrypt(json.dumps(export_data).encode())
                    f.write(encrypted_data.decode())
                    logging.getLogger(__name__).info(f"密钥已加密导出到 {export_path}")
                else:
                    json.dump(export_data, f, indent=2, ensure_ascii=False)
                    logging.getLogger(__name__).info(f"密钥已导出到 {export_path}")
        except Exception as e:
            logging.getLogger(__name__).error(f"导出密钥失败: {e}")
            raise
    
    def import_keys(self, import_path: str, decrypt: bool = True):
        """从文件导入密钥
        
        Args:
            import_path: 导入文件路径
            decrypt: 是否解密导入的密钥
        """
        if not os.path.exists(import_path):
            print(f"❌ 导入文件不存在: {import_path}")
            return
        
        try:
            with open(import_path, 'r', encoding='utf-8') as f:
                file_content = f.read()
            
            if decrypt:
                # 使用Fernet解密导入数据
                fernet = self._create_fernet_from_default_key()
                decrypted_data = fernet.decrypt(file_content.encode())
                import_data = json.loads(decrypted_data.decode())
                logging.getLogger(__name__).info(f"密钥已解密导入")
            else:
                import_data = json.loads(file_content)
                logging.getLogger(__name__).info(f"密钥已导入")
            
            # 合并密钥
            if "keys" in import_data:
                for key_name, key_info in import_data["keys"].items():
                    self.keys[key_name] = key_info
                
                self._save_keys()
                logging.getLogger(__name__).info(f"成功导入 {len(import_data['keys'])} 个密钥")
            else:
                logging.getLogger(__name__).error("导入文件格式错误：缺少 'keys' 字段")
        except Exception as e:
            logging.getLogger(__name__).error(f"导入密钥失败: {e}")
            raise
    
    def _create_fernet_from_default_key(self) -> Fernet:
        """从默认密钥创建Fernet实例"""
        default_key = self.get_key("default")
        if default_key is None:
            # 如果没有默认密钥，使用临时密钥（仅用于测试）
            logging.getLogger(__name__).warning("没有默认密钥，使用临时密钥（仅用于测试）")
            default_key = "temporary_key_for_encryption_only"
        
        # 从默认密钥派生Fernet密钥
        kdf = PBKDF2HMAC(
            algorithm=hashes.SHA256(),
            length=32,
            salt=b'fixed_salt_for_key_export',
            iterations=100000,
            backend=default_backend()
        )
        key = base64.urlsafe_b64encode(kdf.derive(default_key.encode()))
        return Fernet(key)
    
    def rotate_key(self, key_name: str, new_key_value: str):
        """轮换密钥
        
        Args:
            key_name: 密钥名称
            new_key_value: 新的密钥值
        """
        if key_name not in self.keys:
            print(f"❌ 密钥 '{key_name}' 不存在，无法轮换")
            return
        
        old_key_info = self.keys[key_name]
        old_key_hash = self.hash_key(old_key_info["value"])
        new_key_hash = self.hash_key(new_key_value)
        
        # 更新密钥
        self.keys[key_name] = {
            "value": new_key_value,
            "description": old_key_info.get("description", ""),
            "created_at": old_key_info.get("created_at", ""),
            "rotated_at": self._get_timestamp(),
            "previous_hash": old_key_hash
        }
        
        self._save_keys()
        logging.getLogger(__name__).info(f"密钥 '{key_name}' 已轮换")
        logging.getLogger(__name__).info(f"旧密钥哈希: {old_key_hash[:16]}...")
        logging.getLogger(__name__).info(f"新密钥哈希: {new_key_hash[:16]}...")


# 创建全局密钥管理器实例
key_manager = KeyManager()
