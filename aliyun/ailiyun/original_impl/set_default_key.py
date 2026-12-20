from key_manager import key_manager

if __name__ == '__main__':
    src = 'test_user_agent'
    key = key_manager.get_key(src)
    if not key:
        print(f"❌ 源密钥未找到: {src}")
    else:
        key_manager.add_key('default', key, description=f'set default from {src}')
        print('✅ 已将', src, '设为默认密钥')
        print('保存路径:', key_manager.config_path)
