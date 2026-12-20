import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("Python:", sys.executable)
print("cwd:", os.getcwd())
print("sys.path[0]:", sys.path[0])

try:
    from encrypted_retrieval.he_manager import HEEncryptionManager
    print("[OK] he_manager module loaded")
except ImportError as e:
    print(f"[WARN] he_manager module failed: {e}")
    import traceback
    traceback.print_exc()
