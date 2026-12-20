"""Simulate app.py import behavior to debug HE import failure"""
import sys
import os
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Same sequence as app.py
try:
    from encrypted_retrieval.he_manager import HEEncryptionManager
    print("[OK] he_manager module loaded")
except ImportError as e:
    print(f"[WARN] he_manager module failed (tenseal may not be installed): {e}")
    traceback.print_exc()
except Exception as e:
    print(f"[WARN] he_manager unexpected error: {type(e).__name__}: {e}")
    traceback.print_exc()
