from encrypted_retrieval.he_manager import HEEncryptionManager
import numpy as np
try:
    mgr = HEEncryptionManager(poly_modulus_degree=8192)
    print('HE Manager initialized OK')
    vec = np.random.randn(1024).astype(np.float32)
    enc = mgr.encrypt_vectors_batch([vec], normalize=True, show_progress=False)
    print(f'Encrypted {len(enc)} vectors OK')
except Exception as e:
    print(f'HE Error: {e}')
    import traceback
    traceback.print_exc()
