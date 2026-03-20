# tracker_core/cpu_config.py
import os
import torch   # ← must keep this import
import cv2

def configure_cpu(num_threads: int = 14):
    torch.set_num_threads(num_threads)   # ← this line is fine, keep it
    cv2.setNumThreads(num_threads)

    os.environ["OMP_NUM_THREADS"]      = str(num_threads)
    os.environ["MKL_NUM_THREADS"]      = str(num_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(num_threads)
    os.environ["NUMEXPR_NUM_THREADS"]  = str(num_threads)

    print(f"✅ CPU configured: {num_threads} threads")