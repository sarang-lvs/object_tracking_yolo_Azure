# tracker_core/cpu_config.py
import os
import torch
import cv2

def configure_cpu(num_threads: int = 14):
    """
    Tune CPU parallelism for D16v5 (16 vCPUs).
    Leave 2 threads free for OS + Streamlit event loop.
    """
    # PyTorch inter/intra-op parallelism
    torch.set_num_threads(num_threads)
    torch.set_num_interop_threads(2)

    # OpenCV thread pool
    cv2.setNumThreads(num_threads)

    # OS-level thread controls (helps torch.compile + numpy)
    os.environ["OMP_NUM_THREADS"]       = str(num_threads)
    os.environ["MKL_NUM_THREADS"]       = str(num_threads)
    os.environ["OPENBLAS_NUM_THREADS"]  = str(num_threads)
    os.environ["NUMEXPR_NUM_THREADS"]   = str(num_threads)

    print(f"✅ CPU configured: {num_threads} threads for inference")