"""Pilih backend Keras 3 SEBELUM `import keras`.

- Training & evaluasi: backend **PyTorch (CUDA)**. TensorFlow 2.17 tidak mendukung GPU di Windows native,
  sedangkan PyTorch mendukung GPU NVIDIA langsung. Kode model murni Keras sehingga sama di kedua backend.
- Export TFLite: selalu backend **TensorFlow** (`use("tensorflow")`).
Bobot `.weights.h5` Keras 3 tidak bergantung backend, jadi model yang dilatih di torch dapat dimuat di TF.

Catatan Windows: `torch` diimpor lebih dulu daripada `tensorflow` untuk menghindari konflik DLL.
"""
from __future__ import annotations

import os
import sys


def use(backend: str | None = "auto") -> str:
    """Set KERAS_BACKEND lalu kembalikan nama backend yang dipakai."""
    if backend in (None, "", "auto"):
        backend = os.environ.get("KERAS_BACKEND") or ""
        if not backend:
            try:
                import torch  # noqa: F401  (diimpor sebelum TF; lihat docstring)

                backend = "torch" if torch.cuda.is_available() else "tensorflow"
            except ImportError:
                backend = "tensorflow"
    if backend not in ("torch", "tensorflow", "jax"):
        raise SystemExit(f"Backend Keras tidak dikenal: {backend}")
    if "keras" in sys.modules and os.environ.get("KERAS_BACKEND", backend) != backend:
        raise SystemExit("Keras sudah terimpor dengan backend lain; panggil keras_backend.use() lebih awal.")
    if backend == "torch":
        import torch  # noqa: F401
    os.environ["KERAS_BACKEND"] = backend
    return backend


def device_info(backend: str) -> str:
    if backend == "torch":
        import torch

        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            return f"torch {torch.__version__} CUDA {torch.version.cuda} — {p.name} ({p.total_memory / 2**30:.1f} GiB)"
        return f"torch {torch.__version__} — CPU"
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    return f"tensorflow {tf.__version__} — {'GPU' if gpus else 'CPU'}"
