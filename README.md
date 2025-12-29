# Top-k Attention Visual Model (CUDA Accelerated)

This repository provides a **research-oriented implementation of Top-k sparse attention for vision models**, featuring a **custom CUDA extension** integrated with PyTorch.  
The project serves as a **baseline framework** for studying efficient attention mechanisms in high-resolution visual tasks.

---

## 🔍 Overview

Self-attention in vision Transformers suffers from **quadratic complexity** with respect to spatial resolution.  
This project explores **Top-k sparse attention**, which restricts attention computation to the most relevant keys per query, significantly reducing computation and memory cost.

Key characteristics:
- Sparse Top-k attention mechanism
- Custom CUDA kernel for efficient QK computation
- PyTorch autograd-compatible implementation
- Modular vision model backbone (`TFNet`)

---

## ✨ Features

- **Top-k Sparse Attention**
  - Selects top-k keys per query
  - Reduces attention complexity from O(N²) to O(N·k)

- **CUDA-Accelerated Implementation**
  - Custom C++ / CUDA kernels
  - Integrated via `torch.autograd.Function`
  - Optimized thread configuration (`CUDA_NUM_THREADS = 256`)

- **Vision Transformer-style Backbone**
  - Hybrid CNN–Transformer architecture
  - Easily switchable attention backends

- **Research-Friendly Design**
  - Clean separation of model, engine, data, and CUDA code
  - Supports ablation and benchmarking studies

---

## 📁 Project Structure

```text
topk-attn-project/
├── install.sh             # Automated installation script
├── requirements.txt       # Python dependencies
├── README.md              # Project documentation
│
├── cuda/                  # CUDA extension
│   ├── setup.py           # Build configuration
│   ├── *.cpp              # C++ interface source files
│   ├── *.cu               # CUDA kernel implementations
│   └── *.whl              # Optional prebuilt wheels
│
├── attn_cuda.py           # CUDA-based Top-k attention
├── attn_native.py         # Native PyTorch attention (baseline)
├── tfnet.py               # Vision model backbone (TFNet)
├── datasets.py            # Dataset loading utilities
├── samplers.py            # Custom data samplers
├── engine.py              # Training and evaluation engine
├── losses.py              # Loss function definitions
├── lr_scheduler.py        # Learning rate schedulers
├── utils.py               # Utility functions
└── main.py                # Training entry point
```

