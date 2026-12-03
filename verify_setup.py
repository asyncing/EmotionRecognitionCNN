import sys
import torch

print("=" * 60)
print(f"Python Version: {sys.version.split()[0]}")
print(f"PyTorch Version: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"Target GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
    x = torch.randn(1000, 1000, device='cuda')
    y = torch.matmul(x, x)
    print("Tensor computation on GPU: SUCCESS")
else:
    print("CUDA not detected. Please verify your NVIDIA graphics driver.")
print("=" * 60)