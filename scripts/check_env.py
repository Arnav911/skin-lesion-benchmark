"""Sanity check: versions, accelerator, one timm forward pass."""
import sys, importlib
mods = ["torch", "torchvision", "timm", "numpy", "pandas", "sklearn", "scipy",
        "statsmodels", "cv2", "imagehash", "captum", "pytorch_grad_cam", "yaml"]
print("python", sys.version.split()[0])
for m in mods:
    try:
        print(f"{m:18s}", getattr(importlib.import_module(m), "__version__", "ok"))
    except Exception as e:
        print(f"{m:18s} MISSING ({e})")
import torch, timm
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print("device", dev)
m = timm.create_model("resnet50", pretrained=False, num_classes=2).to(dev).eval()
with torch.no_grad():
    print("forward ok", tuple(m(torch.randn(2, 3, 224, 224, device=dev)).shape))
