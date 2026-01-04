import torch
import torchvision.models as models
import onnx
from onnxsim import simplify
import onnxruntime as ort
import time
import numpy as np

# 1. PREPARE MODEL
model = models.resnet18(weights='DEFAULT').eval()
dummy_input = torch.randn(1, 3, 224, 224)

# 2. EXPORT TO ONNX
onnx_path = "resnet18.onnx"
print("Exporting to ONNX...")
torch.onnx.export(model, dummy_input, onnx_path, 
                  export_params=True, opset_version=12,
                  do_constant_folding=True,
                  input_names=['input'], output_names=['output'])

# 3. SIMPLIFY
print("Simplifying ONNX model...")
model_onnx = onnx.load(onnx_path)
model_simp, check = simplify(model_onnx)
assert check, "Simplified ONNX model could not be validated"
onnx.save(model_simp, "resnet18_sim.onnx")

# 4. BENCHMARK ONNX RUNTIME
print("\n--- BENCHMARKING ONNX RUNTIME ---")
# Pakai CPU Execution Provider
session = ort.InferenceSession("resnet18_sim.onnx", providers=['CPUExecutionProvider'])

def to_numpy(tensor):
    return tensor.detach().cpu().numpy() if tensor.requires_grad else tensor.cpu().numpy()

x = to_numpy(dummy_input)
ort_inputs = {session.get_inputs()[0].name: x}

# Warmup
for _ in range(10):
    _ = session.run(None, ort_inputs)

start = time.time()
for _ in range(100):
    _ = session.run(None, ort_inputs)
print(f"ONNX Latency: {(time.time() - start):.2f} ms (Avg per image)")