import openvino as ov
import torch
import torchvision.models as models
import time
import numpy as np

# 1. SETUP
model_path = "resnet18_sim.onnx"
core = ov.Core()

# 2. CONVERT & COMPILE
print("Optimizing for Intel Hardware via OpenVINO...")
# Membaca model ONNX dan mengoptimasi untuk CPU Intel Alder Lake
model_ov = core.read_model(model_path)
compiled_model = core.compile_model(model_ov, "CPU")

infer_request = compiled_model.create_infer_request()

# 3. BENCHMARK
input_data = np.random.randn(1, 3, 224, 224).astype(np.float32)

# Warmup
for _ in range(10):
    infer_request.infer([input_data])

start = time.time()
for _ in range(100):
    infer_request.infer([input_data])
end = time.time()

print(f"\n--- OPENVINO RESULTS ---")
print(f"OpenVINO Latency: {(end-start):.2f} ms (Avg per image)")