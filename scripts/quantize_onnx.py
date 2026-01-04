import onnx
from onnxruntime.quantization import quantize_dynamic, QuantType
import onnxruntime as ort
import time
import numpy as np
import os

# 1. SETUP PATHS
model_fp32 = "resnet18_sim.onnx"
model_int8 = "resnet18_quant.onnx"

# 2. EKSEKUSI QUANTIZATION
print("Quantizing ONNX model to INT8...")
quantize_dynamic(model_fp32, model_int8, weight_type=QuantType.QUInt8)

# 3. CEK UKURAN FILE
size_fp32 = os.path.getsize(model_fp32) / (1024 * 1024)
size_int8 = os.path.getsize(model_int8) / (1024 * 1024)
print(f"Size FP32: {size_fp32:.2f} MB")
print(f"Size INT8: {size_int8:.2f} MB")

# 4. BENCHMARK
def benchmark_onnx(model_path):
    session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name
    dummy_input = np.random.randn(1, 3, 224, 224).astype(np.float32)
    
    # Warmup
    for _ in range(10):
        _ = session.run(None, {input_name: dummy_input})
    
    start = time.time()
    for _ in range(100):
        _ = session.run(None, {input_name: dummy_input})
    return (time.time() - start) # Total time for 100 runs

lat_fp32 = benchmark_onnx(model_fp32)
lat_int8 = benchmark_onnx(model_int8)

print(f"\n--- RESULTS ---")
print(f"Latency FP32: {lat_fp32:.2f} ms (Avg)")
print(f"Latency INT8: {lat_int8:.2f} ms (Avg)")
print(f"Speedup: {lat_fp32/lat_int8:.2f}x")