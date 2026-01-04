import torch
import torchvision.models as models
import time
import os
from torch.ao.quantization import quantize_fx

def get_model_size(model_path):
    size = os.path.getsize(model_path) / (1024 * 1024)
    return size

def benchmark(model, input_data, name):
    # Warmup
    for _ in range(10):
        model(input_data)
    
    # Measure
    start = time.time()
    for _ in range(100):
        with torch.no_grad():
            model(input_data)
    end = time.time()
    
    latency = (end - start) / 100 * 1000
    return latency

# Setup
torch.set_num_threads(4)
input_data = torch.randn(1, 3, 224, 224)

# 1. Baseline FP32
model_fp32 = models.resnet50(weights='DEFAULT').eval()
lat_fp32 = benchmark(model_fp32, input_data, "FP32")
torch.save(model_fp32.state_dict(), "resnet50_fp32.pth")

# 2. Optimized INT8 (FX Mode)
qconfig_mapping = torch.ao.quantization.get_default_qconfig_mapping("x86")
model_prepared = quantize_fx.prepare_fx(model_fp32, qconfig_mapping, input_data)
model_int8 = quantize_fx.convert_fx(model_prepared)
lat_int8 = benchmark(model_int8, input_data, "INT8")
torch.save(model_int8.state_dict(), "resnet50_int8.pth")

# Summary Table
print("\n" + "="*50)
print(f"{'METRIC':<20} | {'FP32 (Baseline)':<15} | {'INT8 (Optimized)':<15}")
print("-" * 50)
print(f"{'Latency (ms)':<20} | {lat_fp32:<15.2f} | {lat_int8:<15.2f}")
print(f"{'Model Size (MB)':<20} | {get_model_size('resnet50_fp32.pth'):<15.2f} | {get_model_size('resnet50_int8.pth'):<15.2f}")
print(f"{'Speedup':<20} | {'1.00x':<15} | {lat_fp32/lat_int8:<15.2f}x")
print(f"{'Reduction':<20} | {'0%':<15} | {(1 - get_model_size('resnet50_int8.pth')/get_model_size('resnet50_fp32.pth'))*100:<15.2f}%")
print("="*50)