import torch
import torchvision.models as models
import time

def benchmark_cpu(model, input_data, label):
    # Warmup
    for _ in range(10):
        model(input_data)
    
    start = time.time()
    for _ in range(100):
        with torch.no_grad():
            _ = model(input_data)
    end = time.time()
    avg_latency = (end - start) / 100 * 1000
    print(f"{label} Latency: {avg_latency:.2f} ms")
    return avg_latency

# 1. SETUP
torch.set_num_threads(4)
input_data = torch.randn(1, 3, 224, 224)

# 2. LOAD MODELS
print("Loading models...")
resnet50 = models.resnet50(weights='DEFAULT').eval()
mobilenet_v2 = models.mobilenet_v2(weights='DEFAULT').eval()

# 3. RUN BENCHMARK
print("\n--- ARCHITECTURE COMPARISON ---")
lat_resnet = benchmark_cpu(resnet50, input_data, "ResNet50 (Heavyweight)")
lat_mobilenet = benchmark_cpu(mobilenet_v2, input_data, "MobileNetV2 (Lightweight)")

print(f"\nKesimpulan: MobileNetV2 {lat_resnet/lat_mobilenet:.2f}x lebih cepat dari ResNet50 secara default.")