import torch
import torchvision.models as models
import time
import os
import copy
from torch.ao.quantization import quantize_fx # Library modern untuk otomatisasi

# --- 1. CONFIG ---
torch.set_num_threads(4) 
device = torch.device('cpu')

def measure_performance(model, input_tensor, label):
    print(f"Measuring {label}...")
    try:
        with torch.no_grad():
            for _ in range(5): # Warmup
                _ = model(input_tensor)
    except Exception as e:
        print(f"Warmup failed: {e}")
        return 0

    start_time = time.time()
    count = 50 
    with torch.no_grad():
        for _ in range(count):
            _ = model(input_tensor)
    
    total_time = time.time() - start_time
    avg_latency = (total_time / count) * 1000
    print(f"--> Result: {avg_latency:.2f} ms")
    return avg_latency

def main():
    print("--- STARTING OPTIMIZATION (FX MODE) ---")
    
    # A. Load Baseline
    print("1. Loading ResNet50 Baseline...")
    model_fp32 = models.resnet50(weights='DEFAULT')
    model_fp32.eval()

    # B. Prepare Configuration (Intel x86)
    # qconfig_mapping memberi tahu FX cara meng-quantize setiap bagian
    qconfig_mapping = torch.ao.quantization.get_default_qconfig_mapping("x86")
    
    # Contoh input wajib ada untuk FX menelusuri jalur (trace)
    input_data = torch.randn(1, 3, 224, 224)

    # C. Prepare (Otomatis Fusing & Handle Skip Connection)
    print("2. Preparing Model (Tracing & Fusing)...")
    # prepare_fx melakukan apa yang kita lakukan manual kemarin + fix error '+'
    model_prepared = quantize_fx.prepare_fx(model_fp32, qconfig_mapping, input_data)

    # D. Calibrate
    print("3. Calibrating with dummy data...")
    with torch.no_grad():
        # Loop 20x agar model belajar range data (min/max)
        for _ in range(20):
            model_prepared(torch.randn(1, 3, 224, 224))

    # E. Convert to INT8
    print("4. Converting to INT8...")
    model_int8 = quantize_fx.convert_fx(model_prepared)
    print("   Conversion Success!")

    # --- 4. EVALUATION ---
    print("\n--- BENCHMARK RESULTS (CPU i3-1215U) ---")
    
    # Baseline Test
    lat_fp32 = measure_performance(model_fp32, input_data, "FP32 (Original)")
    
    # Quantized Test
    lat_int8 = measure_performance(model_int8, input_data, "INT8 (Quantized)")

    # Save Results
    torch.save(model_fp32.state_dict(), "resnet50_fp32.pth")
    torch.save(model_int8.state_dict(), "resnet50_int8.pth")
    
    size_fp32 = os.path.getsize("resnet50_fp32.pth") / (1024*1024)
    size_int8 = os.path.getsize("resnet50_int8.pth") / (1024*1024)

    print("-" * 50)
    print(f"{'Metric':<20} | {'FP32':<10} | {'INT8':<10}")
    print("-" * 50)
    print(f"{'Latency (ms)':<20} | {lat_fp32:<10.2f} | {lat_int8:<10.2f}")
    print(f"{'Size (MB)':<20} | {size_fp32:<10.2f} | {size_int8:<10.2f}")
    if lat_int8 > 0:
        print(f"{'Speedup':<20} | {'1.0x':<10} | {lat_fp32/lat_int8:.2f}x")
    print(f"{'Compression':<20} | {'1.0x':<10} | {size_fp32/size_int8:.2f}x")

if __name__ == "__main__":
    main()