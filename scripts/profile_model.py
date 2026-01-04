import torch
import torchvision.models as models
from torch.profiler import profile, record_function, ProfilerActivity

# 1. SETUP
torch.set_num_threads(4)
model_fp32 = models.resnet50(weights='DEFAULT').eval()
inputs = torch.randn(1, 3, 224, 224)

# 2. PROFILING FP32
print("Profiling FP32 model...")
with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof:
    with record_function("model_inference"):
        model_fp32(inputs)

# Cetak 10 operasi terlama
print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=10))

# 3. Kuis Visual: Mari kita lihat 'aten::convolution'
# Perhatikan berapa % CPU time yang dihabiskan di sana.