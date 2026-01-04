import torch
import torch.nn.utils.prune as prune
import torchvision.models as models
import time

# 1. SETUP
device = torch.device('cpu')
model = models.resnet50(weights='DEFAULT').to(device)

# Pilih salah satu layer spesifik untuk melihat hasil pruning
# Kita pilih conv1 (layer paling depan)
module = model.conv1

# 2. SEBELUM PRUNING
print(f"Sparsity di conv1 sebelum: {100. * float(torch.sum(module.weight == 0)) / module.weight.nelement():.2f}%")

# 3. EKSEKUSI PRUNING (L1 Unstructured)
# Kita buang 30% koneksi yang paling lemah (bobot terkecil)
prune.l1_unstructured(module, name="weight", amount=0.3)

# 4. SESUDAH PRUNING
print(f"Sparsity di conv1 setelah: {100. * float(torch.sum(module.weight == 0)) / module.weight.nelement():.2f}%")

# 5. TEST LATENCY SEDERHANA
input_tensor = torch.randn(1, 3, 224, 224)
start = time.time()
for _ in range(50):
    with torch.no_grad():
        _ = model(input_tensor)
print(f"Inference Time setelah Pruning: {(time.time() - start)/50*1000:.2f} ms")

# Menghapus 'mask' agar pruning jadi permanen
prune.remove(module, 'weight')