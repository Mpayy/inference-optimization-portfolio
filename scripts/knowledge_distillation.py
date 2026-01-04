import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader
import torch.nn.functional as F
import time

# 1. SETUP CPU
torch.set_num_threads(4)
device = torch.device('cpu')

# 2. PREPARE MODELS
print("Loading Models...")
# Teacher: ResNet50 (Sudah pintar/Pre-trained)
teacher = models.resnet50(weights='DEFAULT').to(device)
teacher.eval() # Teacher tidak ikut latihan, cuma mengajar

# Student: ResNet18 (Otak lebih kecil, kita latih dari pre-trained juga biar cepat)
student = models.resnet18(weights='DEFAULT').to(device)
student.train() # Student yang akan di-update bobotnya

# 3. DATASET (CIFAR-10 Subset untuk Demo)
transform = transforms.Compose([
    transforms.Resize(224), # Resize agar cocok dengan ResNet
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])

# Kita pakai CIFAR10 karena downloadnya cepat
print("Preparing Data...")
train_dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
# Ambil cuma 100 gambar biar cepat di CPU i3
subset_indices = range(100) 
small_dataset = torch.utils.data.Subset(train_dataset, subset_indices)
train_loader = DataLoader(small_dataset, batch_size=8, shuffle=True)

# 4. DISTILLATION LOSS FUNCTION
def distillation_loss(student_logits, teacher_logits, labels, T=4.0, alpha=0.5):
    # Loss 1: Hard Label (CrossEntropy biasa)
    hard_loss = F.cross_entropy(student_logits, labels)
    
    # Loss 2: Soft Target (KL Divergence) - Meniru Guru
    distillation = nn.KLDivLoss(reduction='batchmean')(
        F.log_softmax(student_logits / T, dim=1),
        F.softmax(teacher_logits / T, dim=1)
    ) * (T * T)
    
    # Gabungan
    return alpha * hard_loss + (1 - alpha) * distillation

# 5. TRAINING LOOP (Simulasi)
optimizer = optim.SGD(student.parameters(), lr=0.001, momentum=0.9)
epochs = 1 # Cuma 1 epoch untuk demo

print("\n--- START DISTILLATION TRAINING ---")
start_time = time.time()

for epoch in range(epochs):
    running_loss = 0.0
    for i, (inputs, labels) in enumerate(train_loader):
        inputs, labels = inputs.to(device), labels.to(device)
        
        # Zero gradients
        optimizer.zero_grad()
        
        # Forward Pass Student
        student_logits = student(inputs)
        
        # Forward Pass Teacher (No Grad = Hemat memori)
        with torch.no_grad():
            teacher_logits = teacher(inputs)
        
        # Calculate Distillation Loss
        loss = distillation_loss(student_logits, teacher_logits, labels)
        
        # Backward Pass (Update Student)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        
        if i % 2 == 0:
            print(f"Batch {i}/{len(train_loader)} | Loss: {loss.item():.4f}")

total_time = time.time() - start_time
print(f"\nTraining Selesai dalam {total_time:.2f} detik.")
print("Student (ResNet18) sekarang memiliki 'pengetahuan' dari Teacher (ResNet50).")