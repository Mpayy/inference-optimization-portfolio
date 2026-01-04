# Edge-AI Optimization: Real-Time Textile Defect Detection
> **Optimizing Deep Learning Inference on Intel i3 (Alder Lake) for Industrial Applications**

## 🎯 Project Overview
In industrial textile manufacturing, detecting defects in real-time requires a minimum of **20 FPS**, which translates to a maximum latency of **50ms per frame**. A standard ResNet50 model is too heavy (~119ms), causing frame drops and missing potential defects.

This project demonstrates a systematic optimization journey, reducing inference latency from **119.65ms** to a staggering **1.38ms** (an 86x speedup) on consumer-grade hardware, ensuring a significant "Latency Margin" for production stability.

## 💻 Hardware Specification
- **CPU:** Intel® Core™ i3-1215U (12th Gen Alder Lake)
- **Architecture:** Hybrid (2 Performance Cores + 4 Efficient Cores)
- **RAM:** 16GB DDR4
- **Optimizations Targeted:** Intel DL Boost, VNNI, AVX-512.

## 🚀 The Optimization Journey
I followed a 4-phase engineering approach to bridge the gap between "Research Models" and "Edge Deployment":

1.  **Phase 1: Deep Profiling:** Used PyTorch Profiler to identify bottlenecks in `mkldnn_convolution` operations.
2.  **Phase 2: Architectural Surgery:** Applied **Knowledge Distillation** to transfer "intelligence" from a heavy ResNet50 (Teacher) to a nimble ResNet18 (Student), combined with **Unstructured Pruning**.
3.  **Phase 3: Precision Engineering:** Implemented **Post-Training Quantization (PTQ)** to convert weights from FP32 to INT8, leveraging Intel-specific instructions.
4.  **Phase 4: Runtime Switching:** Evaluated specialized inference engines (**ONNX Runtime** and **OpenVINO**) to bypass Python's overhead.

## 📊 Final Benchmark Results

| Model Architecture | Optimization Engine | Precision | Latency (ms) | Speedup |
| :--- | :--- | :--- | :--- | :--- |
| **ResNet50 (Baseline)** | PyTorch | FP32 | 119.65 ms | 1.0x |
| ResNet50 (Pruned) | PyTorch | FP32 | 99.54 ms | 1.2x |
| ResNet50 (Quantized) | PyTorch | INT8 | 48.57 ms | 2.4x |
| ResNet18 (Student) | PyTorch | FP32 | 35.38 ms | 3.3x |
| **ResNet18 (Optimized)** | **ONNX Runtime** | **FP32** | **1.38 ms** | **86.7x** |
| ResNet18 | ONNX Runtime | INT8 | 2.67 ms | 44.8x* |
| ResNet18 | OpenVINO | FP32 | 2.86 ms | 41.8x |

*\*Note: INT8 showed higher latency on ResNet18 due to quantization overhead on very small graphs.*



## 💡 Key Engineering Insights
- **The Quantization Paradox:** On lightweight architectures like ResNet18, Dynamic Quantization can introduce overhead that exceeds the benefits of integer math. For small models, FP32 on a highly optimized graph (ONNX) is often the "Sweet Spot".
- **Hardware-Software Synergy:** Choosing an engine that speaks the hardware's "native language" (like ONNX Runtime for Alder Lake) is more effective than just throwing more hardware at the problem.
- **Latency Margin is Safety:** Reducing latency to 1.38ms isn't just about speed; it's about providing the CPU enough "breathing room" to handle I/O, camera streams, and alarm logic without crashing in a hot factory environment.

## 🛠️ How to Run
1. Install dependencies: `pip install -r requirements.txt` (Ensure `numpy<2.0`)
2. Run the deployment simulation: `python src/factory_deploy.py`