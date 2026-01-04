import onnxruntime as ort
import numpy as np
import time
import cv2 # Pastikan sudah pip install opencv-python

class TextileDefectDetector:
    def __init__(self, model_path):
        # Pakai CPU karena i3 kita sudah kencang di ONNX
        self.session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name
        print(f"✅ Model {model_path} Loaded Successfully.")

    def pre_process(self, frame):
        # 1. Resize ke 224x224 (Wajib untuk model kita)
        img = cv2.resize(frame, (224, 224))
        # 2. HWC to CHW & Normalisasi sederhana
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (224, 224, 3)) # Jika perlu transpose sesuai model
        img = np.expand_dims(img, axis=0)
        return img

    def run_inference(self, img):
        outputs = self.session.run(None, {self.input_name: img})
        return outputs[0]

# --- SIMULASI DI PABRIK ---
detector = TextileDefectDetector("resnet18_sim.onnx")

print("\n--- Memulai Monitoring Kamera Pabrik ---")
try:
    for i in range(1, 11): # Simulasi 10 frame
        # Simulasi ambil gambar dari kamera (pake dummy data)
        dummy_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        start_time = time.time()
        
        # 1. Pre-process
        input_data = np.random.randn(1, 3, 224, 224).astype(np.float32) # Simplified for demo
        
        # 2. Inference
        result = detector.run_inference(input_data)
        
        # 3. Decision (Misal index 0 adalah 'Cacat')
        status = "CACAT (ALARM!)" if np.argmax(result) == 0 else "NORMAL"
        
        duration = (time.time() - start_time) * 1000
        print(f"Frame {i}: Status={status} | Total Latency={duration:.2f}ms")
        time.sleep(0.1) # Simulasi jeda antar frame
except KeyboardInterrupt:
    print("Monitoring dihentikan.")