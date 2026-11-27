# KhuNhieuAmThanhSL

Hệ thống khử nhiễu âm thanh giọng nói theo thời gian thực trên miền thời gian (`16 kHz`, cụm nhân quả `32 samples = 2.0 ms`) sử dụng **Causal 1D-CNN** và **Causal TCN** (học có giám sát trên tập VoiceBank-DEMAND, xuất Stateful Layer-Cache ONNX chạy CPU `RTF < 0.2`) đối chứng với bộ lọc DSP truyền thống (**Moving Average**, **FIR Hamming**).

## Cài đặt & Chạy nhanh

```powershell
# 1. Tải dữ liệu giọng nói thật VoiceBank-DEMAND 16kHz
python training/download_voicebank_demand.py

# 2. Huấn luyện trên GPU (CUDA / DirectML) & xuất Stateful ONNX
python training/train.py

# 3. Chạy Benchmark đối chứng 2 bảng (Standard Test + Stress-Test 0dB/5dB)
python evaluation/benchmark.py

# 4. Mở ứng dụng Desktop demo thời gian thực
python app/main_gui.py
```
