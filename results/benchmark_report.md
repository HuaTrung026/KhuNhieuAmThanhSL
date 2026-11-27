# Báo Cáo Thực Nghiệm Đối Chứng: Bộ Lọc AI Học Sâu Nhân Quả vs Bộ Lọc DSP Truyền Thống

- **Tần số lấy mẫu:** `16000 Hz` (Mono, 16-bit PCM `.wav`)
- **Kích thước cụm mẫu streaming nhân quả:** `32 samples` (`2.00 ms`)
- **Mẫu Audio Demo & Biểu đồ trực quan:** `p257_183` (Input SNR = `0.18 dB`, lưu tại `results/audio_outputs/` chuẩn `PCM_16`)

## Bảng 1: Standard Benchmark (Tập Test Độc Lập VoiceBank-DEMAND — 80 Cặp Mẫu Thực Tế)

| Bộ lọc | SNR (dB) ↑ | SI-SNR (dB) ↑ | ΔSI-SNR (dB) ↑ | STOI (0-1) ↑ | Độ trễ 1 cụm 32 mẫu (ms) ↓ | RTF (Real-Time Factor) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bypass (Noisy)** | 8.36 | 8.36 | +0.00 | 0.921 | 0.0017 | 0.0009 |
| **Moving Average (M=16)** | 4.03 | 2.26 | -6.10 | 0.907 | 0.0482 | 0.0241 |
| **FIR Hamming (M=63)** | 6.39 | 6.02 | -2.34 | 0.912 | 0.0491 | 0.0246 |
| **Causal 1D-CNN Filter (ONNX)** | 12.71 | 12.55 | +4.19 | 0.917 | 0.1107 | 0.0554 |
| **Causal TCN Filter (ONNX)** | 14.77 | 14.63 | +6.27 | 0.914 | 0.2562 | 0.1281 |

## Bảng 2: Stress-Test Nhiễu Nặng (Trộn Tạp Âm Thực Tế DEMAND Ở 0 dB & 5 dB SNR)

### 2.1. Mức Nhiễu Nặng Cố Định `0 dB SNR` (Công suất tạp âm ngang bằng giọng nói)

| Bộ lọc | SNR (dB) ↑ | SI-SNR (dB) ↑ | ΔSI-SNR (dB) ↑ | STOI (0-1) ↑ | Độ trễ 1 cụm 32 mẫu (ms) ↓ | RTF (Real-Time Factor) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bypass (Noisy)** | -0.00 | 0.02 | +0.00 | 0.787 | 0.0017 | 0.0008 |
| **Moving Average (M=16)** | 0.17 | -2.61 | -2.63 | 0.777 | 0.0501 | 0.0250 |
| **FIR Hamming (M=63)** | 3.41 | 1.27 | +1.25 | 0.775 | 0.0488 | 0.0244 |
| **Causal 1D-CNN Filter (ONNX)** | 4.51 | 3.77 | +3.76 | 0.786 | 0.1103 | 0.0552 |
| **Causal TCN Filter (ONNX)** | 6.61 | 5.66 | +5.64 | 0.786 | 0.2425 | 0.1213 |

### 2.2. Mức Nhiễu Nặng Cố Định `5 dB SNR`

| Bộ lọc | SNR (dB) ↑ | SI-SNR (dB) ↑ | ΔSI-SNR (dB) ↑ | STOI (0-1) ↑ | Độ trễ 1 cụm 32 mẫu (ms) ↓ | RTF (Real-Time Factor) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bypass (Noisy)** | 5.00 | 5.01 | +0.00 | 0.847 | 0.0017 | 0.0009 |
| **Moving Average (M=16)** | 3.58 | 1.43 | -3.58 | 0.836 | 0.0475 | 0.0238 |
| **FIR Hamming (M=63)** | 4.79 | 3.36 | -1.65 | 0.834 | 0.0484 | 0.0242 |
| **Causal 1D-CNN Filter (ONNX)** | 8.31 | 7.80 | +2.79 | 0.846 | 0.1097 | 0.0549 |
| **Causal TCN Filter (ONNX)** | 10.10 | 9.69 | +4.68 | 0.846 | 0.2432 | 0.1217 |

### 2.3. Trung Bình Tổng Hợp Stress-Test (`0 dB` & `5 dB`)

| Bộ lọc | SNR (dB) ↑ | SI-SNR (dB) ↑ | ΔSI-SNR (dB) ↑ | STOI (0-1) ↑ | Độ trễ 1 cụm 32 mẫu (ms) ↓ | RTF (Real-Time Factor) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bypass (Noisy)** | 2.50 | 2.51 | +0.00 | 0.817 | 0.0017 | 0.0008 |
| **Moving Average (M=16)** | 1.88 | -0.59 | -3.10 | 0.807 | 0.0483 | 0.0241 |
| **FIR Hamming (M=63)** | 4.10 | 2.32 | -0.20 | 0.805 | 0.0491 | 0.0246 |
| **Causal 1D-CNN Filter (ONNX)** | 6.41 | 5.79 | +3.27 | 0.816 | 0.1089 | 0.0545 |
| **Causal TCN Filter (ONNX)** | 8.36 | 7.67 | +5.16 | 0.816 | 0.2490 | 0.1246 |

> **Ghi chú:** Chỉ số `PESQ` được lược bỏ tự động trên môi trường Windows không cài đặt trình biên dịch C++ (`Microsoft Visual C++ Build Tools`) cho thư viện `cypesq`.
