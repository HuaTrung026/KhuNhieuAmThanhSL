"""
Cấu hình trung tâm cho hệ thống Khử Nhiễu Âm Thanh Thời Gian Thực (Supervised Causal Deep Filtering).
Hỗ trợ tăng tốc phần cứng GPU (CUDA / ROCm / DirectML) và suy luận thời gian thực Stateful ONNX trên CPU.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "voicebank_demand"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"


@dataclass
class AudioConfig:
    sample_rate: int = 16000
    chunk_size: int = 32          # Cụm mẫu xử lý nhân quả của thuật toán (32 samples = 2.0 ms)
    driver_block_size: int = 1024 # Hardware blocksize của sounddevice driver (1024 samples = 64 ms, chống underrun)
    ma_window: int = 16           # Cửa sổ bộ lọc Trung bình trượt (Moving Average)
    fir_num_taps: int = 63        # Bậc lọc FIR cửa sổ Hamming
    fir_lowcut: float = 300.0     # Tần số cắt dưới dải giọng nói (Hz)
    fir_highcut: float = 3400.0   # Tần số cắt trên dải giọng nói (Hz)


@dataclass
class ModelConfig:
    # Causal 1D-CNN (Hướng 1 - AI Baseline: K=15, 4 tầng -> R = 57 samples ~ 3.56 ms)
    cnn_channels: int = 32
    cnn_kernel_size: int = 15
    cnn_num_layers: int = 4

    # Causal TCN (Hướng 2 - AI Chủ lực: d = [1, 2, 4, 8, 16, 32, 64], K=7 -> R = 769 samples ~ 48.06 ms)
    tcn_channels: int = 40
    tcn_kernel_size: int = 7
    tcn_dilations: List[int] = field(default_factory=lambda: [1, 2, 4, 8, 16, 32, 64])


@dataclass
class TrainConfig:
    segment_seconds: float = 1.0          # Độ dài đoạn mẫu huấn luyện (1.0s = 16.000 samples)
    batch_size: int = 32
    epochs: int = 30
    lr: float = 2.5e-3
    weight_decay: float = 1e-4
    grad_clip: float = 5.0

    # Trọng số hàm mất mát: khóa chặt biên độ 1:1 ngay từ Epoch 1 (không dùng g_star hậu xử lý)
    l1_weight: float = 20.0
    alpha_snr: float = 0.50
    alpha_sisnr: float = 0.50
    beta_stft: float = 0.35

    # Tham số trộn dữ liệu động (Dynamic On-the-fly Mixing - tập trung dải nhiễu khó)
    snr_min_db: float = -5.0
    snr_max_db: float = 15.0
    gain_min: float = 0.3
    gain_max: float = 1.0
    identity_prob: float = 0.05           # 5% mẫu sạch hoàn toàn (x[n] = y[n])
