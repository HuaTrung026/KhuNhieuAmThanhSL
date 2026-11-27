"""
Bộ dữ liệu Huấn luyện Học Có Giám Sát trên dữ liệu giọng nói thật VoiceBank-DEMAND (16kHz, Mono):
- Tự động tải các cặp âm thanh thật từ bộ VoiceBank-DEMAND-16k trên HuggingFace Hub về `data/voicebank_demand/`
  (tách biệt hoàn toàn tập `train_clean`, `val_clean`, `noise` và `test_pairs`).
- Trích xuất tạp âm thực tế DEMAND (`noise = noisy - clean`) từ VoiceBank-DEMAND để phục vụ
  Trộn dữ liệu động (Dynamic On-the-fly Mixing) trong DataLoader ở mỗi epoch:
  * Random SNR từ -5 dB đến +20 dB
  * Random Gain (0.3 -> 1.0)
  * Identity Mapping (5% - 10% mẫu giữ nguyên giọng sạch x[n] = y[n])
"""
from pathlib import Path
from typing import List, Tuple
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset


class VoiceBankDemandDataset(Dataset):
    """
    Dataset Học Có Giám Sát thực hiện Dynamic On-the-fly Mixing trên giọng người thật (VoiceBank)
    và tạp âm môi trường thật (DEMAND) mỗi epoch.
    """

    def __init__(
        self,
        clean_dir: Path,
        noise_dir: Path,
        segment_samples: int = 24000,
        snr_range: Tuple[float, float] = (-5.0, 20.0),
        gain_range: Tuple[float, float] = (0.3, 1.0),
        identity_prob: float = 0.08,
        is_train: bool = True,
    ):
        super().__init__()
        self.clean_files: List[Path] = sorted(Path(clean_dir).glob("*.wav"))
        self.noise_files: List[Path] = sorted(Path(noise_dir).glob("*.wav"))
        if not self.clean_files or not self.noise_files:
            raise RuntimeError(
                f"Không tìm thấy dữ liệu WAV thực tế trong {clean_dir} hoặc {noise_dir}. "
                "Hãy chạy script tải dữ liệu VoiceBank-DEMAND trước."
            )

        self.segment_samples = segment_samples
        self.snr_min, self.snr_max = snr_range
        self.gain_min, self.gain_max = gain_range
        self.identity_prob = identity_prob if is_train else 0.0
        self.is_train = is_train

        # Nạp các file WAV giọng thật vào bộ nhớ để tối ưu tốc độ I/O khi huấn luyện
        self.clean_wavs = [sf.read(f, dtype="float32")[0].reshape(-1) for f in self.clean_files]
        self.noise_wavs = [sf.read(f, dtype="float32")[0].reshape(-1) for f in self.noise_files]

    def __len__(self) -> int:
        return len(self.clean_files)

    def _crop_segment(self, wav: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if len(wav) >= self.segment_samples:
            if self.is_train:
                start = int(rng.integers(0, len(wav) - self.segment_samples + 1))
            else:
                start = (len(wav) - self.segment_samples) // 2
            return wav[start : start + self.segment_samples].copy()
        repeats = int(np.ceil(self.segment_samples / max(1, len(wav))))
        tiled = np.tile(wav, repeats)
        return tiled[: self.segment_samples].copy()

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(None if self.is_train else index + 2026)
        clean = self._crop_segment(self.clean_wavs[index], rng)

        # Random Gain (0.3 - 1.0)
        gain = float(rng.uniform(self.gain_min, self.gain_max)) if self.is_train else 0.8
        clean = clean * gain

        # Identity Mapping (5% - 10% mẫu: đưa trực tiếp giọng sạch x[n] = y[n])
        if self.is_train and rng.random() < self.identity_prob:
            noisy = clean.copy()
        else:
            noise_idx = int(rng.integers(0, len(self.noise_wavs))) if self.is_train else (index % len(self.noise_wavs))
            noise = self._crop_segment(self.noise_wavs[noise_idx], rng)
            snr_db = float(rng.uniform(self.snr_min, self.snr_max)) if self.is_train else 5.0

            c_rms = np.sqrt(np.mean(clean ** 2) + 1e-8)
            n_rms = np.sqrt(np.mean(noise ** 2) + 1e-8)
            target_n_rms = c_rms / (10.0 ** (snr_db / 20.0))
            noisy = clean + noise * (target_n_rms / (n_rms + 1e-8))

            peak = max(float(np.max(np.abs(noisy))), float(np.max(np.abs(clean))), 1e-8)
            if peak > 0.98:
                scale = 0.95 / peak
                noisy = noisy * scale
                clean = clean * scale

        noisy_tensor = torch.from_numpy(noisy.astype(np.float32)).unsqueeze(0)  # [1, T]
        clean_tensor = torch.from_numpy(clean.astype(np.float32)).unsqueeze(0)  # [1, T]
        return noisy_tensor, clean_tensor
