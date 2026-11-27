"""
Script tải và giải nén bộ dữ liệu chuẩn quốc tế VoiceBank-DEMAND (16kHz, Mono) quy mô lớn
từ kho lưu trữ HuggingFace Hub (`JacobLinCool/VoiceBank-DEMAND-16k`).

Quy mô giải nén chuẩn theo yêu cầu nâng cấp:
- `train_clean/`: 2,200 file giọng nói sạch thật (16kHz Mono) từ nhiều người nói khác nhau.
- `val_clean/`  : 200 file giọng nói sạch thật tách biệt hoàn toàn để đánh giá validation.
- `noise/`      : 350 file tạp âm môi trường thật DEMAND (`noise = noisy - clean`) đa dạng môi trường
                  (quán cà phê, đường phố, quạt, văn phòng, bếp, xe hơi, tàu điện).
- `test_pairs/` : 80 cặp `(clean, noisy)` từ tập Test độc lập của VoiceBank-DEMAND.
"""
import io
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import soundfile as sf
from huggingface_hub import hf_hub_download

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import DATA_DIR


def _decode_audio_cell(cell) -> Tuple[np.ndarray, int]:
    """Giải mã cột audio trong file Parquet của HuggingFace."""
    if isinstance(cell, dict):
        if "bytes" in cell and cell["bytes"] is not None:
            wav, sr = sf.read(io.BytesIO(cell["bytes"]), dtype="float32")
            return wav.reshape(-1), int(sr)
        if "array" in cell and cell["array"] is not None:
            sr = int(cell.get("sampling_rate", 16000))
            return np.asarray(cell["array"], dtype=np.float32).reshape(-1), sr
    raise ValueError(f"Định dạng cột audio không xác định: {type(cell)}")


def download_and_prepare_voicebank_demand(
    max_train_samples: int = 2200,
    max_val_samples: int = 200,
    max_noise_samples: int = 350,
    max_test_pairs: int = 80,
) -> Path:
    train_clean_dir = DATA_DIR / "train_clean"
    val_clean_dir = DATA_DIR / "val_clean"
    noise_dir = DATA_DIR / "noise"
    test_pairs_dir = DATA_DIR / "test_pairs"

    for d in [train_clean_dir, val_clean_dir, noise_dir, test_pairs_dir]:
        d.mkdir(parents=True, exist_ok=True)

    existing_train = len(list(train_clean_dir.glob("*.wav")))
    existing_val = len(list(val_clean_dir.glob("*.wav")))
    existing_noise = len(list(noise_dir.glob("*.wav")))
    existing_test = len(list(test_pairs_dir.glob("*_clean.wav")))

    if (
        existing_train >= max_train_samples
        and existing_val >= max_val_samples
        and existing_noise >= max_noise_samples
        and existing_test >= max_test_pairs
    ):
        print(
            f"Bộ dữ liệu VoiceBank-DEMAND 16kHz quy mô lớn đã sẵn sàng tại: {DATA_DIR}\n"
            f"  - Train clean : {existing_train} files\n"
            f"  - Val clean   : {existing_val} files\n"
            f"  - DEMAND noise: {existing_noise} files\n"
            f"  - Test pairs  : {existing_test} cặp"
        )
        return DATA_DIR

    # Dọn các thư mục con để giải nén đồng bộ tránh trùng lặp giữa train và val
    for d in [train_clean_dir, val_clean_dir, noise_dir, test_pairs_dir]:
        for f in d.glob("*.wav"):
            f.unlink()

    repo_id = "JacobLinCool/VoiceBank-DEMAND-16k"
    train_shards = [
        "data/train-00000-of-00005.parquet",
        "data/train-00001-of-00005.parquet",
    ]

    dfs = []
    for shard_name in train_shards:
        print(f"Đang tải shard Train `{shard_name}` từ HuggingFace Hub ({repo_id})...")
        p_path = hf_hub_download(repo_id=repo_id, filename=shard_name, repo_type="dataset")
        dfs.append(pd.read_parquet(p_path))

    df_train = pd.concat(dfs, ignore_index=True)
    print(f"Tổng số mẫu trong 2 shard Train đã nạp: {len(df_train)} mẫu.")

    total_needed = max_train_samples + max_val_samples
    df_subset = df_train.iloc[: min(total_needed, len(df_train))]

    train_count = 0
    val_count = 0
    noise_count = 0

    # Lấy mẫu tạp âm trải đều trên toàn bộ tập train để bao phủ đa dạng môi trường DEMAND
    noise_stride = max(1, max_train_samples // max_noise_samples)

    for idx, row in df_subset.iterrows():
        sample_id = str(row.get("id", f"sample_{idx:05d}"))
        clean_wav, sr = _decode_audio_cell(row["clean"])
        noisy_wav, _ = _decode_audio_cell(row["noisy"])

        min_len = min(len(clean_wav), len(noisy_wav))
        clean_wav = clean_wav[:min_len]
        noisy_wav = noisy_wav[:min_len]
        demand_noise = noisy_wav - clean_wav

        if train_count < max_train_samples:
            sf.write(train_clean_dir / f"{sample_id}.wav", clean_wav, sr)
            if (
                noise_count < max_noise_samples
                and (train_count % noise_stride == 0 or noise_count < 50)
                and np.sqrt(np.mean(demand_noise ** 2)) > 2e-3
            ):
                sf.write(noise_dir / f"demand_noise_{sample_id}.wav", demand_noise, sr)
                noise_count += 1
            train_count += 1
        elif val_count < max_val_samples:
            sf.write(val_clean_dir / f"{sample_id}.wav", clean_wav, sr)
            val_count += 1

    # Nếu số mẫu noise có RMS > 2e-3 chưa đủ max_noise_samples thì lấy bổ sung từ các hàng còn lại
    if noise_count < max_noise_samples:
        for idx, row in df_subset.iterrows():
            if noise_count >= max_noise_samples:
                break
            sample_id = str(row.get("id", f"sample_{idx:05d}"))
            target_f = noise_dir / f"demand_noise_{sample_id}.wav"
            if target_f.exists():
                continue
            clean_wav, sr = _decode_audio_cell(row["clean"])
            noisy_wav, _ = _decode_audio_cell(row["noisy"])
            min_len = min(len(clean_wav), len(noisy_wav))
            demand_noise = noisy_wav[:min_len] - clean_wav[:min_len]
            if np.sqrt(np.mean(demand_noise ** 2)) > 5e-4:
                sf.write(target_f, demand_noise, sr)
                noise_count += 1

    print(f"Đang tải tập Test độc lập từ HuggingFace Hub ({repo_id})...")
    test_parquet = hf_hub_download(
        repo_id=repo_id,
        filename="data/test-00000-of-00001.parquet",
        repo_type="dataset",
    )
    df_test = pd.read_parquet(test_parquet)
    print(f"Đã đọc shard Test độc lập: {len(df_test)} mẫu thực tế.")

    # Chọn trải đều các mẫu trong tập Test độc lập để có đủ cả mẫu nhiễu nặng (0-2 dB) lẫn nhiễu vừa (5-15 dB)
    test_indices = np.linspace(0, len(df_test) - 1, num=min(max_test_pairs, len(df_test)), dtype=int)
    test_count = 0
    for idx in test_indices:
        row = df_test.iloc[int(idx)]
        sample_id = str(row.get("id", f"test_{idx:04d}"))
        clean_wav, sr = _decode_audio_cell(row["clean"])
        noisy_wav, _ = _decode_audio_cell(row["noisy"])
        min_len = min(len(clean_wav), len(noisy_wav))
        sf.write(test_pairs_dir / f"{sample_id}_clean.wav", clean_wav[:min_len], sr)
        sf.write(test_pairs_dir / f"{sample_id}_noisy.wav", noisy_wav[:min_len], sr)
        test_count += 1

    print(
        f"Hoàn tất giải nén VoiceBank-DEMAND 16kHz quy mô lớn:\n"
        f"  - Train clean : {train_count} files ({train_clean_dir})\n"
        f"  - Val clean   : {val_count} files ({val_clean_dir})\n"
        f"  - DEMAND noise: {noise_count} files ({noise_dir})\n"
        f"  - Test pairs  : {test_count} cặp độc lập ({test_pairs_dir})"
    )
    return DATA_DIR


if __name__ == "__main__":
    download_and_prepare_voicebank_demand()
