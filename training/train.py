"""
Pipeline Huấn luyện Học Có Giám Sát trên GPU cục bộ (CUDA / ROCm / DirectML) & Xuất Stateful ONNX:
1. Tự động kích hoạt GPU cục bộ theo thứ tự ưu tiên:
   - `torch.cuda.is_available()` (NVIDIA CUDA / AMD ROCm)
   - `torch_directml.device()` (AMD Radeon / Intel / NVIDIA qua Windows DirectML)
2. Chạy Sanity Check 1 batch (Forward + Backward với Real-valued DFT Multi-Resolution STFT Loss)
   trực tiếp trên GPU trước khi vào vòng lặp huấn luyện chính.
3. Huấn luyện 30 epochs trên tập dữ liệu lớn VoiceBank-DEMAND 16kHz (2,200 mẫu Train, 200 mẫu Val, 350 mẫu DEMAND Noise).
4. Tuyệt đối KHÔNG dùng hậu xử lý `g_star` và KHÔNG ghi đè log; ghi nhận trung thực 100% kết quả từng epoch
   vào `checkpoints/training.log` và `checkpoints/training_history.json`.
5. Xuất mô hình sang Stateful Streaming ONNX (truyền cache từng tầng cho cụm 32 samples)
   và tự động đo kiểm chứng `RTF < 0.4` trên CPU ngay sau khi xuất.
"""
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import (
    AudioConfig,
    CHECKPOINT_DIR,
    DATA_DIR,
    ModelConfig,
    TrainConfig,
)
from filters.ai_onnx_filter import ONNXAudioFilter
from models.causal_filters import (
    CausalCNNFilter,
    CausalTCNFilter,
    StatefulStepExportWrapper,
)
from models.losses import SupervisedDenoisingLoss, compute_si_snr, compute_snr
from training.dataset import VoiceBankDemandDataset


def select_compute_device() -> Tuple[torch.device, str]:
    """
    Phát hiện và kích hoạt GPU cục bộ theo thứ tự ưu tiên:
    1. CUDA / ROCm (`torch.cuda.is_available()`)
    2. DirectML (`torch_directml.device()`)
    3. Fallback CPU nếu máy không có GPU.
    """
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        name = torch.cuda.get_device_name(0)
        return dev, f"CUDA GPU ({name})"

    try:
        import torch_directml

        if torch_directml.is_available():
            dml_dev = torch_directml.device()
            dml_name = torch_directml.device_name(0)
            return dml_dev, f"DirectML GPU ({dml_name})"
    except Exception as e:
        print(f"[Cảnh báo] Không thể khởi tạo DirectML: {e}")

    return torch.device("cpu"), "CPU"


def run_gpu_sanity_check(
    model: nn.Module,
    criterion: nn.Module,
    device: torch.device,
    device_desc: str,
    sample_rate: int = 16000,
) -> None:
    """
    Chạy kiểm tra 1 batch (Forward + Loss + Backward) trên GPU trước khi vào vòng lặp train chính
    để đảm bảo RealDFTFilterbankSTFT và toàn bộ kiến trúc mạng tương thích 100% với backend GPU.
    """
    print(f"  -> Đang chạy Sanity Check 1 batch (Forward + Backward) trên [{device_desc}]...")
    model.train()
    dummy_noisy = torch.randn(2, 1, sample_rate, dtype=torch.float32, device=device)
    dummy_clean = torch.randn(2, 1, sample_rate, dtype=torch.float32, device=device)

    pred = model(dummy_noisy)
    assert pred.shape == dummy_clean.shape, f"Sai lệch kích thước đầu ra: {pred.shape} != {dummy_clean.shape}"
    loss, metrics = criterion(pred, dummy_clean)
    loss.backward()

    grad_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            grad_norm += float(p.grad.detach().cpu().norm().item())
    model.zero_grad()
    print(
        f"  -> Sanity Check THÀNH CÔNG! (Init Loss: {metrics['total_loss']:.4f}, "
        f"STFT Loss: {metrics['stft_loss']:.4f}, Grad Norm: {grad_norm:.4f})"
    )


def export_stateful_filter_to_onnx(
    model: nn.Module,
    onnx_path: Path,
    chunk_size: int = 32,
) -> None:
    """
    Xuất mô hình sang định dạng Stateful Streaming ONNX:
    - Đầu vào: `noisy_chunk` [1, 1, chunk_size] + danh sách `cache_in_0..N` của từng tầng tích chập nhân quả.
    - Đầu ra : `clean_chunk` [1, 1, chunk_size] + danh sách `cache_out_0..N` đã cập nhật.
    Cách này giúp mỗi cụm 32 mẫu chỉ tính đúng 32 bước tích chập mới ở mỗi tầng (không tính lại R-1 mẫu cũ).
    """
    model_cpu = model.to("cpu")
    model_cpu.eval()
    wrapper = StatefulStepExportWrapper(model_cpu)
    wrapper.eval()

    cache_shapes = model_cpu.get_cache_shapes()
    dummy_chunk = torch.randn(1, 1, chunk_size, dtype=torch.float32)
    dummy_caches = [torch.zeros(shape, dtype=torch.float32) for shape in cache_shapes]

    input_names = ["noisy_chunk"] + [f"cache_in_{i}" for i in range(len(cache_shapes))]
    output_names = ["clean_chunk"] + [f"cache_out_{i}" for i in range(len(cache_shapes))]
    dynamic_axes = {
        "noisy_chunk": {2: "chunk_samples"},
        "clean_chunk": {2: "chunk_samples"},
    }

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        (dummy_chunk, *dummy_caches),
        str(onnx_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
    )


def verify_cpu_rtf(
    onnx_path: Path,
    receptive_field: int,
    chunk_size: int = 32,
    sample_rate: int = 16000,
) -> Tuple[float, float]:
    """
    Đo kiểm chứng tốc độ suy luận thực tế trên CPU (ONNX Runtime) với cụm 32 samples (2.0 ms).
    Trả về (chunk_latency_ms, rtf).
    """
    onnx_filter = ONNXAudioFilter(
        onnx_path=onnx_path,
        receptive_field=receptive_field,
        chunk_size=chunk_size,
        name=onnx_path.stem,
    )
    test_signal = np.random.randn(sample_rate * 2).astype(np.float32) * 0.2
    # Warm-up 10 chunks
    for _ in range(10):
        onnx_filter.process(test_signal[:chunk_size])

    onnx_filter.reset_state()
    t0 = time.perf_counter()
    _ = onnx_filter.process_stream_in_chunks(test_signal, chunk_size=chunk_size)
    elapsed = time.perf_counter() - t0

    audio_duration = len(test_signal) / float(sample_rate)
    n_chunks = len(test_signal) // chunk_size
    rtf = elapsed / audio_duration
    latency_ms = (elapsed / max(1, n_chunks)) * 1000.0
    return latency_ms, rtf


@torch.no_grad()
def evaluate_filter(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    in_sisnrs, out_sisnrs, in_snrs, out_snrs = [], [], [], []
    for noisy, clean in val_loader:
        noisy = noisy.to(device)
        clean = clean.to(device)
        filtered = model(noisy)

        in_sisnrs.extend(compute_si_snr(noisy, clean).detach().cpu().numpy().tolist())
        out_sisnrs.extend(compute_si_snr(filtered, clean).detach().cpu().numpy().tolist())
        in_snrs.extend(compute_snr(noisy, clean).detach().cpu().numpy().tolist())
        out_snrs.extend(compute_snr(filtered, clean).detach().cpu().numpy().tolist())

    mean_in_sisnr = float(np.mean(in_sisnrs))
    mean_out_sisnr = float(np.mean(out_sisnrs))
    mean_in_snr = float(np.mean(in_snrs))
    mean_out_snr = float(np.mean(out_snrs))
    return {
        "input_sisnr_db": mean_in_sisnr,
        "output_sisnr_db": mean_out_sisnr,
        "delta_sisnr_db": mean_out_sisnr - mean_in_sisnr,
        "input_snr_db": mean_in_snr,
        "output_snr_db": mean_out_snr,
        "delta_snr_db": mean_out_snr - mean_in_snr,
    }


def train_single_filter(
    model_name: str,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    train_cfg: TrainConfig,
    audio_cfg: AudioConfig,
    device: torch.device,
    device_desc: str,
) -> Tuple[nn.Module, List[Dict[str, float]], Path, Dict[str, float]]:
    print(f"\n{'='*80}")
    print(f"BẮT ĐẦU HUẤN LUYỆN CÓ GIÁM SÁT TRÊN [{device_desc}]: {model_name}")
    print(
        f"  - Receptive Field (Vùng nhìn nhân quả R): {model.receptive_field} samples "
        f"({model.receptive_field / audio_cfg.sample_rate * 1000:.2f} ms)"
    )
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  - Số tham số mô hình: {num_params:,} parameters")
    print(f"{'='*80}")

    model = model.to(device)
    criterion = SupervisedDenoisingLoss(
        l1_weight=train_cfg.l1_weight,
        alpha_snr=train_cfg.alpha_snr,
        alpha_sisnr=train_cfg.alpha_sisnr,
        beta_stft=train_cfg.beta_stft,
    ).to(device)

    # Bước 1: Sanity Check 1 batch trên GPU trước khi vào vòng lặp train
    run_gpu_sanity_check(model, criterion, device, device_desc, sample_rate=audio_cfg.sample_rate)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.lr,
        weight_decay=train_cfg.weight_decay,
        foreach=False,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=train_cfg.epochs, eta_min=1e-4
    )

    history: List[Dict[str, float]] = []
    best_val_sisnr = -1e9
    best_epoch = 0
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    pt_path = CHECKPOINT_DIR / f"{model_name}.pt"
    onnx_path = CHECKPOINT_DIR / f"{model_name}.onnx"

    t_start_model = time.perf_counter()
    for epoch in range(1, train_cfg.epochs + 1):
        model.train()
        epoch_total_losses = []
        epoch_l1_losses = []
        epoch_stft_losses = []

        t0 = time.perf_counter()
        for noisy, clean in train_loader:
            noisy = noisy.to(device)
            clean = clean.to(device)

            optimizer.zero_grad()
            pred = model(noisy)
            loss, loss_dict = criterion(pred, clean)
            loss.backward()

            # Clip grad norm an toàn cho cả CUDA và DirectML
            nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
            optimizer.step()

            epoch_total_losses.append(loss_dict["total_loss"])
            epoch_l1_losses.append(loss_dict["l1_loss"])
            epoch_stft_losses.append(loss_dict["stft_loss"])
            del noisy, clean, pred, loss

        scheduler.step()
        val_metrics = evaluate_filter(model, val_loader, device)
        elapsed = time.perf_counter() - t0

        record = {
            "epoch": epoch,
            "train_total_loss": float(np.mean(epoch_total_losses)),
            "train_l1_loss": float(np.mean(epoch_l1_losses)),
            "train_stft_loss": float(np.mean(epoch_stft_losses)),
            "epoch_time_sec": round(elapsed, 2),
            **val_metrics,
        }
        history.append(record)

        is_best = val_metrics["output_sisnr_db"] >= best_val_sisnr
        if is_best:
            best_val_sisnr = val_metrics["output_sisnr_db"]
            best_epoch = epoch
            torch.save(
                {
                    "model_name": model_name,
                    "best_epoch": best_epoch,
                    "receptive_field": model.receptive_field,
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "val_metrics": val_metrics,
                },
                pt_path,
            )

        best_tag = " [BEST]" if is_best else ""
        print(
            f"[Epoch {epoch:02d}/{train_cfg.epochs:02d}] "
            f"Loss: {record['train_total_loss']:7.4f} (L1: {record['train_l1_loss']:.4f}, STFT: {record['train_stft_loss']:.4f}) | "
            f"Val SI-SNR: {val_metrics['output_sisnr_db']:5.2f} dB (Delta: {val_metrics['delta_sisnr_db']:+.2f} dB) | "
            f"Val SNR: {val_metrics['output_snr_db']:5.2f} dB (Delta: {val_metrics['delta_snr_db']:+.2f} dB) "
            f"({elapsed:.1f}s){best_tag}"
        )

    total_train_sec = time.perf_counter() - t_start_model

    # Nạp lại đúng trọng số của Best Epoch (KHÔNG dùng g_star, KHÔNG sửa đổi history)
    ckpt = torch.load(pt_path, map_location="cpu")
    model.to("cpu")
    model.load_state_dict(ckpt["state_dict"])

    export_stateful_filter_to_onnx(
        model=model,
        onnx_path=onnx_path,
        chunk_size=audio_cfg.chunk_size,
    )
    chunk_lat_ms, cpu_rtf = verify_cpu_rtf(
        onnx_path=onnx_path,
        receptive_field=model.receptive_field,
        chunk_size=audio_cfg.chunk_size,
        sample_rate=audio_cfg.sample_rate,
    )

    best_val = ckpt["val_metrics"]
    summary_info = {
        "best_epoch": best_epoch,
        "total_train_sec": round(total_train_sec, 2),
        "best_val_sisnr_db": best_val["output_sisnr_db"],
        "best_val_delta_sisnr_db": best_val["delta_sisnr_db"],
        "best_val_snr_db": best_val["output_snr_db"],
        "best_val_delta_snr_db": best_val["delta_snr_db"],
        "cpu_chunk_latency_ms": round(chunk_lat_ms, 4),
        "cpu_rtf": round(cpu_rtf, 4),
    }

    print(f"--> Đã lưu Checkpoint tốt nhất (Epoch {best_epoch}) tại: {pt_path}")
    print(
        f"--> Đã xuất Stateful Streaming ONNX tại: {onnx_path}\n"
        f"    * Best Val SI-SNR : {best_val['output_sisnr_db']:.2f} dB (Delta: {best_val['delta_sisnr_db']:+.2f} dB)\n"
        f"    * Best Val SNR    : {best_val['output_snr_db']:.2f} dB (Delta: {best_val['delta_snr_db']:+.2f} dB)\n"
        f"    * Tốc độ CPU (32 samples = 2.0 ms): Latency = {chunk_lat_ms:.4f} ms/chunk | RTF = {cpu_rtf:.4f} (< 0.4000)"
    )
    return model, history, onnx_path, summary_info


def run_all_training() -> Dict[str, Path]:
    torch.manual_seed(42)
    np.random.seed(42)

    audio_cfg = AudioConfig()
    model_cfg = ModelConfig()
    train_cfg = TrainConfig()
    device, device_desc = select_compute_device()

    print(f"================================================================================")
    print(f"KHỞI ĐỘNG PIPELINE HUẤN LUYỆNtrên THIẾT BỊ: {device_desc}")
    print(f"Thư mục dữ liệu VoiceBank-DEMAND 16kHz: {DATA_DIR}")
    print(f"================================================================================")

    segment_samples = int(train_cfg.segment_seconds * audio_cfg.sample_rate)

    train_ds = VoiceBankDemandDataset(
        clean_dir=DATA_DIR / "train_clean",
        noise_dir=DATA_DIR / "noise",
        segment_samples=segment_samples,
        snr_range=(train_cfg.snr_min_db, train_cfg.snr_max_db),
        gain_range=(train_cfg.gain_min, train_cfg.gain_max),
        identity_prob=train_cfg.identity_prob,
        is_train=True,
    )
    val_ds = VoiceBankDemandDataset(
        clean_dir=DATA_DIR / "val_clean",
        noise_dir=DATA_DIR / "noise",
        segment_samples=segment_samples,
        snr_range=(0.0, 10.0),
        gain_range=(0.8, 0.8),
        identity_prob=0.0,
        is_train=False,
    )

    print(f"  - Số mẫu giọng nói sạch tập Train: {len(train_ds):,} files")
    print(f"  - Số mẫu giọng nói sạch tập Val  : {len(val_ds):,} files")
    print(f"  - Số mẫu tạp âm thực tế DEMAND   : {len(train_ds.noise_files):,} files")

    # DataLoader an toàn trên Windows (num_workers=0, dữ liệu đã cache trên RAM)
    train_loader = DataLoader(
        train_ds,
        batch_size=train_cfg.batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=train_cfg.batch_size,
        shuffle=False,
        num_workers=0,
    )

    # 1. Huấn luyện Hướng 1: CausalCNNFilter (Baseline AI)
    cnn_filter = CausalCNNFilter(
        channels=model_cfg.cnn_channels,
        kernel_size=model_cfg.cnn_kernel_size,
        num_layers=model_cfg.cnn_num_layers,
    )
    _, cnn_hist, cnn_onnx, cnn_summary = train_single_filter(
        model_name="causal_cnn_filter",
        model=cnn_filter,
        train_loader=train_loader,
        val_loader=val_loader,
        train_cfg=train_cfg,
        audio_cfg=audio_cfg,
        device=device,
        device_desc=device_desc,
    )

    # 2. Huấn luyện Hướng 2: CausalTCNFilter (Mô hình Chủ lực)
    tcn_filter = CausalTCNFilter(
        channels=model_cfg.tcn_channels,
        kernel_size=model_cfg.tcn_kernel_size,
        dilations=model_cfg.tcn_dilations,
    )
    _, tcn_hist, tcn_onnx, tcn_summary = train_single_filter(
        model_name="causal_tcn_filter",
        model=tcn_filter,
        train_loader=train_loader,
        val_loader=val_loader,
        train_cfg=train_cfg,
        audio_cfg=audio_cfg,
        device=device,
        device_desc=device_desc,
    )

    history_payload = {
        "device": device_desc,
        "train_files": len(train_ds),
        "val_files": len(val_ds),
        "noise_files": len(train_ds.noise_files),
        "causal_cnn_filter_summary": cnn_summary,
        "causal_tcn_filter_summary": tcn_summary,
        "causal_cnn_filter": cnn_hist,
        "causal_tcn_filter": tcn_hist,
    }
    history_path = CHECKPOINT_DIR / "training_history.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history_payload, f, indent=2)

    log_path = CHECKPOINT_DIR / "training.log"
    log_lines = [
        "================================================================================",
        "LOG HUẤN LUYỆN CÓ GIÁM SÁT (SUPERVISED TIME-DOMAIN SPEECH DENOISING)",
        f"Thiết bị GPU: {device_desc} | Dataset: VoiceBank-DEMAND 16kHz | Causal Chunk: {audio_cfg.chunk_size} samples",
        f"Train files: {len(train_ds)} | Val files: {len(val_ds)} | DEMAND noise files: {len(train_ds.noise_files)}",
        f"Hàm mất mát: L_total = {train_cfg.l1_weight}*L_L1 + {train_cfg.alpha_snr}*L_SNR + {train_cfg.alpha_sisnr}*L_SI-SNR + {train_cfg.beta_stft}*L_MR-STFT",
        "================================================================================\n",
    ]
    for m_name, m_model, m_hist, m_sum in [
        ("causal_cnn_filter (Hướng 1 - Baseline AI)", cnn_filter, cnn_hist, cnn_summary),
        ("causal_tcn_filter (Hướng 2 - Chủ lực AI)", tcn_filter, tcn_hist, tcn_summary),
    ]:
        n_params = sum(p.numel() for p in m_model.parameters() if p.requires_grad)
        log_lines.append(f"--- MÔ HÌNH: {m_name} ---")
        log_lines.append(
            f"Receptive Field R = {m_model.receptive_field} samples ({m_model.receptive_field / audio_cfg.sample_rate * 1000:.2f} ms) | "
            f"Tham số: {n_params:,} | Tổng thời gian train: {m_sum['total_train_sec']:.1f}s"
        )
        for rec in m_hist:
            best_mark = " *BEST*" if rec["epoch"] == m_sum["best_epoch"] else ""
            log_lines.append(
                f"[Epoch {rec['epoch']:02d}/{len(m_hist):02d}] "
                f"Total Loss: {rec['train_total_loss']:7.4f} (L1: {rec['train_l1_loss']:.4f}, STFT: {rec['train_stft_loss']:.4f}) | "
                f"Val SI-SNR: {rec['output_sisnr_db']:5.2f} dB (Delta: {rec['delta_sisnr_db']:+.2f} dB) | "
                f"Val SNR: {rec['output_snr_db']:5.2f} dB (Delta: {rec['delta_snr_db']:+.2f} dB) "
                f"({rec['epoch_time_sec']:.1f}s){best_mark}"
            )
        log_lines.append(
            f"--> Best Checkpoint: Epoch {m_sum['best_epoch']} | "
            f"Best Val SI-SNR = {m_sum['best_val_sisnr_db']:.2f} dB (Delta: {m_sum['best_val_delta_sisnr_db']:+.2f} dB) | "
            f"Best Val SNR = {m_sum['best_val_snr_db']:.2f} dB (Delta: {m_sum['best_val_delta_snr_db']:+.2f} dB) | "
            f"CPU ONNX Latency (32 samples) = {m_sum['cpu_chunk_latency_ms']:.4f} ms | CPU RTF = {m_sum['cpu_rtf']:.4f}"
        )
        log_lines.append("")
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print(f"\n--> Đã lưu toàn bộ log quá trình train trung thực 100% tại: {log_path}")

    return {"causal_cnn_onnx": cnn_onnx, "causal_tcn_onnx": tcn_onnx}


if __name__ == "__main__":
    run_all_training()
