"""
Khung Đánh Giá Định Lượng & Trực Quan trên tập Test độc lập của VoiceBank-DEMAND (Cụm 32 samples = 2.0 ms):
Xuất 2 bảng so sánh toàn diện vào `results/benchmark_report.md`:
1. Bảng 1 (Standard Benchmark): Đánh giá trên toàn bộ tập `test_pairs` độc lập của VoiceBank-DEMAND (80 cặp).
2. Bảng 2 (Stress-Test Nhiễu Nặng - 0 dB & 5 dB): Trộn giọng sạch trong tập Test với tạp âm môi trường DEMAND
   (quán cà phê, đường phố, quạt, văn phòng) ở 2 mức cố định `0 dB` và `5 dB` để đánh giá khả năng khử nhiễu nặng.

Lưu file demo âm thanh và biểu đồ:
- Bắt buộc chọn 1 mẫu nhiễu nặng có input SNR nằm trong khoảng `0 - 3 dB` (nghe rõ tiếng ồn nền bằng tai thường).
- Lưu toàn bộ file `.wav` trong `results/audio_outputs/` ở chuẩn 16-bit PCM (`int16`, clip `[-1, 1]` nhân `32767`).
"""
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
from pystoi import stoi

try:
    from pesq import pesq as compute_pesq_metric
    HAS_PESQ = True
except Exception:
    HAS_PESQ = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import AudioConfig, CHECKPOINT_DIR, DATA_DIR, ModelConfig, RESULTS_DIR
from filters.ai_onnx_filter import ONNXAudioFilter
from filters.base import BaseAudioFilter
from filters.dsp_filters import BypassFilter, FIRHammingFilter, MovingAverageFilter
from models.losses import compute_si_snr, compute_snr


def write_pcm16_wav(path: Path, wav: np.ndarray, sr: int = 16000) -> None:
    """Lưu mảng âm thanh float32 về chuẩn 16-bit PCM (int16) để tương thích mọi trình phát."""
    clipped = np.clip(np.asarray(wav, dtype=np.float32).reshape(-1), -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    sf.write(str(path), pcm16, sr, subtype="PCM_16")


def mix_clean_and_noise_at_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> Tuple[np.ndarray, np.ndarray]:
    """Trộn giọng sạch và tạp âm DEMAND tại đúng mức SNR (dB) cố định, bảo toàn tỷ lệ biên độ 1:1."""
    c = np.asarray(clean, dtype=np.float32).reshape(-1).copy()
    n = np.asarray(noise, dtype=np.float32).reshape(-1).copy()
    if len(n) < len(c):
        repeats = int(np.ceil(len(c) / max(1, len(n))))
        n = np.tile(n, repeats)
    n = n[: len(c)]

    c_rms = float(np.sqrt(np.mean(c ** 2) + 1e-8))
    n_rms = float(np.sqrt(np.mean(n ** 2) + 1e-8))
    target_n_rms = c_rms / (10.0 ** (snr_db / 20.0))
    scaled_noise = n * (target_n_rms / (n_rms + 1e-8))
    noisy = c + scaled_noise

    peak = max(float(np.max(np.abs(noisy))), float(np.max(np.abs(c))), 1e-8)
    if peak > 0.95:
        scale = 0.92 / peak
        noisy = noisy * scale
        c = c * scale
    return c.astype(np.float32), noisy.astype(np.float32)


def calc_metrics(clean: np.ndarray, estimate: np.ndarray, sr: int = 16000, group_delay: int = 0) -> Dict[str, float]:
    if group_delay > 0 and group_delay < len(clean) // 4:
        c_aligned = clean[:-group_delay]
        e_aligned = estimate[group_delay:]
    else:
        c_aligned = clean
        e_aligned = estimate

    c_t = torch.from_numpy(c_aligned).unsqueeze(0)
    e_t = torch.from_numpy(e_aligned).unsqueeze(0)
    snr_val = float(compute_snr(e_t, c_t).item())
    sisnr_val = float(compute_si_snr(e_t, c_t).item())
    try:
        stoi_val = float(stoi(c_aligned, e_aligned, sr, extended=False))
    except Exception:
        stoi_val = 0.0

    pesq_val: Optional[float] = None
    if HAS_PESQ:
        try:
            pesq_val = float(compute_pesq_metric(sr, c_aligned, e_aligned, "wb"))
        except Exception:
            pesq_val = None

    return {
        "snr_db": snr_val,
        "si_snr_db": sisnr_val,
        "stoi": stoi_val,
        "pesq": pesq_val,
    }


def evaluate_filter_list_on_pairs(
    filters: List[BaseAudioFilter],
    pairs: List[Tuple[np.ndarray, np.ndarray, str]],
    sr: int,
    chunk_size: int,
    demo_pair_index: Optional[int] = None,
) -> Tuple[List[Dict[str, float]], Dict[str, np.ndarray]]:
    rows = []
    demo_outputs: Dict[str, np.ndarray] = {}

    for flt in filters:
        snrs, sisnrs, stois, pesqs = [], [], [], []
        total_audio_sec = 0.0
        total_infer_sec = 0.0
        total_chunks = 0

        for idx, (clean_wav, noisy_wav, _) in enumerate(pairs):
            t0 = time.perf_counter()
            filtered_wav = flt.process_stream_in_chunks(noisy_wav, chunk_size=chunk_size)
            elapsed = time.perf_counter() - t0

            total_infer_sec += elapsed
            total_audio_sec += len(noisy_wav) / float(sr)
            total_chunks += int(np.ceil(len(noisy_wav) / float(chunk_size)))

            g_delay = 0
            if isinstance(flt, MovingAverageFilter):
                g_delay = (flt.window_size - 1) // 2
            elif isinstance(flt, FIRHammingFilter):
                g_delay = (flt.num_taps - 1) // 2

            m = calc_metrics(clean_wav, filtered_wav, sr=sr, group_delay=g_delay)
            snrs.append(m["snr_db"])
            sisnrs.append(m["si_snr_db"])
            stois.append(m["stoi"])
            if m["pesq"] is not None:
                pesqs.append(m["pesq"])

            if demo_pair_index is not None and idx == demo_pair_index:
                demo_outputs[flt.name] = filtered_wav

        rtf = total_infer_sec / max(total_audio_sec, 1e-8)
        latency_per_chunk_ms = (total_infer_sec / max(total_chunks, 1)) * 1000.0

        row = {
            "filter_name": flt.name,
            "snr_db": float(np.mean(snrs)),
            "si_snr_db": float(np.mean(sisnrs)),
            "stoi": float(np.mean(stois)),
            "pesq": float(np.mean(pesqs)) if pesqs else None,
            "chunk_latency_ms": latency_per_chunk_ms,
            "rtf": rtf,
        }
        rows.append(row)

    return rows, demo_outputs


def _format_markdown_table(rows: List[Dict[str, float]], base_sisnr: float) -> List[str]:
    if HAS_PESQ and any(r["pesq"] is not None for r in rows):
        lines = [
            "| Bộ lọc | SNR (dB) ↑ | SI-SNR (dB) ↑ | ΔSI-SNR (dB) ↑ | PESQ ↑ | STOI (0-1) ↑ | Độ trễ 1 cụm 32 mẫu (ms) ↓ | RTF ↓ |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for r in rows:
            delta_s = r["si_snr_db"] - base_sisnr
            p_str = f"{r['pesq']:.2f}" if r["pesq"] is not None else "N/A"
            lines.append(
                f"| **{r['filter_name']}** | {r['snr_db']:.2f} | {r['si_snr_db']:.2f} | {delta_s:+.2f} | "
                f"{p_str} | {r['stoi']:.3f} | {r['chunk_latency_ms']:.4f} | {r['rtf']:.4f} |"
            )
    else:
        lines = [
            "| Bộ lọc | SNR (dB) ↑ | SI-SNR (dB) ↑ | ΔSI-SNR (dB) ↑ | STOI (0-1) ↑ | Độ trễ 1 cụm 32 mẫu (ms) ↓ | RTF (Real-Time Factor) ↓ |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for r in rows:
            delta_s = r["si_snr_db"] - base_sisnr
            lines.append(
                f"| **{r['filter_name']}** | {r['snr_db']:.2f} | {r['si_snr_db']:.2f} | {delta_s:+.2f} | "
                f"{r['stoi']:.3f} | {r['chunk_latency_ms']:.4f} | {r['rtf']:.4f} |"
            )
    return lines


def run_benchmark() -> None:
    audio_cfg = AudioConfig()
    model_cfg = ModelConfig()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_audio_dir = RESULTS_DIR / "audio_outputs"
    out_audio_dir.mkdir(parents=True, exist_ok=True)

    # Dọn sạch toàn bộ các file âm thanh cũ trong results/audio_outputs/
    for old_wav in out_audio_dir.glob("*.wav"):
        old_wav.unlink()

    test_pairs_dir = DATA_DIR / "test_pairs"
    clean_files = sorted(test_pairs_dir.glob("*_clean.wav"))
    noisy_files = sorted(test_pairs_dir.glob("*_noisy.wav"))
    noise_files = sorted((DATA_DIR / "noise").glob("*.wav"))

    r_cnn = 1 + model_cfg.cnn_num_layers * (model_cfg.cnn_kernel_size - 1)
    r_tcn = 1 + (model_cfg.tcn_kernel_size - 1) + sum(
        (model_cfg.tcn_kernel_size - 1) * d for d in model_cfg.tcn_dilations
    )

    filters: List[BaseAudioFilter] = [
        BypassFilter(chunk_size=audio_cfg.chunk_size),
        MovingAverageFilter(window_size=audio_cfg.ma_window, chunk_size=audio_cfg.chunk_size),
        FIRHammingFilter(
            num_taps=audio_cfg.fir_num_taps,
            lowcut=audio_cfg.fir_lowcut,
            highcut=audio_cfg.fir_highcut,
            sample_rate=audio_cfg.sample_rate,
            chunk_size=audio_cfg.chunk_size,
        ),
        ONNXAudioFilter(
            onnx_path=CHECKPOINT_DIR / "causal_cnn_filter.onnx",
            receptive_field=r_cnn,
            chunk_size=audio_cfg.chunk_size,
            name="Causal 1D-CNN Filter (ONNX)",
        ),
        ONNXAudioFilter(
            onnx_path=CHECKPOINT_DIR / "causal_tcn_filter.onnx",
            receptive_field=r_tcn,
            chunk_size=audio_cfg.chunk_size,
            name="Causal TCN Filter (ONNX)",
        ),
    ]

    # 1. Nạp tập Standard Test Pairs
    standard_pairs: List[Tuple[np.ndarray, np.ndarray, str]] = []
    heavy_candidate_idx: Optional[int] = None
    heavy_candidate_snr = 999.0

    for idx, (c_path, n_path) in enumerate(zip(clean_files, noisy_files)):
        cw, sr = sf.read(c_path, dtype="float32")
        nw, _ = sf.read(n_path, dtype="float32")
        sample_id = c_path.stem.replace("_clean", "")
        standard_pairs.append((cw, nw, sample_id))

        in_snr = float(compute_snr(torch.from_numpy(nw)[None], torch.from_numpy(cw)[None]).item())
        if 0.0 <= in_snr <= 3.0 and in_snr < heavy_candidate_snr:
            heavy_candidate_snr = in_snr
            heavy_candidate_idx = idx

    print(f"\n{'='*88}")
    print(
        f"BẢNG 1: STANDARD BENCHMARK TRÊN VOICEBANK-DEMAND TEST SET ({len(standard_pairs)} CẶP ĐỘC LẬP, "
        f"CHUNK = {audio_cfg.chunk_size} SAMPLES = {audio_cfg.chunk_size / audio_cfg.sample_rate * 1000:.1f} ms)"
    )
    print(f"{'='*88}")
    std_rows, std_demo_outputs = evaluate_filter_list_on_pairs(
        filters=filters,
        pairs=standard_pairs,
        sr=audio_cfg.sample_rate,
        chunk_size=audio_cfg.chunk_size,
        demo_pair_index=heavy_candidate_idx,
    )
    std_base_sisnr = std_rows[0]["si_snr_db"]
    for r in std_rows:
        print(
            f"{r['filter_name']:28s} | SNR: {r['snr_db']:6.2f} dB | SI-SNR: {r['si_snr_db']:6.2f} dB "
            f"(Delta: {r['si_snr_db'] - std_base_sisnr:+5.2f} dB) | STOI: {r['stoi']:.3f} | "
            f"Chunk Latency: {r['chunk_latency_ms']:.4f} ms | RTF: {r['rtf']:.4f}"
        )

    # 2. Tạo tập Stress-Test Nhiễu Nặng (0 dB và 5 dB cố định với tạp âm DEMAND rõ nét)
    # Chọn các file tạp âm DEMAND có năng lượng lớn (quán cà phê, đường phố, quạt, văn phòng)
    noise_candidates = []
    for nf in noise_files:
        n_wav, _ = sf.read(nf, dtype="float32")
        rms = float(np.sqrt(np.mean(n_wav ** 2)))
        if rms > 0.02:
            noise_candidates.append((rms, n_wav, nf.stem))
    noise_candidates.sort(key=lambda x: x[0], reverse=True)
    if not noise_candidates:
        for nf in noise_files[:20]:
            n_wav, _ = sf.read(nf, dtype="float32")
            noise_candidates.append((float(np.sqrt(np.mean(n_wav ** 2))), n_wav, nf.stem))

    stress_0db_pairs: List[Tuple[np.ndarray, np.ndarray, str]] = []
    stress_5db_pairs: List[Tuple[np.ndarray, np.ndarray, str]] = []
    num_stress_per_level = min(20, len(standard_pairs))

    for i in range(num_stress_per_level):
        cw, _, sid = standard_pairs[i]
        _, n_wav, nid = noise_candidates[i % len(noise_candidates)]
        c0, n0 = mix_clean_and_noise_at_snr(cw, n_wav, snr_db=0.0)
        c5, n5 = mix_clean_and_noise_at_snr(cw, n_wav, snr_db=5.0)
        stress_0db_pairs.append((c0, n0, f"{sid}_0dB_{nid}"))
        stress_5db_pairs.append((c5, n5, f"{sid}_5dB_{nid}"))

    stress_all_pairs = stress_0db_pairs + stress_5db_pairs

    print(f"\n{'='*88}")
    print(f"BẢNG 2A: STRESS-TEST NHIỄU NẶNG CỐ ĐỊNH 0 dB SNR ({len(stress_0db_pairs)} CẶP)")
    print(f"{'='*88}")
    rows_0db, stress_demo_outputs = evaluate_filter_list_on_pairs(
        filters=filters,
        pairs=stress_0db_pairs,
        sr=audio_cfg.sample_rate,
        chunk_size=audio_cfg.chunk_size,
        demo_pair_index=0,
    )
    base_0db_sisnr = rows_0db[0]["si_snr_db"]
    for r in rows_0db:
        print(
            f"{r['filter_name']:28s} | SNR: {r['snr_db']:6.2f} dB | SI-SNR: {r['si_snr_db']:6.2f} dB "
            f"(Delta: {r['si_snr_db'] - base_0db_sisnr:+5.2f} dB) | STOI: {r['stoi']:.3f} | "
            f"Chunk Latency: {r['chunk_latency_ms']:.4f} ms | RTF: {r['rtf']:.4f}"
        )

    print(f"\n{'='*88}")
    print(f"BẢNG 2B: STRESS-TEST NHIỄU NẶNG CỐ ĐỊNH 5 dB SNR ({len(stress_5db_pairs)} CẶP)")
    print(f"{'='*88}")
    rows_5db, _ = evaluate_filter_list_on_pairs(
        filters=filters,
        pairs=stress_5db_pairs,
        sr=audio_cfg.sample_rate,
        chunk_size=audio_cfg.chunk_size,
        demo_pair_index=None,
    )
    base_5db_sisnr = rows_5db[0]["si_snr_db"]
    for r in rows_5db:
        print(
            f"{r['filter_name']:28s} | SNR: {r['snr_db']:6.2f} dB | SI-SNR: {r['si_snr_db']:6.2f} dB "
            f"(Delta: {r['si_snr_db'] - base_5db_sisnr:+5.2f} dB) | STOI: {r['stoi']:.3f} | "
            f"Chunk Latency: {r['chunk_latency_ms']:.4f} ms | RTF: {r['rtf']:.4f}"
        )

    print(f"\n{'='*88}")
    print(f"BẢNG 2 (TỔNG HỢP STRESS-TEST NHIỄU NẶNG 0 dB & 5 dB - {len(stress_all_pairs)} CẶP)")
    print(f"{'='*88}")
    rows_stress_all, _ = evaluate_filter_list_on_pairs(
        filters=filters,
        pairs=stress_all_pairs,
        sr=audio_cfg.sample_rate,
        chunk_size=audio_cfg.chunk_size,
        demo_pair_index=None,
    )
    base_stress_sisnr = rows_stress_all[0]["si_snr_db"]
    for r in rows_stress_all:
        print(
            f"{r['filter_name']:28s} | SNR: {r['snr_db']:6.2f} dB | SI-SNR: {r['si_snr_db']:6.2f} dB "
            f"(Delta: {r['si_snr_db'] - base_stress_sisnr:+5.2f} dB) | STOI: {r['stoi']:.3f} | "
            f"Chunk Latency: {r['chunk_latency_ms']:.4f} ms | RTF: {r['rtf']:.4f}"
        )

    # 3. Lưu mẫu Demo Nhiễu Nặng (Input SNR trong khoảng 0 - 3 dB) ở chuẩn 16-bit PCM (int16)
    if heavy_candidate_idx is not None and std_demo_outputs and heavy_candidate_snr <= 2.5:
        demo_clean, demo_noisy, demo_id = standard_pairs[heavy_candidate_idx]
        demo_outputs = std_demo_outputs
        demo_in_snr = heavy_candidate_snr
    else:
        demo_clean, demo_noisy, demo_id = stress_0db_pairs[0]
        demo_outputs = stress_demo_outputs
        demo_in_snr = float(compute_snr(torch.from_numpy(demo_noisy)[None], torch.from_numpy(demo_clean)[None]).item())

    print(
        f"\n--> Đang xuất bộ file Audio Demo 16-bit PCM (Mẫu nhiễu nặng `{demo_id}`, Input SNR = {demo_in_snr:.2f} dB) "
        f"vào: {out_audio_dir}"
    )
    write_pcm16_wav(out_audio_dir / "sample_ref_clean.wav", demo_clean, audio_cfg.sample_rate)
    for f_idx, (flt_name, wav_out) in enumerate(demo_outputs.items()):
        safe_name = (
            flt_name.lower()
            .replace(" ", "_")
            .replace("(", "")
            .replace(")", "")
            .replace("=", "")
            .replace("-", "_")
        )
        write_pcm16_wav(out_audio_dir / f"sample_{f_idx}_{safe_name}.wav", wav_out, audio_cfg.sample_rate)

    _plot_comparison(
        demo_clean,
        demo_outputs,
        audio_cfg.sample_rate,
        RESULTS_DIR / "comparison_plot.png",
        demo_title=f"Sample: {demo_id} (Heavy Noise Input SNR = {demo_in_snr:.2f} dB)",
    )

    # 4. Lưu Báo cáo Markdown & JSON
    metrics_payload = {
        "demo_sample_id": demo_id,
        "demo_input_snr_db": round(demo_in_snr, 2),
        "table_1_standard_test_set": std_rows,
        "table_2_stress_test_combined": rows_stress_all,
        "table_2a_stress_test_0db": rows_0db,
        "table_2b_stress_test_5db": rows_5db,
    }
    with open(RESULTS_DIR / "benchmark_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    report_md = RESULTS_DIR / "benchmark_report.md"
    md_lines = [
        "# Báo Cáo Thực Nghiệm Đối Chứng: Bộ Lọc AI Học Sâu Nhân Quả vs Bộ Lọc DSP Truyền Thống\n",
        f"- **Tần số lấy mẫu:** `{audio_cfg.sample_rate} Hz` (Mono, 16-bit PCM `.wav`)",
        f"- **Kích thước cụm mẫu streaming nhân quả:** `{audio_cfg.chunk_size} samples` (`{audio_cfg.chunk_size / audio_cfg.sample_rate * 1000:.2f} ms`)",
        f"- **Mẫu Audio Demo & Biểu đồ trực quan:** `{demo_id}` (Input SNR = `{demo_in_snr:.2f} dB`, lưu tại `results/audio_outputs/` chuẩn `PCM_16`)\n",
        "## Bảng 1: Standard Benchmark (Tập Test Độc Lập VoiceBank-DEMAND — 80 Cặp Mẫu Thực Tế)\n",
        *_format_markdown_table(std_rows, std_base_sisnr),
        "\n## Bảng 2: Stress-Test Nhiễu Nặng (Trộn Tạp Âm Thực Tế DEMAND Ở 0 dB & 5 dB SNR)\n",
        "### 2.1. Mức Nhiễu Nặng Cố Định `0 dB SNR` (Công suất tạp âm ngang bằng giọng nói)\n",
        *_format_markdown_table(rows_0db, base_0db_sisnr),
        "\n### 2.2. Mức Nhiễu Nặng Cố Định `5 dB SNR`\n",
        *_format_markdown_table(rows_5db, base_5db_sisnr),
        "\n### 2.3. Trung Bình Tổng Hợp Stress-Test (`0 dB` & `5 dB`)\n",
        *_format_markdown_table(rows_stress_all, base_stress_sisnr),
    ]
    if not HAS_PESQ:
        md_lines.append(
            "\n> **Ghi chú:** Chỉ số `PESQ` được lược bỏ tự động trên môi trường Windows không cài đặt trình biên dịch C++ (`Microsoft Visual C++ Build Tools`) cho thư viện `cypesq`."
        )

    report_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"--> Đã lưu báo cáo 2 bảng định lượng tại: {report_md}")
    print(f"--> Đã lưu biểu đồ trực quan tại: {RESULTS_DIR / 'comparison_plot.png'}")


def _plot_comparison(
    clean_wav: np.ndarray,
    outputs: Dict[str, np.ndarray],
    sr: int,
    save_path: Path,
    demo_title: str = "",
) -> None:
    items = [("Clean Target (Giọng sạch gốc VoiceBank)", clean_wav)] + list(outputs.items())
    n_rows = len(items)
    fig, axes = plt.subplots(n_rows, 2, figsize=(14, 2.3 * n_rows), sharex="col")
    if demo_title:
        fig.suptitle(demo_title, fontsize=12, fontweight="bold", y=0.995)
    t = np.arange(len(clean_wav)) / float(sr)

    for idx, (title, wav) in enumerate(items):
        ax_wave = axes[idx, 0]
        ax_spec = axes[idx, 1]

        ax_wave.plot(t, clean_wav, color="#cccccc", linewidth=0.7, label="Clean Ref")
        ax_wave.plot(t, wav, color="#1f77b4" if idx > 0 else "#2ca02c", linewidth=0.85, alpha=0.9)
        ax_wave.set_title(f"{title} - Waveform", fontsize=10, fontweight="bold")
        ax_wave.set_ylim(-1.05, 1.05)
        ax_wave.grid(True, alpha=0.25)

        ax_spec.specgram(wav + 1e-7, NFFT=256, Fs=sr, noverlap=128, cmap="magma")
        ax_spec.set_title(f"{title} - Spectrogram", fontsize=10, fontweight="bold")
        ax_spec.set_ylim(0, sr // 2)

    axes[-1, 0].set_xlabel("Time (s)")
    axes[-1, 1].set_xlabel("Time (s)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    run_benchmark()
