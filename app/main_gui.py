"""
Ứng dụng Desktop Demo Thời Gian Thực (Real-Time Speech Denoising GUI - PyQt5 & PyQtGraph):
Thiết kế chuẩn bảo vệ đồ án, hoạt động mượt mà ngay cả trên máy tính KHÔNG CÓ MICROPHONE:

1. Hỗ trợ 3 Chế độ Nguồn Đầu Vào (Input Source Selector):
   - Mode 1: File Streaming (Mặc định): Chọn file từ `data/voicebank_demand/test_pairs/`
     (mặc định nạp sẵn mẫu nhiễu nặng `p257_183_noisy.wav`, Input SNR ~ 0.18 dB) hoặc nút `Browse...`
     mở bất kỳ file `.wav` nào (tự động chuyển Mono và resample về 16kHz). Hỗ trợ Play/Pause, Restart, Loop.
   - Mode 2: Live Noise Mixer (Trộn nhiễu thời gian thực): Chọn 1 file giọng sạch + 1 file tạp âm DEMAND
     kèm thanh trượt SNR (-5 dB đến +20 dB) thay đổi trực tiếp ngay trong lúc đang phát và lọc.
   - Mode 3: Live Microphone: Thu trực tiếp từ micro qua `sounddevice`. Nếu máy không có mic hoặc lỗi driver,
     bắt lỗi an toàn và hiển thị thông báo thân thiện trên UI, tuyệt đối không làm crash ứng dụng.

2. Chuyển nóng 5 Bộ lọc (Hot-Switching không ngắt âm thanh):
   - `Bypass (Noisy)`
   - `Moving Average (M=16)`
   - `FIR Hamming (M=63)`
   - `Causal 1D-CNN (ONNX)`
   - `Causal TCN (ONNX)`
   Tự động `reset_state()` khi chuyển bộ lọc để triệt tiêu tiếng nổ lụp bụp ở biên gói tin.

3. Cô lập Luồng Audio (sounddevice callback / background streamer) và Luồng GUI (PyQtGraph 30-60 FPS)
   thông qua hàng đợi không khóa (non-blocking queue).
"""
import math
import queue
import sys
import threading
import time
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# QUAN TRỌNG TRÊN WINDOWS: Phải import `onnxruntime` trước `PyQt5` / `pyqtgraph`
# để nạp đúng phiên bản thư viện C++ Runtime (msvcp140.dll) mới hơn trước khi PyQt5 nạp bản cũ.
import onnxruntime as ort  # noqa: F401
import numpy as np
import soundfile as sf
from scipy import signal
import pyqtgraph as pg
from PyQt5 import QtCore, QtGui, QtWidgets

try:
    import sounddevice as sd
    HAS_SOUNDDEVICE = True
except Exception:
    sd = None
    HAS_SOUNDDEVICE = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import AudioConfig, CHECKPOINT_DIR, DATA_DIR, ModelConfig
from filters.ai_onnx_filter import ONNXAudioFilter
from filters.base import BaseAudioFilter
from filters.dsp_filters import BypassFilter, FIRHammingFilter, MovingAverageFilter


def load_and_normalize_wav_16k_mono(file_path: Path, target_sr: int = 16000) -> np.ndarray:
    """
    Đọc file WAV bất kỳ, tự động gộp kênh về Mono và resample chính xác về 16kHz float32 [-1.0, 1.0].
    """
    wav, sr = sf.read(str(file_path), dtype="float32", always_2d=True)
    # Chuyển về Mono bằng trung bình các kênh
    mono = np.mean(wav, axis=1, dtype=np.float32)

    if int(sr) != int(target_sr):
        ratio = Fraction(int(target_sr), int(sr)).limit_denominator(1000)
        mono = signal.resample_poly(mono, ratio.numerator, ratio.denominator).astype(np.float32)

    return np.clip(mono, -1.0, 1.0).astype(np.float32)


class RealtimeDenoisingWindow(QtWidgets.QMainWindow):
    MODE_FILE_STREAM = 0
    MODE_LIVE_MIXER = 1
    MODE_MICROPHONE = 2

    def __init__(self):
        super().__init__()
        self.audio_cfg = AudioConfig()
        self.model_cfg = ModelConfig()

        self.setWindowTitle(
            "Hệ Thống Khử Nhiễu Âm Thanh Giọng Nói Thời Gian Thực (16kHz Causal Time-Domain Deep Filtering)"
        )
        self.resize(1240, 780)
        self._apply_dark_theme()

        # 1. Khởi tạo 5 bộ lọc theo Strategy Pattern
        r_cnn = 1 + self.model_cfg.cnn_num_layers * (self.model_cfg.cnn_kernel_size - 1)
        r_tcn = 1 + (self.model_cfg.tcn_kernel_size - 1) + sum(
            (self.model_cfg.tcn_kernel_size - 1) * d for d in self.model_cfg.tcn_dilations
        )

        self.filters: Dict[str, BaseAudioFilter] = {
            "Bypass (Noisy)": BypassFilter(chunk_size=self.audio_cfg.chunk_size),
            "Moving Average (M=16)": MovingAverageFilter(
                window_size=self.audio_cfg.ma_window,
                chunk_size=self.audio_cfg.chunk_size,
            ),
            "FIR Hamming (M=63)": FIRHammingFilter(
                num_taps=self.audio_cfg.fir_num_taps,
                lowcut=self.audio_cfg.fir_lowcut,
                highcut=self.audio_cfg.fir_highcut,
                sample_rate=self.audio_cfg.sample_rate,
                chunk_size=self.audio_cfg.chunk_size,
            ),
        }

        cnn_onnx = CHECKPOINT_DIR / "causal_cnn_filter.onnx"
        tcn_onnx = CHECKPOINT_DIR / "causal_tcn_filter.onnx"
        if cnn_onnx.exists():
            self.filters["Causal 1D-CNN (ONNX)"] = ONNXAudioFilter(
                onnx_path=cnn_onnx,
                receptive_field=r_cnn,
                chunk_size=self.audio_cfg.chunk_size,
                name="Causal 1D-CNN (ONNX)",
            )
        if tcn_onnx.exists():
            self.filters["Causal TCN (ONNX)"] = ONNXAudioFilter(
                onnx_path=tcn_onnx,
                receptive_field=r_tcn,
                chunk_size=self.audio_cfg.chunk_size,
                name="Causal TCN (ONNX)",
            )

        self.active_filter_key: str = "Causal TCN (ONNX)" if "Causal TCN (ONNX)" in self.filters else list(self.filters.keys())[-1]
        self._pending_filter_key: Optional[str] = None
        self._state_lock = threading.Lock()

        # 2. Trạng thái nguồn âm thanh (Mode 1, Mode 2, Mode 3)
        self.current_mode: int = self.MODE_FILE_STREAM
        self.is_playing: bool = True
        self.loop_enabled: bool = True

        # Bộ đệm nguồn Mode 1 (File Streaming)
        self.file_stream_buffer: np.ndarray = np.zeros(self.audio_cfg.sample_rate * 2, dtype=np.float32)
        self.file_stream_cursor: int = 0
        self.current_file_label: str = ""

        # Bộ đệm nguồn Mode 2 (Live Noise Mixer)
        self.mixer_clean_buffer: np.ndarray = np.zeros(self.audio_cfg.sample_rate * 2, dtype=np.float32)
        self.mixer_noise_buffer: np.ndarray = np.zeros(self.audio_cfg.sample_rate * 2, dtype=np.float32)
        self.mixer_clean_cursor: int = 0
        self.mixer_noise_cursor: int = 0
        self.live_snr_db: float = 0.0

        # Luồng âm thanh phần cứng (sounddevice) & Fallback Timer khi không có loa/mic
        self.sd_stream = None
        self.audio_output_available: bool = False
        self.status_banner_msg: str = "Sẵn sàng - Đang chạy chế độ File Streaming (Cụm nhân quả 32 samples / 2.0 ms)"

        # Hàng đợi không khóa (Lock-free / Non-blocking Queue) từ Audio Callback sang GUI Thread
        self.telemetry_queue: queue.Queue = queue.Queue(maxsize=128)
        self.callback_count: int = 0
        self.underflow_count: int = 0

        # Bộ đệm hiển thị sóng âm 0.6 giây gần nhất (9,600 samples @ 16kHz -> rút gọn peak-envelope 1,200 điểm cho PyQtGraph siêu nhẹ)
        self.display_samples = 9600
        self.vis_bins = 600  # 600 cột * (min, max) = 1,200 điểm -> nét như 9,600 điểm nhưng vẽ nhanh gấp 16 lần, không nghẽn GIL!
        self.time_axis = np.linspace(-0.6, 0.0, self.vis_bins * 2, dtype=np.float32)
        self.vis_input_buf = np.zeros(self.display_samples, dtype=np.float32)
        self.vis_output_buf = np.zeros(self.display_samples, dtype=np.float32)

        # Thống kê Telemetry làm mượt (EMA)
        self.ema_latency_ms: float = 0.0
        self.ema_rtf: float = 0.0
        self.ema_in_db: float = -60.0
        self.ema_out_db: float = -60.0
        self.active_driver_name: str = "Chưa khởi tạo"

        # 3. Xây dựng giao diện và nạp dữ liệu mặc định
        self._build_ui()
        self._populate_default_audio_files()

        # 4. Khởi tạo engine phát âm thanh:
        #    - Ưu tiên Windows WASAPI (auto_convert=True) với blocksize=1024 (64ms) chia nội bộ 32 cụm x 32 samples.
        #    - Fallback Timer CHỈ bật khi máy không có thiết bị âm thanh hoặc Mode 3 không có Mic.
        self.fallback_audio_timer = QtCore.QTimer(self)
        self.fallback_audio_timer.setTimerType(QtCore.Qt.PreciseTimer)
        self.fallback_audio_timer.timeout.connect(self._on_fallback_audio_tick)
        self._start_audio_engine_for_current_mode()

        # 5. Timer cập nhật đồ thị GUI 25 FPS (40 ms) để giải phóng hoàn toàn Python GIL cho luồng âm thanh
        self.gui_timer = QtCore.QTimer(self)
        self.gui_timer.timeout.connect(self._update_gui_telemetry_and_plots)
        self.gui_timer.start(40)

    def _apply_dark_theme(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background-color: #12151c;
                color: #e2e8f0;
                font-family: 'Segoe UI', Arial, sans-serif;
                font-size: 13px;
            }
            QGroupBox {
                border: 1px solid #2d3748;
                border-radius: 6px;
                margin-top: 10px;
                padding-top: 8px;
                font-weight: bold;
                color: #90cdf4;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
            }
            QPushButton {
                background-color: #2b6cb0;
                color: white;
                border: none;
                border-radius: 4px;
                padding: 6px 14px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #3182ce;
            }
            QPushButton:pressed {
                background-color: #2c5282;
            }
            QComboBox {
                background-color: #1a202c;
                border: 1px solid #4a5568;
                border-radius: 4px;
                padding: 4px 8px;
                color: #f7fafc;
            }
            QRadioButton {
                spacing: 6px;
                padding: 5px 10px;
                border-radius: 4px;
                background-color: #1a202c;
                border: 1px solid #2d3748;
            }
            QRadioButton:checked {
                background-color: #1e3a5f;
                border: 1px solid #63b3ed;
                color: #63b3ed;
                font-weight: bold;
            }
            QTabWidget::pane {
                border: 1px solid #2d3748;
                border-radius: 5px;
                background-color: #171b24;
            }
            QTabBar::tab {
                background-color: #1a202c;
                color: #a0aec0;
                padding: 8px 24px;
                min-width: 245px;
                border-top-left-radius: 5px;
                border-top-right-radius: 5px;
                margin-right: 4px;
                font-size: 13px;
            }
            QTabBar::tab:selected {
                background-color: #2b6cb0;
                color: #ffffff;
            }
            """
        )

    def _build_ui(self) -> None:
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        main_layout = QtWidgets.QVBoxLayout(central)
        main_layout.setContentsMargins(12, 10, 12, 10)
        main_layout.setSpacing(8)

        # --- PHẦN 1: CHỌN NGUỒN ÂM THANH ĐẦU VÀO (3 MODES) ---
        source_group = QtWidgets.QGroupBox("1. Nguồn Tín Hiệu Đầu Vào (Input Source Selector - 16kHz Mono)")
        source_layout = QtWidgets.QVBoxLayout(source_group)

        top_bar = QtWidgets.QHBoxLayout()
        self.mode_tabs = QtWidgets.QTabWidget()
        self.mode_tabs.setFixedHeight(110)
        self.mode_tabs.tabBar().setUsesScrollButtons(False)
        self.mode_tabs.tabBar().setExpanding(False)

        # Tab Mode 1: File Streaming
        tab_file = QtWidgets.QWidget()
        tab_file_layout = QtWidgets.QHBoxLayout(tab_file)
        tab_file_layout.addWidget(QtWidgets.QLabel("Mẫu Test (VoiceBank-DEMAND):"))
        self.combo_test_files = QtWidgets.QComboBox()
        self.combo_test_files.setMinimumWidth(260)
        self.combo_test_files.currentIndexChanged.connect(self._on_test_file_selected)
        tab_file_layout.addWidget(self.combo_test_files)

        self.btn_browse = QtWidgets.QPushButton("Browse WAV...")
        self.btn_browse.clicked.connect(self._on_browse_wav)
        tab_file_layout.addWidget(self.btn_browse)

        self.lbl_file_info = QtWidgets.QLabel("")
        self.lbl_file_info.setStyleSheet("color: #68d391; font-weight: bold;")
        tab_file_layout.addWidget(self.lbl_file_info, stretch=1)
        self.mode_tabs.addTab(tab_file, "  Mode 1: File Streaming (Mặc định)  ")

        # Tab Mode 2: Live Noise Mixer
        tab_mixer = QtWidgets.QWidget()
        tab_mixer_layout = QtWidgets.QHBoxLayout(tab_mixer)
        tab_mixer_layout.addWidget(QtWidgets.QLabel("Giọng sạch:"))
        self.combo_clean_files = QtWidgets.QComboBox()
        self.combo_clean_files.setMinimumWidth(160)
        self.combo_clean_files.currentIndexChanged.connect(self._on_mixer_files_changed)
        tab_mixer_layout.addWidget(self.combo_clean_files)

        tab_mixer_layout.addWidget(QtWidgets.QLabel("Tạp âm DEMAND:"))
        self.combo_noise_files = QtWidgets.QComboBox()
        self.combo_noise_files.setMinimumWidth(190)
        self.combo_noise_files.currentIndexChanged.connect(self._on_mixer_files_changed)
        tab_mixer_layout.addWidget(self.combo_noise_files)

        tab_mixer_layout.addWidget(QtWidgets.QLabel("Mức trộn SNR:"))
        self.slider_snr = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider_snr.setRange(-5, 20)
        self.slider_snr.setValue(0)
        self.slider_snr.setTickPosition(QtWidgets.QSlider.TicksBelow)
        self.slider_snr.setTickInterval(5)
        self.slider_snr.valueChanged.connect(self._on_snr_slider_changed)
        tab_mixer_layout.addWidget(self.slider_snr, stretch=1)

        self.lbl_snr_val = QtWidgets.QLabel("0 dB (Nhiễu nặng)")
        self.lbl_snr_val.setMinimumWidth(135)
        self.lbl_snr_val.setStyleSheet("color: #fbd38d; font-weight: bold;")
        tab_mixer_layout.addWidget(self.lbl_snr_val)
        self.mode_tabs.addTab(tab_mixer, "  Mode 2: Live Noise Mixer (Trộn SNR)  ")

        # Tab Mode 3: Live Microphone
        tab_mic = QtWidgets.QWidget()
        tab_mic_layout = QtWidgets.QHBoxLayout(tab_mic)
        tab_mic_layout.addWidget(QtWidgets.QLabel("Thiết bị thu âm (Microphone):"))
        self.combo_mic_devices = QtWidgets.QComboBox()
        self.combo_mic_devices.setMinimumWidth(320)
        tab_mic_layout.addWidget(self.combo_mic_devices)

        self.btn_refresh_mic = QtWidgets.QPushButton("Quét lại Mic")
        self.btn_refresh_mic.clicked.connect(self._refresh_microphone_list)
        tab_mic_layout.addWidget(self.btn_refresh_mic)

        self.lbl_mic_status = QtWidgets.QLabel("Sẵn sàng kiểm tra thiết bị thu âm")
        self.lbl_mic_status.setStyleSheet("color: #fc8181; font-weight: bold;")
        tab_mic_layout.addWidget(self.lbl_mic_status, stretch=1)
        self.mode_tabs.addTab(tab_mic, "  Mode 3: Live Microphone  ")

        self.mode_tabs.currentChanged.connect(self._on_mode_tab_changed)
        top_bar.addWidget(self.mode_tabs, stretch=1)

        # Cụm nút Play / Pause / Restart / Loop bên phải
        playback_box = QtWidgets.QVBoxLayout()
        btn_row = QtWidgets.QHBoxLayout()
        self.btn_play_pause = QtWidgets.QPushButton("Pause")
        self.btn_play_pause.setFixedWidth(95)
        self.btn_play_pause.clicked.connect(self._on_toggle_play_pause)
        btn_row.addWidget(self.btn_play_pause)

        self.btn_restart = QtWidgets.QPushButton("Restart")
        self.btn_restart.setFixedWidth(85)
        self.btn_restart.clicked.connect(self._on_restart_stream)
        btn_row.addWidget(self.btn_restart)
        playback_box.addLayout(btn_row)

        self.chk_loop = QtWidgets.QCheckBox("Loop liên tục (Lặp lại khi hết file)")
        self.chk_loop.setChecked(True)
        self.chk_loop.toggled.connect(self._on_loop_toggled)
        playback_box.addWidget(self.chk_loop)
        top_bar.addLayout(playback_box)

        source_layout.addLayout(top_bar)
        main_layout.addWidget(source_group)

        # --- PHẦN 2: CHUYỂN NÓNG 5 BỘ LỌC (HOT-SWITCHING) ---
        filter_group = QtWidgets.QGroupBox(
            f"2. Chuyển Nóng Bộ Lọc Thời Gian Thực (Hot-Switching — Cụm xử lý nhân quả = {self.audio_cfg.chunk_size} samples / {self.audio_cfg.chunk_size / self.audio_cfg.sample_rate * 1000:.1f} ms)"
        )
        filter_layout = QtWidgets.QHBoxLayout(filter_group)
        self.filter_btn_group = QtWidgets.QButtonGroup(self)

        for key in self.filters.keys():
            rb = QtWidgets.QRadioButton(key)
            if key == self.active_filter_key:
                rb.setChecked(True)
            rb.toggled.connect(self._on_filter_radio_toggled)
            self.filter_btn_group.addButton(rb)
            filter_layout.addWidget(rb)

        main_layout.addWidget(filter_group)

        # --- PHẦN 3: BẢNG THÔNG SỐ TELEMETRY THỜI GIAN THỰC ---
        telemetry_frame = QtWidgets.QFrame()
        telemetry_frame.setStyleSheet(
            "background-color: #181e29; border: 1px solid #2d3748; border-radius: 6px; padding: 4px;"
        )
        t_layout = QtWidgets.QHBoxLayout(telemetry_frame)

        self.lbl_tel_chunk = QtWidgets.QLabel(
            f"Chunk Size: {self.audio_cfg.chunk_size} samples ({self.audio_cfg.chunk_size / self.audio_cfg.sample_rate * 1000:.2f} ms)"
        )
        self.lbl_tel_chunk.setStyleSheet("color: #90cdf4; font-weight: bold;")

        self.lbl_tel_latency = QtWidgets.QLabel("Inference Latency: -- ms / chunk")
        self.lbl_tel_latency.setStyleSheet("color: #68d391; font-weight: bold;")

        self.lbl_tel_rtf = QtWidgets.QLabel("Real-Time Factor (RTF): --")
        self.lbl_tel_rtf.setStyleSheet("color: #68d391; font-weight: bold;")

        self.lbl_tel_level = QtWidgets.QLabel("In: -- dBFS | Out: -- dBFS")
        self.lbl_tel_level.setStyleSheet("color: #f6ad55; font-weight: bold;")

        onnx_loaded = [k for k in self.filters.keys() if "ONNX" in k]
        onnx_badge = f"ONNX Ready ({len(onnx_loaded)} models)" if onnx_loaded else "ONNX MISSING!"
        self.lbl_tel_device = QtWidgets.QLabel(f"Bộ lọc: {self.active_filter_key} | {onnx_badge}")
        self.lbl_tel_device.setStyleSheet("color: #fbd38d; font-weight: bold;")

        t_layout.addWidget(self.lbl_tel_chunk)
        t_layout.addWidget(self._create_v_sep())
        t_layout.addWidget(self.lbl_tel_latency)
        t_layout.addWidget(self._create_v_sep())
        t_layout.addWidget(self.lbl_tel_rtf)
        t_layout.addWidget(self._create_v_sep())
        t_layout.addWidget(self.lbl_tel_level)
        t_layout.addWidget(self._create_v_sep())
        t_layout.addWidget(self.lbl_tel_device)
        main_layout.addWidget(telemetry_frame)

        # Thanh trạng thái (Status Banner)
        self.lbl_status_banner = QtWidgets.QLabel(self.status_banner_msg)
        self.lbl_status_banner.setStyleSheet(
            "background-color: #1a202c; color: #a0aec0; padding: 4px 10px; border-radius: 4px; font-size: 12px;"
        )
        main_layout.addWidget(self.lbl_status_banner)

        # --- PHẦN 4: HAI ĐỒ THỊ SÓNG ÂM SONG SONG (PYQTGRAPH - TẮT ANTIALIAS ĐỂ KHÔNG NGHẼN GIL) ---
        pg.setConfigOptions(antialias=False, background="#0f1218", foreground="#cbd5e0")
        self.plot_widget = pg.GraphicsLayoutWidget()
        main_layout.addWidget(self.plot_widget, stretch=1)

        init_zeros = np.zeros(self.vis_bins * 2, dtype=np.float32)
        self.plot_in = self.plot_widget.addPlot(
            row=0,
            col=0,
            title="<span style='color:#fc8181; font-size:11pt; font-weight:bold;'>Tín Hiệu Đầu Vào (Noisy Input Waveform x[n] — Thang biên độ [-1.0, +1.0])</span>",
        )
        self.plot_in.setYRange(-1.0, 1.0, padding=0.02)
        self.plot_in.setXRange(-0.6, 0.0, padding=0.0)
        self.plot_in.setLabel("left", "Biên độ")
        self.plot_in.showGrid(x=True, y=True, alpha=0.25)
        self.curve_in = self.plot_in.plot(self.time_axis, init_zeros, pen=pg.mkPen("#ff5252", width=1.1))

        self.plot_out = self.plot_widget.addPlot(
            row=1,
            col=0,
            title="<span style='color:#4fd1c5; font-size:11pt; font-weight:bold;'>Tín Hiệu Đầu Ra Sau Bộ Lọc (Filtered Output Waveform y_hat[n] — Thang biên độ [-1.0, +1.0])</span>",
        )
        self.plot_out.setYRange(-1.0, 1.0, padding=0.02)
        self.plot_out.setXRange(-0.6, 0.0, padding=0.0)
        self.plot_out.setLabel("left", "Biên độ")
        self.plot_out.setLabel("bottom", "Thời gian thực (Giây)")
        self.plot_out.showGrid(x=True, y=True, alpha=0.25)
        self.curve_out = self.plot_out.plot(self.time_axis, init_zeros, pen=pg.mkPen("#00e5ff", width=1.1))

    def _create_v_sep(self) -> QtWidgets.QFrame:
        line = QtWidgets.QFrame()
        line.setFrameShape(QtWidgets.QFrame.VLine)
        line.setFrameShadow(QtWidgets.QFrame.Sunken)
        line.setStyleSheet("color: #4a5568;")
        return line

    def _populate_default_audio_files(self) -> None:
        """
        Nạp danh sách file từ `data/voicebank_demand/test_pairs/` và `noise/`.
        Mặc định ưu tiên chọn mẫu nhiễu nặng `p257_183_noisy.wav` (Input SNR = 0.18 dB).
        """
        test_pairs_dir = DATA_DIR / "test_pairs"
        noise_dir = DATA_DIR / "noise"

        noisy_files = sorted(test_pairs_dir.glob("*_noisy.wav"))
        clean_files = sorted(test_pairs_dir.glob("*_clean.wav"))
        noise_files = sorted(noise_dir.glob("*.wav"))

        self.combo_test_files.blockSignals(True)
        self.combo_test_files.clear()
        default_noisy_idx = 0
        for idx, nf in enumerate(noisy_files):
            self.combo_test_files.addItem(nf.name, str(nf))
            # Ưu tiên mẫu p257_130_noisy.wav (nhiễu dải trung/cao nghe rõ bằng tai thường, TCN cải thiện +6.4 dB)
            if "p257_130" in nf.name:
                default_noisy_idx = idx
            elif default_noisy_idx == 0 and "p257_183" in nf.name:
                default_noisy_idx = idx
        self.combo_test_files.setCurrentIndex(default_noisy_idx)
        self.combo_test_files.blockSignals(False)

        self.combo_clean_files.blockSignals(True)
        self.combo_clean_files.clear()
        default_clean_idx = 0
        for idx, cf in enumerate(clean_files):
            self.combo_clean_files.addItem(cf.name, str(cf))
            if "p232_001" in cf.name:
                default_clean_idx = idx
        self.combo_clean_files.setCurrentIndex(default_clean_idx)
        self.combo_clean_files.blockSignals(False)

        # Đưa các file tạp âm DEMAND dải trung/cao (dễ nghe thấy nhất bằng tai thường) lên đầu danh sách Mode 2
        priority_noises = [
            "demand_noise_p228_233.wav",
            "demand_noise_p230_157.wav",
            "demand_noise_p226_151.wav",
            "demand_noise_p231_196.wav",
            "demand_noise_p226_342.wav",
        ]
        ordered_noises = []
        seen_names = set()
        for pname in priority_noises:
            p = noise_dir / pname
            if p.exists():
                ordered_noises.append(p)
                seen_names.add(pname)
        for nf in noise_files[:60]:
            if nf.name not in seen_names:
                ordered_noises.append(nf)

        self.combo_noise_files.blockSignals(True)
        self.combo_noise_files.clear()
        for nf in ordered_noises:
            self.combo_noise_files.addItem(nf.name, str(nf))
        self.combo_noise_files.blockSignals(False)

        self._refresh_microphone_list()
        self._load_selected_test_file()
        self._load_selected_mixer_files()

    def _refresh_microphone_list(self) -> None:
        self.combo_mic_devices.clear()
        if not HAS_SOUNDDEVICE:
            self.combo_mic_devices.addItem("Không có thư viện sounddevice", -1)
            self.lbl_mic_status.setText("Thư viện sounddevice chưa khả dụng.")
            return

        try:
            devices = sd.query_devices()
            input_devs = []
            for idx, d in enumerate(devices):
                if d.get("max_input_channels", 0) > 0:
                    input_devs.append((idx, d.get("name", f"Device {idx}")))
            if input_devs:
                for dev_idx, dev_name in input_devs:
                    self.combo_mic_devices.addItem(f"[{dev_idx}] {dev_name}", dev_idx)
                self.lbl_mic_status.setText(f"Tìm thấy {len(input_devs)} thiết bị thu âm.")
                self.lbl_mic_status.setStyleSheet("color: #68d391; font-weight: bold;")
            else:
                self.combo_mic_devices.addItem("Không tìm thấy Microphone nào trên máy này", -1)
                self.lbl_mic_status.setText("Máy tính hiện không cắm Microphone (Hãy dùng Mode 1 hoặc Mode 2).")
                self.lbl_mic_status.setStyleSheet("color: #fbd38d; font-weight: bold;")
        except Exception as e:
            self.combo_mic_devices.addItem("Không thể truy vấn thiết bị âm thanh", -1)
            self.lbl_mic_status.setText(f"Lỗi truy vấn âm thanh: {e}")

    def _load_selected_test_file(self) -> None:
        path_str = self.combo_test_files.currentData()
        if not path_str:
            return
        self._load_file_into_mode1(Path(path_str))

    def _load_file_into_mode1(self, file_path: Path) -> None:
        if not file_path.exists():
            return
        try:
            wav = load_and_normalize_wav_16k_mono(file_path, self.audio_cfg.sample_rate)
            with self._state_lock:
                self.file_stream_buffer = wav
                self.file_stream_cursor = 0
                self.current_file_label = file_path.name
                self.filters[self.active_filter_key].reset_state()

            dur_sec = len(wav) / float(self.audio_cfg.sample_rate)
            # Tính SNR nếu có file clean tương ứng trong test_pairs
            snr_note = ""
            clean_mate = file_path.parent / file_path.name.replace("_noisy.wav", "_clean.wav")
            if clean_mate.exists() and clean_mate != file_path:
                c_wav = load_and_normalize_wav_16k_mono(clean_mate, self.audio_cfg.sample_rate)
                m_len = min(len(c_wav), len(wav))
                noise = wav[:m_len] - c_wav[:m_len]
                in_snr = 10.0 * math.log10((float(np.sum(c_wav[:m_len] ** 2)) + 1e-8) / (float(np.sum(noise ** 2)) + 1e-8))
                snr_note = f" | Input SNR = {in_snr:.2f} dB"

            self.lbl_file_info.setText(f"Đang nạp: {file_path.name} ({dur_sec:.2f}s @ 16kHz Mono{snr_note})")
        except Exception as e:
            self.lbl_file_info.setText(f"Lỗi đọc file: {e}")

    def _load_selected_mixer_files(self) -> None:
        c_str = self.combo_clean_files.currentData()
        n_str = self.combo_noise_files.currentData()
        if not c_str or not n_str:
            return
        try:
            c_wav = load_and_normalize_wav_16k_mono(Path(c_str), self.audio_cfg.sample_rate)
            n_wav = load_and_normalize_wav_16k_mono(Path(n_str), self.audio_cfg.sample_rate)
            with self._state_lock:
                self.mixer_clean_buffer = c_wav
                self.mixer_noise_buffer = n_wav
                self.mixer_clean_cursor = 0
                self.mixer_noise_cursor = 0
                self.filters[self.active_filter_key].reset_state()
        except Exception as e:
            self._set_banner(f"Lỗi nạp file trộn nhiễu: {e}", is_warning=True)

    # --- CÁC SỰ KIỆN TƯƠNG TÁC GIAO DIỆN ---
    def _on_test_file_selected(self) -> None:
        self._load_selected_test_file()

    def _on_browse_wav(self) -> None:
        file_str, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Chọn file âm thanh WAV để lọc thời gian thực",
            str(DATA_DIR),
            "WAV Audio Files (*.wav);;All Files (*)",
        )
        if file_str:
            p = Path(file_str)
            self.combo_test_files.blockSignals(True)
            self.combo_test_files.addItem(f"[Custom] {p.name}", str(p))
            self.combo_test_files.setCurrentIndex(self.combo_test_files.count() - 1)
            self.combo_test_files.blockSignals(False)
            self._load_file_into_mode1(p)

    def _on_mixer_files_changed(self) -> None:
        self._load_selected_mixer_files()

    def _on_snr_slider_changed(self, val: int) -> None:
        self.live_snr_db = float(val)
        level_desc = "Nhiễu rất nặng" if val <= 0 else ("Nhiễu vừa" if val <= 10 else "Nhiễu nhẹ")
        self.lbl_snr_val.setText(f"{val:+d} dB ({level_desc})")

    def _on_filter_radio_toggled(self) -> None:
        for btn in self.filter_btn_group.buttons():
            if btn.isChecked():
                new_key = btn.text()
                with self._state_lock:
                    if new_key != self.active_filter_key:
                        self._pending_filter_key = new_key
                break

    def _on_toggle_play_pause(self) -> None:
        self.is_playing = not self.is_playing
        self.btn_play_pause.setText("Pause" if self.is_playing else "Play")

    def _on_restart_stream(self) -> None:
        with self._state_lock:
            self.file_stream_cursor = 0
            self.mixer_clean_cursor = 0
            self.mixer_noise_cursor = 0
            self.filters[self.active_filter_key].reset_state()
        self.is_playing = True
        self.btn_play_pause.setText("Pause")

    def _on_loop_toggled(self, checked: bool) -> None:
        self.loop_enabled = checked

    def _on_mode_tab_changed(self, tab_idx: int) -> None:
        self.current_mode = tab_idx
        self._start_audio_engine_for_current_mode()

    def _set_banner(self, msg: str, is_warning: bool = False) -> None:
        self.status_banner_msg = msg
        if is_warning:
            self.lbl_status_banner.setStyleSheet(
                "background-color: #4a1c1c; color: #feb2b2; padding: 5px 10px; border-radius: 4px; font-weight: bold;"
            )
        else:
            self.lbl_status_banner.setStyleSheet(
                "background-color: #1a202c; color: #90cdf4; padding: 5px 10px; border-radius: 4px;"
            )
        self.lbl_status_banner.setText(msg)

    # --- QUẢN LÝ LUỒNG AUDIO (SOUNDDEVICE STREAM & FALLBACK) ---
    def _stop_current_audio_engine(self) -> None:
        self.fallback_audio_timer.stop()
        if self.sd_stream is not None:
            try:
                self.sd_stream.stop()
                self.sd_stream.close()
            except Exception:
                pass
            self.sd_stream = None

    def _start_audio_engine_for_current_mode(self) -> None:
        self._stop_current_audio_engine()
        with self._state_lock:
            self.filters[self.active_filter_key].reset_state()

        block_size = self.audio_cfg.driver_block_size  # 1024 samples (64 ms) cho phần cứng
        sr = self.audio_cfg.sample_rate                # 16000 Hz

        # Nếu người dùng chọn Mode 3: Live Microphone
        if self.current_mode == self.MODE_MICROPHONE:
            mic_dev_id = self.combo_mic_devices.currentData()
            if not HAS_SOUNDDEVICE or mic_dev_id is None or int(mic_dev_id) < 0:
                msg = (
                    "Không tìm thấy Microphone trên máy tính này! "
                    "Hệ thống tự động duy trì bộ đệm an toàn (không crash). Hãy chuyển sang Mode 1 hoặc Mode 2 để demo."
                )
                self._set_banner(msg, is_warning=True)
                self.lbl_mic_status.setText(msg)
                self.fallback_audio_timer.start(64)
                return

            try:
                self.sd_stream = sd.Stream(
                    samplerate=sr,
                    blocksize=block_size,
                    device=(int(mic_dev_id), None),
                    channels=1,
                    dtype="float32",
                    latency="high",
                    callback=self._sd_duplex_mic_callback,
                )
                self.sd_stream.start()
                self._set_banner(
                    f"Đang thu âm trực tiếp từ Microphone [{self.combo_mic_devices.currentText()}] "
                    f"(Hardware block={block_size} samples, vòng lặp lọc nhân quả={self.audio_cfg.chunk_size} samples).",
                    is_warning=False,
                )
                return
            except Exception:
                try:
                    self.sd_stream = sd.InputStream(
                        samplerate=sr,
                        blocksize=block_size,
                        device=int(mic_dev_id),
                        channels=1,
                        dtype="float32",
                        latency="high",
                        callback=self._sd_input_only_mic_callback,
                    )
                    self.sd_stream.start()
                    self._set_banner(
                        f"Đang thu từ Microphone [{self.combo_mic_devices.currentText()}] (Chế độ hiển thị đồ thị, không phát ra loa).",
                        is_warning=False,
                    )
                    return
                except Exception as e2:
                    msg = f"Không thể mở luồng Microphone ({e2}). Đã chuyển sang chế độ an toàn không crash."
                    self._set_banner(msg, is_warning=True)
                    self.lbl_mic_status.setText(msg)
                    self.fallback_audio_timer.start(64)
                    return

        # Mode 1 (File Streaming) hoặc Mode 2 (Live Noise Mixer):
        # Ưu tiên mở Windows WASAPI (auto_convert=True) để loại bỏ hiện tượng rè/resample kém của MME cũ,
        # sau đó fallback sang DirectSound / Default MME nếu cần.
        if HAS_SOUNDDEVICE:
            wasapi_attempts = []
            ds_attempts = []
            try:
                for api in sd.query_hostapis():
                    dev_idx = int(api.get("default_output_device", -1))
                    api_name = api.get("name", "")
                    if dev_idx >= 0 and "WASAPI" in api_name:
                        wasapi_attempts.append((dev_idx, "WASAPI (auto_convert)", sd.WasapiSettings(auto_convert=True), "low"))
                    elif dev_idx >= 0 and "DirectSound" in api_name:
                        ds_attempts.append((dev_idx, "DirectSound", None, "high"))
            except Exception:
                pass
            output_attempts = wasapi_attempts + ds_attempts + [(None, "Default MME", None, "high")]

            last_err = None
            for dev_id, drv_label, extra_cfg, lat_mode in output_attempts:
                try:
                    self.sd_stream = sd.OutputStream(
                        device=dev_id,
                        samplerate=sr,
                        blocksize=block_size,
                        channels=1,
                        dtype="float32",
                        latency=lat_mode,
                        extra_settings=extra_cfg,
                        callback=self._sd_output_stream_callback,
                    )
                    self.sd_stream.start()
                    self.audio_output_available = True
                    self.active_driver_name = drv_label
                    mode_name = "Mode 1: File Streaming" if self.current_mode == self.MODE_FILE_STREAM else "Mode 2: Live Noise Mixer"
                    self._set_banner(
                        f"Đang phát qua {drv_label} ({mode_name} @ {sr} Hz) — "
                        f"Hardware Block = {block_size} samples (64 ms), Vòng lặp lọc nhân quả = {self.audio_cfg.chunk_size} samples (2.0 ms).",
                        is_warning=False,
                    )
                    return
                except Exception as e:
                    last_err = e

            self.audio_output_available = False
            self._set_banner(
                f"Không tìm thấy thiết bị Loa khả dụng ({last_err}) — Đang chạy Streaming thời gian thực (No-Audio Fallback).",
                is_warning=False,
            )

        # Fallback Timer (64ms = 1024 samples) CHỈ chạy khi máy không có thiết bị Loa
        self.fallback_audio_timer.start(64)

    # --- LÕI XỬ LÝ TÍN HIỆU THEO TỪNG CỤM 32 SAMPLES ---
    def _fetch_next_input_block(self, n_samples: int) -> np.ndarray:
        """Lấy `n_samples` (256 samples) tiếp theo từ nguồn Mode 1 hoặc Mode 2."""
        if not self.is_playing:
            return np.zeros(n_samples, dtype=np.float32)

        if self.current_mode == self.MODE_FILE_STREAM:
            buf = self.file_stream_buffer
            total = len(buf)
            if total == 0:
                return np.zeros(n_samples, dtype=np.float32)

            if self.file_stream_cursor + n_samples <= total:
                block = buf[self.file_stream_cursor : self.file_stream_cursor + n_samples].copy()
                self.file_stream_cursor += n_samples
                return block
            else:
                if self.loop_enabled:
                    part1 = buf[self.file_stream_cursor :]
                    rem = n_samples - len(part1)
                    part2 = buf[:rem]
                    self.file_stream_cursor = rem
                    return np.concatenate([part1, part2]).astype(np.float32)
                else:
                    part1 = buf[self.file_stream_cursor :]
                    self.file_stream_cursor = 0
                    self.is_playing = False
                    padded = np.zeros(n_samples, dtype=np.float32)
                    padded[: len(part1)] = part1
                    return padded

        elif self.current_mode == self.MODE_LIVE_MIXER:
            c_buf = self.mixer_clean_buffer
            n_buf = self.mixer_noise_buffer
            if len(c_buf) == 0 or len(n_buf) == 0:
                return np.zeros(n_samples, dtype=np.float32)

            if self.mixer_clean_cursor + n_samples > len(c_buf):
                self.mixer_clean_cursor = 0
            c_chunk = c_buf[self.mixer_clean_cursor : self.mixer_clean_cursor + n_samples]
            self.mixer_clean_cursor += n_samples

            if self.mixer_noise_cursor + n_samples > len(n_buf):
                self.mixer_noise_cursor = 0
            n_chunk = n_buf[self.mixer_noise_cursor : self.mixer_noise_cursor + n_samples]
            self.mixer_noise_cursor += n_samples

            # Trộn theo mức SNR trực tiếp từ thanh trượt
            c_rms = float(np.sqrt(np.mean(c_buf ** 2) + 1e-8))
            n_rms = float(np.sqrt(np.mean(n_buf ** 2) + 1e-8))
            target_n_rms = c_rms / (10.0 ** (self.live_snr_db / 20.0))
            mixed = c_chunk + n_chunk * (target_n_rms / (n_rms + 1e-8))
            return np.clip(mixed, -1.0, 1.0).astype(np.float32)

        return np.zeros(n_samples, dtype=np.float32)

    def _process_block_in_32_sample_chunks(self, in_block: np.ndarray) -> np.ndarray:
        """
        Chia gói âm thanh `in_block` (256 samples từ driver) thành từng cụm nhân quả `32 samples` (2.0 ms),
        chạy qua bộ lọc hiện tại và đẩy thông số sang hàng đợi không khóa cho GUI.
        """
        with self._state_lock:
            if self._pending_filter_key is not None:
                self.active_filter_key = self._pending_filter_key
                self._pending_filter_key = None
                self.filters[self.active_filter_key].reset_state()
                self.ema_latency_ms = 0.0
                self.ema_rtf = 0.0
            flt = self.filters[self.active_filter_key]

        chunk_size = self.audio_cfg.chunk_size
        total_len = len(in_block)
        out_block = np.zeros_like(in_block, dtype=np.float32)

        t0 = time.perf_counter()
        n_chunks = 0
        for start in range(0, total_len, chunk_size):
            end = min(start + chunk_size, total_len)
            sub = in_block[start:end]
            if len(sub) < chunk_size:
                pad = np.zeros(chunk_size, dtype=np.float32)
                pad[: len(sub)] = sub
                out_block[start:end] = flt.process(pad)[: len(sub)]
            else:
                out_block[start:end] = flt.process(sub)
            n_chunks += 1
        elapsed = time.perf_counter() - t0

        chunk_lat_ms = (elapsed / max(1, n_chunks)) * 1000.0
        audio_dur_sec = total_len / float(self.audio_cfg.sample_rate)
        rtf = elapsed / max(audio_dur_sec, 1e-8)

        if not self.telemetry_queue.full():
            try:
                self.telemetry_queue.put_nowait((in_block.copy(), out_block.copy(), chunk_lat_ms, rtf))
            except queue.Full:
                pass

        return out_block

    # --- SOUNDDEVICE C-LEVEL CALLBACKS (TRỰC TIẾP CHIA VÒNG LẶP 32 SAMPLES) & FALLBACK TICK ---
    def _sd_output_stream_callback(self, outdata: np.ndarray, frames: int, time_info, status) -> None:
        if status and status.output_underflow:
            self.underflow_count += 1
        self.callback_count += 1
        if not self.is_playing:
            outdata.fill(0.0)
            return
        in_block = self._fetch_next_input_block(frames)
        out_block = self._process_block_in_32_sample_chunks(in_block)
        outdata[:, 0] = out_block

    def _sd_duplex_mic_callback(self, indata: np.ndarray, outdata: np.ndarray, frames: int, time_info, status) -> None:
        if status and (status.output_underflow or status.input_overflow):
            self.underflow_count += 1
        self.callback_count += 1
        if not self.is_playing:
            outdata.fill(0.0)
            return
        in_block = indata[:, 0].astype(np.float32).copy()
        out_block = self._process_block_in_32_sample_chunks(in_block)
        outdata[:, 0] = out_block

    def _sd_input_only_mic_callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        self.callback_count += 1
        if not self.is_playing:
            return
        in_block = indata[:, 0].astype(np.float32).copy()
        _ = self._process_block_in_32_sample_chunks(in_block)

    def _on_fallback_audio_tick(self) -> None:
        if not self.is_playing:
            return
        if self.current_mode == self.MODE_MICROPHONE:
            return
        in_block = self._fetch_next_input_block(self.audio_cfg.driver_block_size)
        _ = self._process_block_in_32_sample_chunks(in_block)

    # --- CẬP NHẬT ĐỒ THỊ & TELEMETRY TRÊN LUỒNG GUI ---
    def _downsample_peak_envelope(self, buf: np.ndarray) -> np.ndarray:
        """Nén 9,600 mẫu về 1,200 điểm min/max envelope: giữ nguyên hình dạng sóng sắc nét nhưng giảm 16x tải vẽ CPU."""
        reshaped = buf.reshape(self.vis_bins, -1)
        out = np.empty(self.vis_bins * 2, dtype=np.float32)
        out[0::2] = reshaped.min(axis=1)
        out[1::2] = reshaped.max(axis=1)
        return out

    def _update_gui_telemetry_and_plots(self) -> None:
        updated = False
        last_lat, last_rtf = None, None
        last_in_db, last_out_db = None, None

        while not self.telemetry_queue.empty():
            try:
                in_b, out_b, lat_ms, rtf = self.telemetry_queue.get_nowait()
            except queue.Empty:
                break
            n = len(in_b)
            self.vis_input_buf = np.roll(self.vis_input_buf, -n)
            self.vis_input_buf[-n:] = in_b
            self.vis_output_buf = np.roll(self.vis_output_buf, -n)
            self.vis_output_buf[-n:] = out_b
            last_lat, last_rtf = lat_ms, rtf
            last_in_db = 20.0 * math.log10(float(np.sqrt(np.mean(in_b ** 2))) + 1e-6)
            last_out_db = 20.0 * math.log10(float(np.sqrt(np.mean(out_b ** 2))) + 1e-6)
            updated = True

        if not self.is_playing and self.btn_play_pause.text() == "Pause":
            self.btn_play_pause.setText("Play")

        if updated:
            self.curve_in.setData(self.time_axis, self._downsample_peak_envelope(self.vis_input_buf))
            self.curve_out.setData(self.time_axis, self._downsample_peak_envelope(self.vis_output_buf))

            if last_lat is not None and last_rtf is not None:
                if self.ema_latency_ms == 0.0:
                    self.ema_latency_ms = last_lat
                    self.ema_rtf = last_rtf
                    self.ema_in_db = last_in_db
                    self.ema_out_db = last_out_db
                else:
                    self.ema_latency_ms = 0.85 * self.ema_latency_ms + 0.15 * last_lat
                    self.ema_rtf = 0.85 * self.ema_rtf + 0.15 * last_rtf
                    self.ema_in_db = 0.80 * self.ema_in_db + 0.20 * last_in_db
                    self.ema_out_db = 0.80 * self.ema_out_db + 0.20 * last_out_db

                self.lbl_tel_latency.setText(f"Inference Latency: {self.ema_latency_ms:.3f} ms / chunk")
                rtf_color = "#68d391" if self.ema_rtf < 0.4 else "#fbd38d"
                self.lbl_tel_rtf.setStyleSheet(f"color: {rtf_color}; font-weight: bold;")
                self.lbl_tel_rtf.setText(f"Real-Time Factor (RTF): {self.ema_rtf:.4f}")
                self.lbl_tel_level.setText(f"In: {self.ema_in_db:+.1f} dBFS | Out: {self.ema_out_db:+.1f} dBFS")

                is_onnx = "ONNX" in self.active_filter_key
                backend_str = "CPU ONNX Runtime (Stateful)" if is_onnx else "CPU SciPy (lfilter+zi)"
                self.lbl_tel_device.setText(f"Bộ lọc: {self.active_filter_key} | {backend_str}")

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self._stop_current_audio_engine()
        self.gui_timer.stop()
        super().closeEvent(event)


if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    win = RealtimeDenoisingWindow()
    win.show()
    sys.exit(app.exec_())
