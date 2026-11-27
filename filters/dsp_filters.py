"""
Hai bộ lọc DSP truyền thống làm mốc đối chứng (Baselines) và chế độ Bypass:
1. BypassFilter: Giữ nguyên tín hiệu nhiễu gốc.
2. MovingAverageFilter: Bộ lọc Trung bình trượt nhân quả y[n] = (1/M) * sum_{k=0}^{M-1} x[n-k].
3. FIRHammingFilter: Bộ lọc thông dải FIR cửa sổ Hamming (300Hz - 3400Hz).

Tất cả đều sử dụng trạng thái bộ đệm `zi` của scipy.signal.lfilter để đảm bảo
xử lý từng cụm 16-32 samples liên tục mà KHÔNG bị tiếng nổ lụp bụp ở ranh giới gói tin.
"""
import numpy as np
from scipy import signal
from filters.base import BaseAudioFilter


class BypassFilter(BaseAudioFilter):
    """Chế độ 1: Đi thẳng (không lọc)."""

    def __init__(self, chunk_size: int = 32):
        super().__init__(name="Bypass (Noisy)", chunk_size=chunk_size)

    def process(self, chunk: np.ndarray) -> np.ndarray:
        return np.asarray(chunk, dtype=np.float32).copy()

    def reset_state(self) -> None:
        pass


class MovingAverageFilter(BaseAudioFilter):
    """
    Chế độ 2: Bộ lọc Trung bình trượt nhân quả (Causal Moving Average).
    Công thức: y[n] = (1/M) * sum_{k=0}^{M-1} x[n-k]
    """

    def __init__(self, window_size: int = 16, chunk_size: int = 32):
        super().__init__(name=f"Moving Average (M={window_size})", chunk_size=chunk_size)
        self.window_size = window_size
        self.b = np.ones(window_size, dtype=np.float64) / float(window_size)
        self.a = np.array([1.0], dtype=np.float64)
        self.zi = np.zeros(window_size - 1, dtype=np.float64)

    def process(self, chunk: np.ndarray) -> np.ndarray:
        x = np.asarray(chunk, dtype=np.float64)
        y, self.zi = signal.lfilter(self.b, self.a, x, zi=self.zi)
        return y.astype(np.float32)

    def reset_state(self) -> None:
        self.zi = np.zeros(self.window_size - 1, dtype=np.float64)


class FIRHammingFilter(BaseAudioFilter):
    """
    Chế độ 3: Bộ lọc FIR cửa sổ Hamming thông dải (Band-pass 300 Hz - 3400 Hz).
    Công thức cửa sổ: w[k] = 0.54 - 0.46 * cos(2*pi*k / (M-1))
    """

    def __init__(
        self,
        num_taps: int = 63,
        lowcut: float = 300.0,
        highcut: float = 3400.0,
        sample_rate: int = 16000,
        chunk_size: int = 32,
    ):
        super().__init__(name=f"FIR Hamming (M={num_taps})", chunk_size=chunk_size)
        self.num_taps = num_taps
        self.b = signal.firwin(
            num_taps,
            cutoff=[lowcut, highcut],
            window="hamming",
            pass_zero=False,
            fs=sample_rate,
        ).astype(np.float64)
        self.a = np.array([1.0], dtype=np.float64)
        self.zi = np.zeros(num_taps - 1, dtype=np.float64)

    def process(self, chunk: np.ndarray) -> np.ndarray:
        x = np.asarray(chunk, dtype=np.float64)
        y, self.zi = signal.lfilter(self.b, self.a, x, zi=self.zi)
        return y.astype(np.float32)

    def reset_state(self) -> None:
        self.zi = np.zeros(self.num_taps - 1, dtype=np.float64)

