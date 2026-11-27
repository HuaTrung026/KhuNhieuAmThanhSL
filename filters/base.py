"""
Giao diện thống nhất (Strategy Pattern) cho mọi bộ lọc âm thanh thời gian thực.
Đảm bảo cả bộ lọc DSP truyền thống lẫn bộ lọc AI Học tăng cường đều dùng chung 1 hàm process(chunk).
"""
from abc import ABC, abstractmethod
import numpy as np


class BaseAudioFilter(ABC):
    """Lớp cơ sở cho tất cả các bộ lọc thời gian thực (Causal & Stateful)."""

    def __init__(self, name: str, chunk_size: int = 32):
        self.name = name
        self.chunk_size = chunk_size

    @abstractmethod
    def process(self, chunk: np.ndarray) -> np.ndarray:
        """
        Nhận vào 1 cụm mẫu âm thanh 1D float32 (ví dụ 16-32 samples hoặc 1 frame từ driver)
        và trả về cụm mẫu âm thanh đã lọc có cùng kích thước, duy trì trạng thái nhân quả.
        """
        pass

    @abstractmethod
    def reset_state(self) -> None:
        """Xoá bộ đệm trạng thái quá khứ (khi bắt đầu luồng âm thanh mới)."""
        pass

    def process_stream_in_chunks(self, signal: np.ndarray, chunk_size: int = None) -> np.ndarray:
        """
        Mô phỏng chính xác quá trình chảy dữ liệu thời gian thực:
        Cắt tín hiệu dài thành từng cụm nhỏ (16 - 32 samples) và đẩy qua hàm process(chunk).
        """
        c_size = chunk_size or self.chunk_size
        self.reset_state()
        x = np.asarray(signal, dtype=np.float32).reshape(-1)
        total_len = len(x)
        output = np.zeros_like(x, dtype=np.float32)

        for start in range(0, total_len, c_size):
            end = min(start + c_size, total_len)
            sub_chunk = x[start:end]
            if len(sub_chunk) < c_size:
                padded = np.zeros(c_size, dtype=np.float32)
                padded[: len(sub_chunk)] = sub_chunk
                filtered = self.process(padded)
                output[start:end] = filtered[: len(sub_chunk)]
            else:
                output[start:end] = self.process(sub_chunk)
        return output

