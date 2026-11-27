"""
Chế độ 4: Bộ lọc AI Học sâu nhân quả chạy trên ONNX Runtime.
Hỗ trợ cả 2 chế độ:
1. Stateful Layer-wise Cache ONNX (Mặc định mới): Mỗi tầng tích chập nhân quả truyền trực tiếp
   bộ đệm trạng thái `cache_in -> cache_out` kích thước `(K - 1) * d_l` qua ONNX Runtime.
   Nhờ đó tại mỗi cụm 32 samples (2.0 ms), mô hình chỉ tính tích chập đúng 32 bước thời gian mới,
   giúp CausalTCNFilter với vùng nhìn rộng 48 ms (R = 769 samples) đạt RTF < 0.10 trên CPU!
2. Fallback Input Ring Buffer ONNX: Lưu (R - 1) mẫu đầu vào nếu file ONNX chỉ có 1 cổng input.
"""
from pathlib import Path
from typing import List
import numpy as np
from filters.base import BaseAudioFilter


class ONNXAudioFilter(BaseAudioFilter):
    """
    Bộ lọc AI thời gian thực đóng gói mô hình CausalCNNFilter / CausalTCNFilter đã huấn luyện.
    """

    def __init__(
        self,
        onnx_path: Path,
        receptive_field: int,
        chunk_size: int = 32,
        name: str = "AI Filter (ONNX)",
    ):
        super().__init__(name=name, chunk_size=chunk_size)
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        self.receptive_field = max(1, int(receptive_field))
        self.history_len = self.receptive_field - 1

        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 1
        sess_options.inter_op_num_threads = 1
        sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        try:
            sess_options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            sess_options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        except Exception:
            pass

        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )

        self.inputs_meta = self.session.get_inputs()
        self.outputs_meta = self.session.get_outputs()
        self.is_stateful_cache = len(self.inputs_meta) > 1

        if self.is_stateful_cache:
            self.input_name = self.inputs_meta[0].name
            self.cache_input_names = [inp.name for inp in self.inputs_meta[1:]]
            self.output_names = [out.name for out in self.outputs_meta]
            self.cache_shapes = [tuple(int(dim) for dim in inp.shape) for inp in self.inputs_meta[1:]]
            self.caches: List[np.ndarray] = [
                np.zeros(shape, dtype=np.float32) for shape in self.cache_shapes
            ]
        else:
            self.input_name = self.inputs_meta[0].name
            self.output_name = self.outputs_meta[0].name
            self.ring_buffer = np.zeros(self.history_len, dtype=np.float32)

        # Warm-up ONNX Runtime arena ngay khi khởi tạo để khi chuyển nóng (Hot-Switch) không bị trễ nhịp đầu
        dummy = np.zeros(self.chunk_size, dtype=np.float32)
        for _ in range(3):
            self.process(dummy)
        self.reset_state()

    def reset_state(self) -> None:
        if self.is_stateful_cache:
            for c in self.caches:
                c.fill(0.0)
        else:
            self.ring_buffer.fill(0.0)

    def process(self, chunk: np.ndarray) -> np.ndarray:
        x = np.asarray(chunk, dtype=np.float32).reshape(-1)
        n_new = len(x)

        if self.is_stateful_cache:
            feed = {self.input_name: x.reshape(1, 1, n_new)}
            for name, c_val in zip(self.cache_input_names, self.caches):
                feed[name] = c_val
            outputs = self.session.run(self.output_names, feed)
            clean_chunk = outputs[0].reshape(-1)
            self.caches = outputs[1:]
            return np.clip(clean_chunk, -1.0, 1.0).astype(np.float32)

        if self.history_len > 0:
            full_input = np.concatenate([self.ring_buffer, x], axis=0)
            self.ring_buffer = full_input[-self.history_len :].copy()
        else:
            full_input = x

        ort_input = full_input.reshape(1, 1, -1)
        ort_out = self.session.run([self.output_name], {self.input_name: ort_input})[0]
        clean_chunk = ort_out.reshape(-1)[-n_new:]
        return np.clip(clean_chunk, -1.0, 1.0).astype(np.float32)
