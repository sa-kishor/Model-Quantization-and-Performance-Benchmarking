"""
Quantization engine: INT8 (static + dynamic) and FP16 quantization for PyTorch models.
Pass/fail criteria: INT8 < 1% accuracy drop, ~4x size reduction.
"""

import copy
import io
import logging
import os
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.quantization as tq

logger = logging.getLogger(__name__)


class QuantizationEngine:
    """Applies INT8, FP16, and dynamic quantization to a PyTorch model."""

    def __init__(self, model: nn.Module, device: Optional[torch.device] = None):
        """
        Args:
            model: A frozen (eval-mode) FP32 model.
            device: Target device. Defaults to CPU (required for static INT8).
        """
        self.baseline_model = model
        self.device = device or torch.device('cpu')
        self._quantized_models: Dict[str, nn.Module] = {}
        logger.info("QuantizationEngine initialised | device=%s", self.device)

    # ------------------------------------------------------------------
    # Public quantization methods
    # ------------------------------------------------------------------

    def quantize_int8(self, calibration_data: Optional[torch.Tensor] = None) -> nn.Module:
        """
        Static post-training INT8 quantization.

        Inserts observer stubs, calibrates with a small data batch, then
        converts to a quantized model.  Falls back to dynamic quantization
        when calibration data is not provided.
        """
        logger.info("Starting INT8 static quantization…")
        model_fp32 = copy.deepcopy(self.baseline_model).to('cpu').eval()

        model_fp32.qconfig = tq.get_default_qconfig('fbgemm')

        try:
            tq.prepare(model_fp32, inplace=True)
            if calibration_data is not None:
                cal = calibration_data.to('cpu')
                with torch.no_grad():
                    model_fp32(cal)
                logger.info("Calibration complete | samples=%d", cal.shape[0])
            else:
                dummy = torch.randn(8, 3, 224, 224)
                with torch.no_grad():
                    model_fp32(dummy)
                logger.info("Calibration complete with synthetic data")

            quantized = tq.convert(model_fp32, inplace=False)
            logger.info("INT8 static quantization complete")
        except Exception as exc:
            logger.warning("Static INT8 failed (%s); falling back to dynamic quantization", exc)
            quantized = self.quantize_dynamic()

        self._quantized_models['int8'] = quantized
        return quantized

    def quantize_fp16(self) -> nn.Module:
        """
        FP16 quantization via torch autocast-compatible half() conversion.

        On CPU this is a pure storage reduction (compute stays in FP32).
        On CUDA, autocast delivers true FP16 throughput.
        """
        logger.info("Starting FP16 quantization…")
        model_fp16 = copy.deepcopy(self.baseline_model).half().eval()
        self._quantized_models['fp16'] = model_fp16
        logger.info("FP16 quantization complete")
        return model_fp16

    def quantize_dynamic(self) -> nn.Module:
        """
        Dynamic INT8 quantization: weights quantized at load time, activations at runtime.
        No calibration data required.
        """
        logger.info("Starting dynamic INT8 quantization…")
        model_cpu = copy.deepcopy(self.baseline_model).to('cpu').eval()
        quantized = tq.quantize_dynamic(
            model_cpu,
            {nn.Linear, nn.Conv2d},
            dtype=torch.qint8,
        )
        self._quantized_models['dynamic_int8'] = quantized
        logger.info("Dynamic INT8 quantization complete")
        return quantized

    # ------------------------------------------------------------------
    # Size utilities
    # ------------------------------------------------------------------

    def get_quantized_model_size(self, model: nn.Module) -> float:
        """Return model size in MB by serialising to an in-memory buffer."""
        buf = io.BytesIO()
        torch.save(model.state_dict(), buf)
        size_mb = buf.tell() / (1024 ** 2)
        return round(size_mb, 3)

    def compare_model_sizes(self) -> Dict[str, float]:
        """
        Return a dict mapping precision label → size in MB for every
        available variant (baseline + all quantized).
        """
        sizes: Dict[str, float] = {
            'fp32_baseline': self.get_quantized_model_size(self.baseline_model),
        }
        for name, model in self._quantized_models.items():
            sizes[name] = self.get_quantized_model_size(model)

        logger.info("Model size comparison (MB): %s", sizes)
        for name, size in sizes.items():
            if name != 'fp32_baseline':
                ratio = sizes['fp32_baseline'] / size if size > 0 else float('inf')
                logger.info("  %s → %.3f MB  (%.2fx reduction vs FP32)", name, size, ratio)
        return sizes

    def get_size_reduction_ratio(self, quantized_key: str = 'int8') -> float:
        """Return the compression ratio of a quantized model vs the FP32 baseline."""
        sizes = self.compare_model_sizes()
        baseline = sizes.get('fp32_baseline', 1.0)
        quantized = sizes.get(quantized_key, baseline)
        if quantized == 0:
            return float('inf')
        ratio = baseline / quantized
        logger.info("Size reduction ratio (%s vs fp32): %.2fx", quantized_key, ratio)
        return round(ratio, 2)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save_quantized_model(self, model: nn.Module, path: str) -> None:
        """Serialise quantized model state dict to disk."""
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        torch.save(model.state_dict(), path)
        logger.info("Quantized model saved → %s", path)

    def load_quantized_model(self, model: nn.Module, path: str) -> nn.Module:
        """Load a previously saved quantized state dict into a model shell."""
        state_dict = torch.load(path, map_location='cpu')
        model.load_state_dict(state_dict)
        model.eval()
        logger.info("Quantized model loaded from %s", path)
        return model

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def get_available_models(self) -> Dict[str, nn.Module]:
        """Return all quantized model variants produced so far."""
        return dict(self._quantized_models)

    def get_model(self, key: str) -> Optional[nn.Module]:
        """Return a specific quantized model by key (e.g. 'int8', 'fp16')."""
        return self._quantized_models.get(key)
