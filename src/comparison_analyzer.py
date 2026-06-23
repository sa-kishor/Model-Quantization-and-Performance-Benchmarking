"""
Comparison analyzer: accuracy validation and trade-off analysis between
FP32 baseline and quantized model variants.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


class ComparisonAnalyzer:
    """Compares a quantized model against its FP32 baseline on accuracy and outputs."""

    def __init__(self, baseline_model: nn.Module, quantized_model: nn.Module):
        """
        Args:
            baseline_model: Original FP32 model (eval mode).
            quantized_model: Quantized variant to evaluate.
        """
        self.baseline = baseline_model
        self.quantized = quantized_model
        self._results: Dict[str, Any] = {}
        logger.info("ComparisonAnalyzer initialised")

    # ------------------------------------------------------------------
    # Accuracy validation
    # ------------------------------------------------------------------

    def validate_accuracy(
        self,
        test_data: DataLoader,
        device: Optional[torch.device] = None,
        max_batches: Optional[int] = None,
    ) -> Dict[str, float]:
        """
        Evaluate Top-1 and Top-5 accuracy for both baseline and quantized model.

        Args:
            test_data: DataLoader returning (images, labels).
            device: Inference device. Falls back to CPU for quantized models.
            max_batches: Stop after this many batches (useful for quick checks).

        Returns:
            Dict with baseline_top1, baseline_top5, quantized_top1, quantized_top5.
        """
        logger.info("Running accuracy validation…")
        cpu = torch.device('cpu')
        inf_device = device or cpu

        base_top1, base_top5 = self._evaluate(self.baseline, test_data, inf_device, max_batches)
        quant_top1, quant_top5 = self._evaluate(self.quantized, test_data, cpu, max_batches)

        results = {
            'baseline_top1': base_top1,
            'baseline_top5': base_top5,
            'quantized_top1': quant_top1,
            'quantized_top5': quant_top5,
        }
        self._results['accuracy'] = results
        logger.info(
            "Accuracy | baseline top1=%.2f%% top5=%.2f%% | quantized top1=%.2f%% top5=%.2f%%",
            base_top1, base_top5, quant_top1, quant_top5,
        )
        return results

    def calculate_accuracy_drop(self) -> Dict[str, float]:
        """
        Return absolute and relative accuracy drops.
        Raises RuntimeError if validate_accuracy() has not been called yet.
        """
        acc = self._results.get('accuracy')
        if not acc:
            raise RuntimeError("Call validate_accuracy() first.")

        top1_drop = acc['baseline_top1'] - acc['quantized_top1']
        top5_drop = acc['baseline_top5'] - acc['quantized_top5']
        rel_top1 = (top1_drop / acc['baseline_top1'] * 100) if acc['baseline_top1'] else 0.0

        drops = {
            'top1_drop_pp': round(top1_drop, 4),
            'top5_drop_pp': round(top5_drop, 4),
            'top1_relative_drop_pct': round(rel_top1, 4),
            'passes_1pct_threshold': abs(top1_drop) < 1.0,
        }
        self._results['accuracy_drop'] = drops
        logger.info("Accuracy drop | top1=%.4f pp (%.4f%%) | passes_1pct=%s",
                    top1_drop, rel_top1, drops['passes_1pct_threshold'])
        return drops

    # ------------------------------------------------------------------
    # Trade-off analysis
    # ------------------------------------------------------------------

    def analyze_trade_offs(
        self,
        latency_speedup: float,
        size_reduction: float,
    ) -> Dict[str, Any]:
        """
        Combine accuracy, latency, and size data into a trade-off summary.

        Args:
            latency_speedup: Ratio baseline_latency / quantized_latency.
            size_reduction: Ratio baseline_size_mb / quantized_size_mb.
        """
        if 'accuracy_drop' not in self._results:
            self.calculate_accuracy_drop()

        drops = self._results['accuracy_drop']
        trade_offs = {
            'top1_accuracy_drop_pp': drops['top1_drop_pp'],
            'latency_speedup': round(latency_speedup, 3),
            'size_reduction_ratio': round(size_reduction, 3),
            'efficiency_score': round(latency_speedup * size_reduction / max(abs(drops['top1_drop_pp']) + 0.01, 0.01), 2),
            'meets_int8_targets': (
                abs(drops['top1_drop_pp']) < 1.0
                and latency_speedup >= 2.5
                and size_reduction >= 4.0
            ),
            'meets_fp16_targets': (
                abs(drops['top1_drop_pp']) < 0.1
                and latency_speedup >= 1.5
                and size_reduction >= 2.0
            ),
        }
        self._results['trade_offs'] = trade_offs
        logger.info("Trade-off analysis: %s", trade_offs)
        return trade_offs

    # ------------------------------------------------------------------
    # Per-layer impact
    # ------------------------------------------------------------------

    def identify_bottlenecks(self) -> List[Dict[str, Any]]:
        """
        Compare per-layer output norms between baseline and quantized model
        on a single synthetic input to identify high-impact quantized layers.
        """
        logger.info("Identifying quantization bottlenecks per layer…")
        dummy = torch.randn(1, 3, 224, 224)
        impacts: List[Dict[str, Any]] = []

        baseline_activations: Dict[str, torch.Tensor] = {}
        quantized_activations: Dict[str, torch.Tensor] = {}

        hooks = []

        def _make_hook(store: dict, name: str):
            def _hook(_module, _inp, output):
                if isinstance(output, torch.Tensor):
                    store[name] = output.detach().float()
            return _hook

        for name, module in self.baseline.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear, nn.BatchNorm2d)):
                hooks.append(module.register_forward_hook(_make_hook(baseline_activations, name)))

        for name, module in self.quantized.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear, nn.BatchNorm2d)):
                hooks.append(module.register_forward_hook(_make_hook(quantized_activations, name)))

        with torch.no_grad():
            self.baseline(dummy)
            self.quantized(dummy.cpu())

        for hook in hooks:
            hook.remove()

        common_layers = set(baseline_activations.keys()) & set(quantized_activations.keys())
        for layer in sorted(common_layers):
            b_act = baseline_activations[layer]
            q_act = quantized_activations[layer]
            if b_act.shape != q_act.shape:
                continue
            diff = (b_act - q_act.float()).abs().mean().item()
            rel = diff / (b_act.abs().mean().item() + 1e-8)
            impacts.append({'layer': layer, 'mean_abs_diff': round(diff, 6), 'relative_diff': round(rel, 6)})

        impacts.sort(key=lambda x: x['relative_diff'], reverse=True)
        self._results['bottlenecks'] = impacts[:10]
        logger.info("Top bottleneck layers: %s", [i['layer'] for i in impacts[:5]])
        return impacts

    # ------------------------------------------------------------------
    # Output fidelity
    # ------------------------------------------------------------------

    def get_comparison_metrics(self) -> Dict[str, Any]:
        """Return a consolidated view of all collected comparison metrics."""
        return dict(self._results)

    def compare_output_statistics(self, sample_input: torch.Tensor) -> Dict[str, float]:
        """
        Compare raw logit statistics between baseline and quantized on one input.
        Returns cosine similarity and L2 distance of output tensors.
        """
        with torch.no_grad():
            base_out = self.baseline(sample_input.float()).float().flatten()
            try:
                quant_out = self.quantized(sample_input.cpu()).float().flatten()
            except Exception:
                quant_out = self.quantized(sample_input.float().cpu()).float().flatten()

        cosine_sim = torch.nn.functional.cosine_similarity(
            base_out.unsqueeze(0), quant_out.unsqueeze(0)
        ).item()
        l2_dist = torch.norm(base_out - quant_out).item()

        stats = {
            'cosine_similarity': round(cosine_sim, 6),
            'l2_distance': round(l2_dist, 6),
            'max_abs_diff': round((base_out - quant_out).abs().max().item(), 6),
            'mean_abs_diff': round((base_out - quant_out).abs().mean().item(), 6),
            'has_nan_baseline': bool(torch.isnan(base_out).any()),
            'has_nan_quantized': bool(torch.isnan(quant_out).any()),
        }
        self._results['output_statistics'] = stats
        return stats

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _evaluate(
        self,
        model: nn.Module,
        loader: DataLoader,
        device: torch.device,
        max_batches: Optional[int],
    ) -> Tuple[float, float]:
        """Return Top-1 and Top-5 accuracy (%) over the dataset."""
        model = model.to(device).eval()
        correct_top1 = 0
        correct_top5 = 0
        total = 0

        with torch.no_grad():
            for batch_idx, (images, labels) in enumerate(loader):
                if max_batches and batch_idx >= max_batches:
                    break
                try:
                    images = images.float().to(device)
                    labels = labels.to(device)
                    outputs = model(images)
                except RuntimeError:
                    images = images.float().cpu()
                    labels = labels.cpu()
                    outputs = model(images)

                _, top5_pred = outputs.topk(5, dim=1, largest=True, sorted=True)
                labels_view = labels.view(-1, 1)
                correct_top1 += (top5_pred[:, :1] == labels_view).sum().item()
                correct_top5 += (top5_pred == labels_view).any(dim=1).sum().item()
                total += labels.size(0)

        top1 = 100.0 * correct_top1 / total if total else 0.0
        top5 = 100.0 * correct_top5 / total if total else 0.0
        return round(top1, 4), round(top5, 4)
