"""
Performance profiler: latency, throughput, and memory benchmarking for PyTorch models.
Target: INT8 achieves ≥2.5x latency improvement vs FP32 baseline.
"""

import csv
import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import psutil
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

_MB = 1024 ** 2


class PerformanceProfiler:
    """Measures latency, throughput, and memory for a single model."""

    def __init__(self, model: nn.Module, device: Optional[torch.device] = None):
        """
        Args:
            model: Model in eval mode.
            device: Target device for inference.
        """
        self.model = model
        self.device = device or torch.device('cpu')
        self.model.to(self.device)
        self.model.eval()
        self._metrics: Dict[str, Any] = {}
        logger.info("PerformanceProfiler initialised | device=%s", self.device)

    # ------------------------------------------------------------------
    # Core profiling methods
    # ------------------------------------------------------------------

    def profile_latency(
        self,
        data: torch.Tensor,
        batch_size: int = 1,
        num_runs: int = 100,
        warmup_runs: int = 10,
    ) -> Dict[str, float]:
        """
        Measure per-batch inference latency in milliseconds.

        Args:
            data: Input tensor (N, C, H, W).
            batch_size: Samples per forward pass.
            num_runs: Measurement iterations.
            warmup_runs: Warm-up iterations discarded from stats.

        Returns:
            dict with mean_ms, std_ms, p50_ms, p95_ms, p99_ms, min_ms, max_ms.
        """
        batch = self._prepare_batch(data, batch_size)
        latencies_ms: List[float] = []

        with torch.no_grad():
            for _ in range(warmup_runs):
                _ = self._forward(batch)

            for _ in range(num_runs):
                t0 = time.perf_counter()
                _ = self._forward(batch)
                latencies_ms.append((time.perf_counter() - t0) * 1000)

        arr = np.array(latencies_ms)
        stats = {
            'mean_ms': float(np.mean(arr)),
            'std_ms': float(np.std(arr)),
            'p50_ms': float(np.percentile(arr, 50)),
            'p95_ms': float(np.percentile(arr, 95)),
            'p99_ms': float(np.percentile(arr, 99)),
            'min_ms': float(np.min(arr)),
            'max_ms': float(np.max(arr)),
        }
        self._metrics['latency'] = stats
        logger.info("Latency profile | mean=%.3fms std=%.3fms p95=%.3fms", stats['mean_ms'], stats['std_ms'], stats['p95_ms'])
        return stats

    def profile_throughput(
        self,
        data: torch.Tensor,
        batch_size: int = 32,
        duration_seconds: float = 5.0,
    ) -> Dict[str, float]:
        """
        Measure sustained throughput as samples per second.

        Args:
            data: Input tensor.
            batch_size: Samples per forward pass.
            duration_seconds: How long to run the benchmark.

        Returns:
            dict with samples_per_second, batches_per_second, total_batches.
        """
        batch = self._prepare_batch(data, batch_size)
        total_samples = 0
        total_batches = 0
        deadline = time.perf_counter() + duration_seconds

        with torch.no_grad():
            while time.perf_counter() < deadline:
                _ = self._forward(batch)
                total_batches += 1
                total_samples += batch_size

        elapsed = duration_seconds
        stats = {
            'samples_per_second': total_samples / elapsed,
            'batches_per_second': total_batches / elapsed,
            'total_batches': total_batches,
            'batch_size': batch_size,
        }
        self._metrics['throughput'] = stats
        logger.info("Throughput | %.1f samples/s (batch_size=%d)", stats['samples_per_second'], batch_size)
        return stats

    def profile_memory(self, data: torch.Tensor) -> Dict[str, float]:
        """
        Measure peak process memory consumption during a forward pass (MB).

        Uses psutil for CPU memory and torch.cuda if a GPU is active.
        """
        batch = self._prepare_batch(data, batch_size=1)

        process = psutil.Process(os.getpid())
        mem_before_mb = process.memory_info().rss / _MB

        if self.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(self.device)

        with torch.no_grad():
            _ = self._forward(batch)

        mem_after_mb = process.memory_info().rss / _MB
        cpu_delta_mb = max(mem_after_mb - mem_before_mb, 0.0)

        gpu_peak_mb = 0.0
        if self.device.type == 'cuda':
            gpu_peak_mb = torch.cuda.max_memory_allocated(self.device) / _MB

        stats = {
            'cpu_memory_before_mb': round(mem_before_mb, 2),
            'cpu_memory_after_mb': round(mem_after_mb, 2),
            'cpu_memory_delta_mb': round(cpu_delta_mb, 2),
            'gpu_peak_memory_mb': round(gpu_peak_mb, 2),
        }
        self._metrics['memory'] = stats
        logger.info("Memory profile | cpu_delta=%.2fMB gpu_peak=%.2fMB", cpu_delta_mb, gpu_peak_mb)
        return stats

    def profile_all(
        self,
        data: torch.Tensor,
        batch_size: int = 1,
        num_runs: int = 100,
    ) -> Dict[str, Any]:
        """Run latency, throughput, and memory profiling in one call."""
        logger.info("Running full profiling suite…")
        results = {
            'latency': self.profile_latency(data, batch_size=batch_size, num_runs=num_runs),
            'throughput': self.profile_throughput(data, batch_size=max(batch_size, 8)),
            'memory': self.profile_memory(data),
        }
        self._metrics.update(results)
        return results

    # ------------------------------------------------------------------
    # Statistics and comparison helpers
    # ------------------------------------------------------------------

    def calculate_statistics(self) -> Dict[str, Any]:
        """Return all collected metrics with a top-level summary."""
        if not self._metrics:
            logger.warning("No metrics collected yet — run profile_all() first.")
        return dict(self._metrics)

    def compare_baselines(
        self,
        baseline_profiler: 'PerformanceProfiler',
    ) -> Dict[str, float]:
        """
        Compare this profiler's metrics against a baseline profiler.

        Returns latency_speedup, throughput_ratio, memory_reduction_ratio.
        """
        base_lat = baseline_profiler._metrics.get('latency', {}).get('mean_ms', 1.0)
        this_lat = self._metrics.get('latency', {}).get('mean_ms', 1.0)

        base_thr = baseline_profiler._metrics.get('throughput', {}).get('samples_per_second', 1.0)
        this_thr = self._metrics.get('throughput', {}).get('samples_per_second', 1.0)

        base_mem = baseline_profiler._metrics.get('memory', {}).get('cpu_memory_after_mb', 1.0)
        this_mem = self._metrics.get('memory', {}).get('cpu_memory_after_mb', 1.0)

        comparison = {
            'latency_speedup': round(base_lat / this_lat, 3) if this_lat else float('inf'),
            'throughput_ratio': round(this_thr / base_thr, 3) if base_thr else float('inf'),
            'memory_reduction_ratio': round(base_mem / this_mem, 3) if this_mem else float('inf'),
            'baseline_latency_ms': round(base_lat, 3),
            'quantized_latency_ms': round(this_lat, 3),
        }
        logger.info("Baseline comparison: %s", comparison)
        return comparison

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def export_metrics(self, path: str) -> None:
        """Flatten all metrics and write to a CSV file."""
        flat: Dict[str, Any] = {}
        for section, values in self._metrics.items():
            if isinstance(values, dict):
                for k, v in values.items():
                    flat[f"{section}_{k}"] = v
            else:
                flat[section] = values

        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        with open(path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(flat.keys()))
            writer.writeheader()
            writer.writerow(flat)
        logger.info("Metrics exported → %s", path)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _prepare_batch(self, data: torch.Tensor, batch_size: int) -> torch.Tensor:
        n = min(batch_size, len(data)) if hasattr(data, '__len__') else batch_size
        if isinstance(data, torch.Tensor):
            batch = data[:n]
        else:
            batch = torch.randn(n, 3, 224, 224)

        if self.device.type == 'cuda':
            return batch.to(self.device)
        return batch.to('cpu')

    def _forward(self, batch: torch.Tensor) -> torch.Tensor:
        """Run a forward pass, handling FP16 models transparently."""
        try:
            return self.model(batch)
        except RuntimeError:
            return self.model(batch.float())
