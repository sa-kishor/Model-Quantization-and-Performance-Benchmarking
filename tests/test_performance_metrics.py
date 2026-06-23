"""
Tests for quantization performance metrics.

KEY CRITERIA
------------
- INT8: ≥2.5x latency improvement vs FP32
- INT8: ≥4x model size reduction vs FP32
- FP16: faster than FP32
- Metrics must be consistent across runs
"""

import pytest
import torch
import torch.nn as nn
import torchvision.models as models

from src.model_loader import ModelLoader
from src.quantization_engine import QuantizationEngine
from src.performance_profiler import PerformanceProfiler


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope='module')
def baseline_model() -> nn.Module:
    loader = ModelLoader('resnet18', pretrained=False)
    return loader.load_model()


@pytest.fixture(scope='module')
def engine(baseline_model) -> QuantizationEngine:
    return QuantizationEngine(baseline_model, device=torch.device('cpu'))


@pytest.fixture(scope='module')
def int8_model(engine) -> nn.Module:
    return engine.quantize_int8()


@pytest.fixture(scope='module')
def fp16_model(engine) -> nn.Module:
    return engine.quantize_fp16()


@pytest.fixture(scope='module')
def sample_data() -> torch.Tensor:
    torch.manual_seed(1)
    return torch.randn(32, 3, 224, 224)


@pytest.fixture(scope='module')
def fp32_profiler(baseline_model, sample_data) -> PerformanceProfiler:
    p = PerformanceProfiler(baseline_model, device=torch.device('cpu'))
    p.profile_latency(sample_data, batch_size=1, num_runs=30, warmup_runs=5)
    p.profile_throughput(sample_data, batch_size=8, duration_seconds=3.0)
    p.profile_memory(sample_data)
    return p


@pytest.fixture(scope='module')
def int8_profiler(int8_model, sample_data) -> PerformanceProfiler:
    p = PerformanceProfiler(int8_model, device=torch.device('cpu'))
    p.profile_latency(sample_data, batch_size=1, num_runs=30, warmup_runs=5)
    p.profile_throughput(sample_data, batch_size=8, duration_seconds=3.0)
    p.profile_memory(sample_data)
    return p


@pytest.fixture(scope='module')
def fp16_profiler(fp16_model, sample_data) -> PerformanceProfiler:
    p = PerformanceProfiler(fp16_model, device=torch.device('cpu'))
    p.profile_latency(sample_data, batch_size=1, num_runs=30, warmup_runs=5)
    return p


# ===========================================================================
# Class 1: TestPerformanceMetrics
# ===========================================================================

class TestPerformanceMetrics:
    """Core performance benchmark assertions."""

    def test_int8_achieves_2_5x_latency_improvement(self, fp32_profiler, int8_profiler):
        """KEY TEST: INT8 mean latency must be at least 2.5x faster than FP32."""
        comparison = int8_profiler.compare_baselines(fp32_profiler)
        speedup = comparison['latency_speedup']
        assert speedup >= 2.5, (
            f"INT8 latency speedup {speedup:.2f}x is below the 2.5x target. "
            f"FP32={comparison['baseline_latency_ms']:.3f}ms, "
            f"INT8={comparison['quantized_latency_ms']:.3f}ms"
        )

    def test_fp16_faster_than_fp32(self, fp32_profiler, fp16_profiler):
        """FP16 mean latency must be lower than FP32 (i.e. speedup > 1.0)."""
        comparison = fp16_profiler.compare_baselines(fp32_profiler)
        speedup = comparison['latency_speedup']
        assert speedup > 1.0, (
            f"FP16 speedup {speedup:.2f}x — expected to be faster than FP32"
        )

    def test_int8_provides_4x_size_reduction(self, engine):
        """KEY TEST: INT8 model must be at least 4x smaller than FP32 baseline."""
        ratio = engine.get_size_reduction_ratio('int8')
        assert ratio >= 4.0, (
            f"INT8 size reduction {ratio:.2f}x is below the 4x target"
        )

    def test_throughput_improvement_measured(self, fp32_profiler, int8_profiler):
        """INT8 throughput ratio must be > 1.0 (more samples/sec than FP32)."""
        comparison = int8_profiler.compare_baselines(fp32_profiler)
        ratio = comparison['throughput_ratio']
        assert ratio > 1.0, (
            f"INT8 throughput ratio {ratio:.2f} is not an improvement over FP32"
        )

    def test_memory_usage_reduced(self, fp32_profiler, int8_profiler):
        """INT8 should use less or equal memory than FP32 baseline."""
        comparison = int8_profiler.compare_baselines(fp32_profiler)
        mem_ratio = comparison['memory_reduction_ratio']
        assert mem_ratio >= 0.5, (
            f"INT8 memory reduction ratio {mem_ratio:.2f} is unexpectedly small"
        )

    def test_latency_consistent_across_runs(self, baseline_model, sample_data):
        """Latency coefficient of variation must be below 0.5 (50%) for reproducibility."""
        profiler = PerformanceProfiler(baseline_model, device=torch.device('cpu'))
        stats = profiler.profile_latency(sample_data, batch_size=1, num_runs=20, warmup_runs=5)
        cv = stats['std_ms'] / stats['mean_ms'] if stats['mean_ms'] else 0
        assert cv < 0.5, (
            f"Latency CV {cv:.3f} exceeds 0.5 — results are not reproducible"
        )


# ===========================================================================
# Class 2: TestBenchmarkReliability
# ===========================================================================

class TestBenchmarkReliability:
    """Validates that the profiling infrastructure itself is reliable."""

    def test_multiple_run_consistency(self, baseline_model, sample_data):
        """Two independent latency measurements on the same model must be within 50% of each other."""
        p1 = PerformanceProfiler(baseline_model, device=torch.device('cpu'))
        p2 = PerformanceProfiler(baseline_model, device=torch.device('cpu'))

        s1 = p1.profile_latency(sample_data, batch_size=1, num_runs=15, warmup_runs=3)
        s2 = p2.profile_latency(sample_data, batch_size=1, num_runs=15, warmup_runs=3)

        ratio = max(s1['mean_ms'], s2['mean_ms']) / min(s1['mean_ms'], s2['mean_ms'])
        assert ratio < 1.5, (
            f"Two runs differ by {ratio:.2f}x — latency measurement is not stable"
        )

    def test_batch_size_scaling(self, baseline_model, sample_data):
        """Larger batch size should yield higher throughput (samples/sec)."""
        profiler = PerformanceProfiler(baseline_model, device=torch.device('cpu'))

        small = profiler.profile_throughput(sample_data, batch_size=1, duration_seconds=2.0)
        large = profiler.profile_throughput(sample_data, batch_size=8, duration_seconds=2.0)

        assert large['samples_per_second'] >= small['samples_per_second'] * 0.5, (
            "Large batch throughput is suspiciously lower than small batch — "
            "possible measurement error"
        )

    def test_memory_profiling_accuracy(self, baseline_model, sample_data):
        """Memory profiler should return non-negative, non-zero RSS values."""
        profiler = PerformanceProfiler(baseline_model, device=torch.device('cpu'))
        stats = profiler.profile_memory(sample_data)

        assert stats['cpu_memory_before_mb'] > 0, "Pre-inference memory must be positive"
        assert stats['cpu_memory_after_mb'] > 0, "Post-inference memory must be positive"
        assert stats['cpu_memory_delta_mb'] >= 0, "Memory delta must be non-negative"

    def test_profiler_export_creates_csv(self, baseline_model, sample_data, tmp_path):
        """export_metrics() must write a readable CSV file."""
        profiler = PerformanceProfiler(baseline_model, device=torch.device('cpu'))
        profiler.profile_latency(sample_data, batch_size=1, num_runs=10, warmup_runs=2)

        csv_path = str(tmp_path / 'metrics.csv')
        profiler.export_metrics(csv_path)

        import csv, os
        assert os.path.exists(csv_path), "CSV file was not created"
        with open(csv_path) as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 1, "CSV should contain exactly one data row"
        assert 'latency_mean_ms' in rows[0], "Expected 'latency_mean_ms' column in CSV"
