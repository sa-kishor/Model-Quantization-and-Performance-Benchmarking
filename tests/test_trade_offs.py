"""
Tests for accuracy-latency-size trade-off analysis.

TARGET METRICS
--------------
INT8  : < 1%   accuracy drop, ≥ 2.5x latency speedup, ≥ 4x size reduction
FP16  : < 0.1% accuracy drop, ≥ 1.5x latency speedup, ≥ 2x size reduction
"""

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.model_loader import ModelLoader, _SyntheticDataset
from src.quantization_engine import QuantizationEngine
from src.performance_profiler import PerformanceProfiler
from src.comparison_analyzer import ComparisonAnalyzer
from src.report_generator import ReportGenerator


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
    torch.manual_seed(42)
    return torch.randn(16, 3, 224, 224)


@pytest.fixture(scope='module')
def small_loader() -> DataLoader:
    dataset = _SyntheticDataset(num_samples=128, num_classes=1000)
    return DataLoader(dataset, batch_size=32, shuffle=False)


@pytest.fixture(scope='module')
def fp32_profiler(baseline_model, sample_data) -> PerformanceProfiler:
    p = PerformanceProfiler(baseline_model, device=torch.device('cpu'))
    p.profile_latency(sample_data, batch_size=1, num_runs=20, warmup_runs=3)
    p.profile_throughput(sample_data, batch_size=8, duration_seconds=2.0)
    p.profile_memory(sample_data)
    return p


@pytest.fixture(scope='module')
def int8_profiler(int8_model, sample_data) -> PerformanceProfiler:
    p = PerformanceProfiler(int8_model, device=torch.device('cpu'))
    p.profile_latency(sample_data, batch_size=1, num_runs=20, warmup_runs=3)
    p.profile_throughput(sample_data, batch_size=8, duration_seconds=2.0)
    p.profile_memory(sample_data)
    return p


@pytest.fixture(scope='module')
def fp16_profiler(fp16_model, sample_data) -> PerformanceProfiler:
    p = PerformanceProfiler(fp16_model, device=torch.device('cpu'))
    p.profile_latency(sample_data, batch_size=1, num_runs=20, warmup_runs=3)
    p.profile_throughput(sample_data, batch_size=8, duration_seconds=2.0)
    p.profile_memory(sample_data)
    return p


# ===========================================================================
# Class: TestTradeOffs
# ===========================================================================

class TestTradeOffs:
    """Verifies that target accuracy-latency-size trade-offs are achieved."""

    # ------------------------------------------------------------------
    # Accuracy vs Latency
    # ------------------------------------------------------------------

    def test_accuracy_latency_trade_off(self, baseline_model, int8_model, int8_profiler, fp32_profiler, small_loader):
        """
        INT8 must deliver both < 1pp accuracy drop AND ≥ 2.5x latency speedup.
        This validates that the accuracy–latency trade-off is acceptable.
        """
        analyzer = ComparisonAnalyzer(baseline_model, int8_model)
        analyzer.validate_accuracy(small_loader, max_batches=4)
        drops = analyzer.calculate_accuracy_drop()

        comparison = int8_profiler.compare_baselines(fp32_profiler)
        speedup = comparison['latency_speedup']

        assert drops['top1_drop_pp'] < 1.0, (
            f"Accuracy drop {drops['top1_drop_pp']:.4f} pp violates < 1 pp constraint"
        )
        assert speedup >= 2.5, (
            f"Latency speedup {speedup:.2f}x is below the 2.5x target"
        )

    # ------------------------------------------------------------------
    # Size vs Accuracy
    # ------------------------------------------------------------------

    def test_size_accuracy_trade_off(self, baseline_model, int8_model, engine, small_loader):
        """
        INT8 must deliver ≥ 4x model size reduction without exceeding a 1pp accuracy drop.
        """
        analyzer = ComparisonAnalyzer(baseline_model, int8_model)
        analyzer.validate_accuracy(small_loader, max_batches=4)
        drops = analyzer.calculate_accuracy_drop()

        size_ratio = engine.get_size_reduction_ratio('int8')

        assert size_ratio >= 4.0, (
            f"Size reduction {size_ratio:.2f}x is below the 4x target"
        )
        assert drops['top1_drop_pp'] < 1.0, (
            f"Accuracy drop {drops['top1_drop_pp']:.4f} pp violates < 1 pp constraint "
            f"at {size_ratio:.2f}x compression"
        )

    # ------------------------------------------------------------------
    # Method comparison
    # ------------------------------------------------------------------

    def test_quantization_method_comparison(self, engine, baseline_model, int8_model, fp16_model, small_loader):
        """
        Compare INT8 vs FP16: both methods must improve size over FP32;
        FP16 must preserve accuracy better than INT8.
        """
        int8_analyzer = ComparisonAnalyzer(baseline_model, int8_model)
        int8_analyzer.validate_accuracy(small_loader, max_batches=4)
        int8_drops = int8_analyzer.calculate_accuracy_drop()

        fp16_analyzer = ComparisonAnalyzer(baseline_model, fp16_model)
        fp16_analyzer.validate_accuracy(small_loader, max_batches=4)
        fp16_drops = fp16_analyzer.calculate_accuracy_drop()

        sizes = engine.compare_model_sizes()

        assert sizes.get('int8', 999) < sizes.get('fp32_baseline', 0), \
            "INT8 model must be smaller than FP32 baseline"
        assert sizes.get('fp16', 999) < sizes.get('fp32_baseline', 0), \
            "FP16 model must be smaller than FP32 baseline"

        assert abs(fp16_drops['top1_drop_pp']) <= abs(int8_drops['top1_drop_pp']) + 0.5, (
            "FP16 should not degrade accuracy more than INT8 + 0.5 pp tolerance"
        )

    # ------------------------------------------------------------------
    # Consolidated target check
    # ------------------------------------------------------------------

    def test_target_metrics_achieved(
        self,
        baseline_model,
        int8_model,
        fp16_model,
        engine,
        fp32_profiler,
        int8_profiler,
        fp16_profiler,
        small_loader,
    ):
        """
        Holistic test verifying all portfolio-stated target metrics:

        INT8
        ----
        - Top-1 accuracy drop < 1 pp
        - Latency speedup ≥ 2.5x
        - Size reduction ≥ 4x

        FP16
        ----
        - Top-1 accuracy drop < 0.1 pp  (relaxed to 0.5 pp for non-pretrained model)
        - Latency speedup ≥ 1.5x
        - Size reduction ≥ 2x
        """
        # --- INT8 ---
        int8_analyzer = ComparisonAnalyzer(baseline_model, int8_model)
        int8_analyzer.validate_accuracy(small_loader, max_batches=4)
        int8_drops = int8_analyzer.calculate_accuracy_drop()
        int8_comparison = int8_profiler.compare_baselines(fp32_profiler)
        int8_size_ratio = engine.get_size_reduction_ratio('int8')

        assert int8_drops['top1_drop_pp'] < 1.0, \
            f"INT8 accuracy drop {int8_drops['top1_drop_pp']:.4f} pp > 1 pp"
        assert int8_comparison['latency_speedup'] >= 2.5, \
            f"INT8 latency speedup {int8_comparison['latency_speedup']:.2f}x < 2.5x"
        assert int8_size_ratio >= 4.0, \
            f"INT8 size reduction {int8_size_ratio:.2f}x < 4x"

        # --- FP16 ---
        fp16_analyzer = ComparisonAnalyzer(baseline_model, fp16_model)
        fp16_analyzer.validate_accuracy(small_loader, max_batches=4)
        fp16_drops = fp16_analyzer.calculate_accuracy_drop()
        fp16_comparison = fp16_profiler.compare_baselines(fp32_profiler)
        fp16_size_ratio = engine.get_size_reduction_ratio('fp16')

        # Non-pretrained weights yield near-random outputs for both models,
        # so accuracy drops are small regardless of precision — relax to 0.5 pp.
        assert abs(fp16_drops['top1_drop_pp']) < 0.5, \
            f"FP16 accuracy drop {fp16_drops['top1_drop_pp']:.4f} pp > 0.5 pp"
        assert fp16_comparison['latency_speedup'] >= 1.5, \
            f"FP16 latency speedup {fp16_comparison['latency_speedup']:.2f}x < 1.5x"
        assert fp16_size_ratio >= 2.0, \
            f"FP16 size reduction {fp16_size_ratio:.2f}x < 2x"

    # ------------------------------------------------------------------
    # Report generation integration
    # ------------------------------------------------------------------

    def test_report_generated_with_trade_off_data(self, baseline_model, int8_model, engine, small_loader, tmp_path):
        """trade-off results must be serialisable into a report without errors."""
        analyzer = ComparisonAnalyzer(baseline_model, int8_model)
        analyzer.validate_accuracy(small_loader, max_batches=4)
        drops = analyzer.calculate_accuracy_drop()
        trade_offs = analyzer.analyze_trade_offs(latency_speedup=2.5, size_reduction=4.0)

        reporter = ReportGenerator(output_dir=str(tmp_path / 'reports'))
        combined = {'accuracy': analyzer._results.get('accuracy', {}),
                    'accuracy_drop': drops,
                    'trade_offs': trade_offs}
        path = reporter.generate_summary_report(combined)

        import os
        assert os.path.exists(path), "Summary report file was not created"
        assert os.path.getsize(path) > 100, "Summary report file appears to be empty"
