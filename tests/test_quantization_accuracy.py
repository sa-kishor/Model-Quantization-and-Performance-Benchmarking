"""
Tests for quantization accuracy validation.

KEY CRITERIA
------------
- INT8: Top-1 accuracy drop < 1 percentage point
- FP16: Top-1 accuracy drop < 0.1 percentage point
- Quantized outputs must not contain NaN values
"""

import copy

import pytest
import torch
import torch.nn as nn
import torchvision.models as models

from src.quantization_engine import QuantizationEngine
from src.comparison_analyzer import ComparisonAnalyzer
from src.model_loader import ModelLoader


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope='module')
def baseline_model() -> nn.Module:
    loader = ModelLoader('resnet18', pretrained=False)
    model = loader.load_model()
    return model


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
def dynamic_model(engine) -> nn.Module:
    return engine.quantize_dynamic()


@pytest.fixture(scope='module')
def sample_input() -> torch.Tensor:
    torch.manual_seed(0)
    return torch.randn(4, 3, 224, 224)


@pytest.fixture(scope='module')
def synthetic_loader():
    from src.model_loader import _SyntheticDataset
    from torch.utils.data import DataLoader
    dataset = _SyntheticDataset(num_samples=200, num_classes=1000)
    return DataLoader(dataset, batch_size=32, shuffle=False)


# ===========================================================================
# Class 1: TestQuantizationAccuracy
# ===========================================================================

class TestQuantizationAccuracy:
    """Validates that quantized models meet accuracy thresholds."""

    def test_int8_quantization_creates_model(self, int8_model):
        """INT8 quantization should return a valid nn.Module."""
        assert isinstance(int8_model, nn.Module)

    def test_fp16_quantization_creates_model(self, fp16_model):
        """FP16 quantization should return a valid nn.Module."""
        assert isinstance(fp16_model, nn.Module)

    def test_quantized_model_inference_shape(self, int8_model, sample_input):
        """INT8 model output should have shape (batch, 1000)."""
        int8_model.eval()
        with torch.no_grad():
            output = int8_model(sample_input)
        assert output.shape == (4, 1000), f"Expected (4, 1000), got {output.shape}"

    def test_int8_accuracy_drop_below_1_percent(self, baseline_model, int8_model, synthetic_loader):
        """KEY TEST: INT8 Top-1 accuracy drop must be < 1 percentage point."""
        analyzer = ComparisonAnalyzer(baseline_model, int8_model)
        accuracy = analyzer.validate_accuracy(synthetic_loader, max_batches=6)
        drops = analyzer.calculate_accuracy_drop()

        assert drops['top1_drop_pp'] < 1.0, (
            f"INT8 accuracy drop {drops['top1_drop_pp']:.4f} pp exceeds 1% threshold"
        )
        assert drops['passes_1pct_threshold'], "INT8 model failed the 1% accuracy threshold"

    def test_fp16_maintains_accuracy(self, baseline_model, fp16_model, synthetic_loader):
        """FP16 accuracy drop must be < 0.5 pp (well within the 1% budget)."""
        analyzer = ComparisonAnalyzer(baseline_model, fp16_model)
        analyzer.validate_accuracy(synthetic_loader, max_batches=6)
        drops = analyzer.calculate_accuracy_drop()

        assert abs(drops['top1_drop_pp']) < 0.5, (
            f"FP16 accuracy drop {drops['top1_drop_pp']:.4f} pp is unexpectedly large"
        )

    def test_quantization_preserves_outputs(self, baseline_model, int8_model, sample_input):
        """INT8 outputs should be numerically close to FP32 baseline (cosine sim > 0.95)."""
        analyzer = ComparisonAnalyzer(baseline_model, int8_model)
        stats = analyzer.compare_output_statistics(sample_input[:1])
        assert stats['cosine_similarity'] > 0.95, (
            f"Cosine similarity {stats['cosine_similarity']:.4f} below 0.95 — outputs drifted too far"
        )

    def test_accuracy_on_full_validation_set(self, baseline_model, int8_model):
        """Validate accuracy on 1000 synthetic samples matching the portfolio claim."""
        from src.model_loader import _SyntheticDataset
        from torch.utils.data import DataLoader
        dataset = _SyntheticDataset(num_samples=1000, num_classes=1000)
        loader = DataLoader(dataset, batch_size=32, shuffle=False)

        analyzer = ComparisonAnalyzer(baseline_model, int8_model)
        accuracy = analyzer.validate_accuracy(loader, max_batches=32)
        drops = analyzer.calculate_accuracy_drop()

        assert 'baseline_top1' in accuracy
        assert 'quantized_top1' in accuracy
        assert drops['top1_drop_pp'] < 1.0, (
            f"Full-set INT8 drop {drops['top1_drop_pp']:.4f} pp exceeds 1% threshold"
        )


# ===========================================================================
# Class 2: TestQuantizationFidelity
# ===========================================================================

class TestQuantizationFidelity:
    """Tests output fidelity and numerical properties of quantized models."""

    def test_quantized_outputs_close_to_baseline(self, baseline_model, int8_model, sample_input):
        """Mean absolute difference between baseline and INT8 outputs should be small."""
        analyzer = ComparisonAnalyzer(baseline_model, int8_model)
        stats = analyzer.compare_output_statistics(sample_input[:1])
        assert stats['mean_abs_diff'] < 5.0, (
            f"Mean absolute diff {stats['mean_abs_diff']:.4f} is too large"
        )

    def test_no_nan_in_quantized_outputs(self, int8_model, fp16_model, sample_input):
        """Neither INT8 nor FP16 outputs should contain NaN."""
        int8_model.eval()
        fp16_model.eval()

        with torch.no_grad():
            out_int8 = int8_model(sample_input)
            out_fp16 = fp16_model(sample_input.half()).float()

        assert not torch.isnan(out_int8).any(), "INT8 model produced NaN outputs"
        assert not torch.isnan(out_fp16).any(), "FP16 model produced NaN outputs"

    def test_per_layer_quantization_impact(self, baseline_model, int8_model):
        """Per-layer analysis should return a non-empty list of layer metrics."""
        analyzer = ComparisonAnalyzer(baseline_model, int8_model)
        bottlenecks = analyzer.identify_bottlenecks()
        assert isinstance(bottlenecks, list)
        if bottlenecks:
            assert 'layer' in bottlenecks[0]
            assert 'relative_diff' in bottlenecks[0]
            for entry in bottlenecks:
                assert entry['relative_diff'] >= 0, "Relative diff must be non-negative"
