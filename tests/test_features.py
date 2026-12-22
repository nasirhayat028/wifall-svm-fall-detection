import numpy as np
import pytest

from wifall_svm.features import (
    RAW_FEATURE_NAMES,
    STAT_FEATURE_NAMES,
    WINDOW_FEATURE_NAMES,
    extract_packet_statistics,
    extract_packet_statistics_batch,
    extract_window_statistics,
    fit_scaler,
    transform_features,
    validate_feature_matrix,
)


def test_raw_feature_names_preserve_104_positions():
    assert len(RAW_FEATURE_NAMES) == 104
    assert RAW_FEATURE_NAMES[0] == "csi_000"
    assert RAW_FEATURE_NAMES[-1] == "csi_103"


def test_packet_statistics_are_finite_and_have_stable_shape():
    packet = np.arange(104, dtype=np.float64)
    features = extract_packet_statistics(packet)

    assert features.shape == (16,)
    assert np.isfinite(features).all()

    batch = np.vstack([packet, packet * -1])
    batch_features = extract_packet_statistics_batch(batch)
    assert batch_features.shape == (2, len(STAT_FEATURE_NAMES))


def test_packet_statistics_reject_wrong_or_nonfinite_input():
    with pytest.raises(ValueError, match="expected 104"):
        extract_packet_statistics(np.ones(103))

    with pytest.raises(ValueError, match="NaN or infinite"):
        extract_packet_statistics(np.full(104, np.nan))


def test_window_statistics_have_expected_shape_and_identity_free_values():
    window = np.arange(50 * 104, dtype=np.float64).reshape(50, 104)
    features = extract_window_statistics(window)

    assert features.shape == (len(WINDOW_FEATURE_NAMES),)
    assert np.isfinite(features).all()


def test_feature_quality_detects_constant_nonfinite_and_duplicate_names():
    matrix = np.array(
        [
            [1.0, np.nan],
            [1.0, 2.0],
        ],
        dtype=np.float64,
    )
    quality = validate_feature_matrix(matrix, ["same", "same"])

    assert quality["shape"] == [2, 2]
    assert quality["nan_count"] == 1
    assert quality["constant_feature_count"] == 1
    assert quality["duplicate_feature_names"] == ["same"]


def test_scaler_fits_training_only_and_heldout_does_not_refit():
    training = np.array([[1.0, 10.0], [3.0, 14.0]], dtype=np.float64)
    heldout = np.array([[1000.0, 1000.0]], dtype=np.float64)

    pipeline = fit_scaler(training)
    scaler = pipeline.named_steps["scaler"]
    training_mean = scaler.mean_.copy()
    training_scale = scaler.scale_.copy()

    transformed = transform_features(pipeline, heldout)

    assert transformed.shape == (1, 2)
    np.testing.assert_array_equal(scaler.mean_, training_mean)
    np.testing.assert_array_equal(scaler.scale_, training_scale)
    np.testing.assert_allclose(training_mean, [2.0, 12.0])


def test_scaler_rejects_nonfinite_or_empty_training():
    with pytest.raises(ValueError, match="cannot be empty"):
        fit_scaler(np.empty((0, 16)))

    with pytest.raises(ValueError, match="NaN or infinite"):
        fit_scaler(np.full((2, 16), np.inf))
