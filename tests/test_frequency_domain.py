import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from core.frequency_domain import (
    MAX_1D_LENGTH,
    MAX_IMAGE_DIMENSION,
    dft2,
    direct_dft,
    direct_idft,
    idft2,
    magnitude_spectrum,
    reconstruct_uint8,
)
from ui.spectrum_view import plot_spectrum


def assert_complex_close(actual, expected, tolerance=1e-10):
    assert actual.shape == np.asarray(expected).shape
    assert np.max(np.abs(actual - np.asarray(expected))) < tolerance


def test_dft_impulse_at_zero_is_all_ones():
    result = direct_dft(np.array([1, 0, 0, 0], dtype=np.float64))
    assert_complex_close(result, np.ones(4, dtype=np.complex128))


def test_dft_shifted_impulse_has_known_phase_ramp():
    result = direct_dft(np.array([0, 1, 0, 0], dtype=np.float64))
    assert_complex_close(result, np.array([1, -1j, -1, 1j]))


def test_dft_constant_signal_has_only_dc():
    result = direct_dft(np.array([3, 3, 3, 3], dtype=np.int16))
    assert_complex_close(result, np.array([12, 0, 0, 0]))


def test_dft_alternating_signal_has_nyquist_component():
    result = direct_dft(np.array([1, -1, 1, -1], dtype=np.float64))
    assert_complex_close(result, np.array([0, 0, 4, 0]))


def test_complex_signal_round_trip():
    signal = np.array([1 + 2j, -3 + 0.5j, 4 - 1j], dtype=np.complex128)
    assert_complex_close(direct_idft(direct_dft(signal)), signal)


def test_idft_known_dc_spectrum():
    spectrum = np.array([8, 0, 0, 0], dtype=np.complex128)
    assert_complex_close(direct_idft(spectrum), np.array([2, 2, 2, 2]))


def test_dft_linearity():
    first = np.array([1, 2, 0, -1], dtype=np.float64)
    second = np.array([0, 3, 1, 2], dtype=np.float64)
    assert_complex_close(direct_dft(2 * first - 3 * second), 2 * direct_dft(first) - 3 * direct_dft(second))


def test_low_level_transforms_preserve_inputs_and_return_independent_complex_data():
    signal = np.array([1, 2, 3], dtype=np.int16)
    before = signal.copy()
    transformed = direct_dft(signal)
    inverted = direct_idft(transformed)
    assert np.array_equal(signal, before)
    assert transformed.dtype == np.complex128 and inverted.dtype == np.complex128
    assert not np.shares_memory(transformed, signal)


def test_real_signal_has_conjugate_symmetry():
    result = direct_dft(np.array([2, 7, 1, 4, 9], dtype=np.float64))
    for index in range(1, result.size):
        assert abs(result[index] - np.conjugate(result[-index])) < 1e-10


def test_2d_origin_impulse_is_all_ones():
    image = np.zeros((2, 3), dtype=np.uint8)
    image[0, 0] = 1
    assert_complex_close(dft2(image), np.ones((2, 3), dtype=np.complex128))


def test_2d_constant_image_has_only_dc():
    spectrum = dft2(np.full((2, 3), 5, dtype=np.uint8))
    assert abs(spectrum[0, 0] - 30) < 1e-10
    spectrum[0, 0] = 0
    assert np.max(np.abs(spectrum)) < 1e-10


def test_2d_non_square_round_trip_and_reconstruction():
    image = np.array([[0, 10, 30], [90, 170, 255]], dtype=np.uint8)
    spectrum = dft2(image)
    reconstructed = idft2(spectrum)
    assert_complex_close(reconstructed, image.astype(np.complex128), tolerance=1e-9)
    assert np.array_equal(reconstruct_uint8(spectrum), image)


def test_2d_transform_preserves_image_and_uses_independent_storage():
    image = np.array([[1, 2], [3, 4]], dtype=np.uint8)
    before = image.copy()
    spectrum = dft2(image)
    assert np.array_equal(image, before)
    assert not np.shares_memory(spectrum, image)


def test_unmodified_complex_spectrum_round_trip():
    spectrum = np.array([[1 + 2j, 3 - 1j], [-2 + 0.5j, 4 + 3j]], dtype=np.complex128)
    spatial = idft2(spectrum)
    row_transformed = np.vstack([direct_dft(row) for row in spatial])
    recovered = np.column_stack(
        [direct_dft(row_transformed[:, column]) for column in range(row_transformed.shape[1])]
    )
    assert_complex_close(recovered, spectrum, tolerance=1e-9)


def test_magnitude_without_centering_uses_log1p():
    spectrum = np.array([[0, 3 + 4j]], dtype=np.complex128)
    display = magnitude_spectrum(spectrum, centered=False)
    assert np.allclose(display, np.array([[0.0, np.log(6.0)]]))


def test_centering_moves_dc_to_floor_half_indices():
    spectrum = np.zeros((3, 5), dtype=np.complex128)
    spectrum[0, 0] = 9
    centered = magnitude_spectrum(spectrum)
    assert centered[1, 2] == pytest.approx(np.log(10.0))
    assert np.count_nonzero(centered) == 1


def test_magnitude_output_contract_and_input_immutability():
    spectrum = np.array([[1 + 1j, 2], [3j, 4]], dtype=np.complex128)
    before = spectrum.copy()
    display = magnitude_spectrum(spectrum)
    assert display.dtype == np.float64 and display.shape == spectrum.shape
    assert np.all(display >= 0) and np.array_equal(spectrum, before)


@pytest.mark.parametrize("operation", [direct_dft, direct_idft])
@pytest.mark.parametrize("bad", [
    [1, 2],
    np.array([], dtype=np.float64),
    np.zeros((2, 2), dtype=np.float64),
    np.array([True, False]),
    np.array(["1", "2"]),
    np.array([np.nan]),
    np.array([np.inf + 0j]),
])
def test_low_level_invalid_inputs_are_rejected(operation, bad):
    with pytest.raises((TypeError, ValueError)):
        operation(bad)


@pytest.mark.parametrize("bad", [
    np.zeros((2, 2), dtype=np.float64),
    np.zeros((2, 2, 3), dtype=np.uint8),
    np.zeros((0, 2), dtype=np.uint8),
    np.zeros((2,), dtype=np.uint8),
    [[1, 2]],
])
def test_dft2_rejects_invalid_image_contract(bad):
    with pytest.raises((TypeError, ValueError)):
        dft2(bad)


def test_size_guards_reject_accidental_large_workloads():
    with pytest.raises(ValueError, match="educational limit"):
        direct_dft(np.zeros(MAX_1D_LENGTH + 1, dtype=np.float64))
    with pytest.raises(ValueError, match="direct-DFT limit"):
        dft2(np.zeros((1, MAX_IMAGE_DIMENSION + 1), dtype=np.uint8))


@pytest.mark.parametrize("bad", [
    np.zeros((0, 2), dtype=np.complex128),
    np.zeros((2,), dtype=np.complex128),
    np.zeros((2, 2, 2), dtype=np.complex128),
    np.array([[np.nan + 0j]]),
    np.array([[True]]),
])
def test_spectrum_operations_reject_invalid_inputs(bad):
    for operation in (idft2, magnitude_spectrum, reconstruct_uint8):
        with pytest.raises((TypeError, ValueError)):
            operation(bad)


@pytest.mark.parametrize("tolerance", [True, 0, -1, np.inf, np.nan, "small"])
def test_reconstruction_rejects_invalid_tolerance(tolerance):
    with pytest.raises((TypeError, ValueError)):
        reconstruct_uint8(np.ones((1, 1), dtype=np.complex128), tolerance=tolerance)


def test_reconstruction_rejects_material_imaginary_residual():
    spectrum = np.array([[1j]], dtype=np.complex128)
    with pytest.raises(ValueError, match="imaginary residual"):
        reconstruct_uint8(spectrum)


def test_plot_spectrum_displays_precomputed_data_only():
    display = np.arange(6, dtype=np.float64).reshape(2, 3)
    figure, axis = plot_spectrum(display, title="Manual Spectrum")
    assert len(axis.images) == 1
    assert np.array_equal(np.asarray(axis.images[0].get_array()), display)
    assert axis.get_title() == "Manual Spectrum"
    assert axis.get_xlabel() == "Horizontal Frequency Index"
    assert axis.get_ylabel() == "Vertical Frequency Index"
    plt.close(figure)


@pytest.mark.parametrize("bad", [
    [[1, 2]],
    np.zeros((2,), dtype=np.float64),
    np.zeros((0, 2), dtype=np.float64),
    np.array([[True]]),
    np.array([[np.nan]]),
])
def test_plot_spectrum_rejects_invalid_display_data(bad):
    with pytest.raises((TypeError, ValueError)):
        plot_spectrum(bad)
