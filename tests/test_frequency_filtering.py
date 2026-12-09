import numpy as np
import pytest

from core.frequency_domain import (
    apply_centered_mask,
    dft2,
    frequency_filter,
    ideal_high_pass_mask,
    ideal_low_pass_mask,
    reconstructed_real,
    signed_frequency_display,
)


def test_odd_non_square_low_mask_is_exact_and_inclusive():
    expected = np.array(
        [[0, 0, 1, 0, 0], [0, 1, 1, 1, 0], [0, 0, 1, 0, 0]],
        dtype=np.float64,
    )
    assert np.array_equal(ideal_low_pass_mask((3, 5), 1), expected)


def test_even_mask_cutoff_zero_keeps_only_dc():
    mask = ideal_low_pass_mask((4, 6), 0)
    expected = np.zeros((4, 6))
    expected[2, 3] = 1
    assert np.array_equal(mask, expected)


@pytest.mark.parametrize("shape,cutoff", [((3, 5), 0), ((3, 5), 1), ((4, 6), 2)])
def test_low_high_masks_are_exact_complements(shape, cutoff):
    low = ideal_low_pass_mask(shape, cutoff)
    high = ideal_high_pass_mask(shape, cutoff)
    assert np.array_equal(low + high, np.ones(shape))


def test_maximum_cutoff_keeps_every_coefficient():
    cutoff = np.hypot(2, 3)
    assert np.array_equal(ideal_low_pass_mask((4, 6), cutoff), np.ones((4, 6)))


def test_centered_mask_maps_to_unshifted_spectrum():
    spectrum = np.arange(15).reshape(3, 5).astype(np.complex128)
    mask = np.zeros((3, 5))
    mask[1, 2] = 1
    filtered = apply_centered_mask(spectrum, mask)
    expected = np.zeros((3, 5), dtype=np.complex128)
    expected[0, 0] = spectrum[0, 0]
    assert np.array_equal(filtered, expected)


def test_mask_multiplication_preserves_complex_phase():
    spectrum = np.array([[1 + 2j, 3 - 4j], [-2 + 5j, 7 + 1j]])
    mask = np.array([[1.0, 0.5], [0.25, 0.0]])
    expected = np.empty((2, 2), dtype=np.complex128)
    for row in range(2):
        for column in range(2):
            mr = (row + 1) % 2
            mc = (column + 1) % 2
            expected[row, column] = spectrum[row, column] * mask[mr, mc]
    assert np.array_equal(apply_centered_mask(spectrum, mask), expected)


def test_constant_low_pass_preserves_and_high_pass_removes_dc():
    image = np.full((3, 5), 17, dtype=np.uint8)
    _, _, low_spectrum, low_result = frequency_filter(image, 0, mode="low-pass")
    _, _, high_spectrum, high_result = frequency_filter(image, 0, mode="high-pass")
    assert np.allclose(low_result.real, image, atol=1e-11)
    assert np.max(np.abs(low_result.imag)) < 1e-11
    assert np.allclose(high_spectrum, 0, atol=1e-11)
    assert np.allclose(high_result, 0, atol=1e-11)
    assert np.isclose(low_spectrum[0, 0], image.sum())


def test_impulse_filtered_spectrum_equals_unshifted_mask():
    image = np.zeros((3, 5), dtype=np.uint8)
    image[0, 0] = 1
    _, mask, filtered, _ = frequency_filter(image, 1, mode="low-pass")
    expected = np.zeros((3, 5), dtype=np.complex128)
    for row in range(3):
        for column in range(5):
            expected[row, column] = mask[(row + 1) % 3, (column + 2) % 5]
    assert np.array_equal(filtered, expected)


def test_low_plus_high_reconstructs_original_non_square_image():
    image = np.array([[0, 10, 50], [90, 170, 255]], dtype=np.uint8)
    _, _, _, low = frequency_filter(image, 1, mode="low-pass")
    _, _, _, high = frequency_filter(image, 1, mode="high-pass")
    assert np.allclose(low + high, image, atol=1e-11)


def test_reconstructed_real_preserves_signed_information():
    image = np.array([[0, 0], [0, 255]], dtype=np.uint8)
    _, _, filtered, result = frequency_filter(image, 0, mode="high-pass")
    signed = reconstructed_real(filtered)
    assert np.allclose(signed, result.real, atol=1e-12)
    assert signed.min() < 0 < signed.max()


def test_signed_display_uses_neutral_mid_gray_for_zero():
    values = np.array([[-2.0, 0.0, 2.0]])
    assert np.array_equal(signed_frequency_display(values), [[1, 128, 255]])
    assert np.array_equal(
        signed_frequency_display(np.zeros((2, 3))), np.full((2, 3), 128)
    )


def test_inputs_are_immutable_and_outputs_independent():
    image = np.arange(15, dtype=np.uint8).reshape(3, 5)
    original = image.copy()
    spectrum = dft2(image)
    spectrum_original = spectrum.copy()
    mask = ideal_low_pass_mask(image.shape, 1)
    mask_original = mask.copy()
    filtered = apply_centered_mask(spectrum, mask)
    filtered[0, 0] = 999
    assert np.array_equal(image, original)
    assert np.array_equal(spectrum, spectrum_original)
    assert np.array_equal(mask, mask_original)


@pytest.mark.parametrize(
    "shape,cutoff,exception",
    [
        ([3, 5], 1, TypeError),
        ((3,), 1, TypeError),
        ((True, 5), 1, TypeError),
        ((0, 5), 1, ValueError),
        ((1025, 2), 1, ValueError),
        ((3, 5), True, TypeError),
        ((3, 5), np.nan, ValueError),
        ((3, 5), -1, ValueError),
        ((3, 5), 10, ValueError),
    ],
)
def test_mask_validation(shape, cutoff, exception):
    with pytest.raises(exception):
        ideal_low_pass_mask(shape, cutoff)


@pytest.mark.parametrize(
    "mask,exception",
    [
        ([[1.0, 0.0]], TypeError),
        (np.ones((1, 2)), ValueError),
        (np.ones((2, 2), dtype=bool), TypeError),
        (np.array([[1.0, np.nan], [0.0, 1.0]]), ValueError),
        (np.array([[1.1, 0.0], [0.0, 1.0]]), ValueError),
    ],
)
def test_apply_mask_validation(mask, exception):
    with pytest.raises(exception):
        apply_centered_mask(np.ones((2, 2), dtype=np.complex128), mask)


def test_filter_mode_validation():
    with pytest.raises(ValueError):
        frequency_filter(np.zeros((2, 2), dtype=np.uint8), 0, mode="band-pass")


@pytest.mark.parametrize(
    "values,exception",
    [
        ([[0.0]], TypeError),
        (np.array([]), ValueError),
        (np.zeros((1, 1, 1)), ValueError),
        (np.array([[True]]), TypeError),
        (np.array([[np.inf]]), ValueError),
    ],
)
def test_signed_display_validation(values, exception):
    with pytest.raises(exception):
        signed_frequency_display(values)
