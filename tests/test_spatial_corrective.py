"""Corrective tests with expected values calculated independently by hand."""
import numpy as np
import pytest

from core.spatial_filters import (convolve2d, edge_detection, emboss,
    gaussian_blur, gaussian_kernel, mean_blur, median_filter, sharpen)

PUBLIC_IMAGE_OPERATIONS = [mean_blur, gaussian_blur, median_filter, sharpen, edge_detection, emboss]

@pytest.mark.parametrize("operation", PUBLIC_IMAGE_OPERATIONS)
@pytest.mark.parametrize("bad", [
    np.zeros((2,2), np.int16), np.zeros((2,2), np.float32),
    np.zeros((2,2), np.float64), np.zeros((2,2), bool),
    np.zeros((2,2,1), np.uint8), np.zeros((2,2,4), np.uint8),
    np.zeros((2,), np.uint8), np.zeros((1,1,1,1), np.uint8),
    np.zeros((0,2), np.uint8), "not an array",
])
def test_all_public_spatial_operations_reject_noncanonical_images(operation, bad):
    with pytest.raises((TypeError, ValueError)):
        operation(bad)

def test_valid_grayscale_rgb_and_input_preservation():
    gray=np.array([[1,2,3],[4,5,6]],np.uint8); rgb=np.dstack([gray,gray+10,gray+20])
    for operation in PUBLIC_IMAGE_OPERATIONS:
        for image in (gray,rgb):
            before=image.copy(); result=operation(image)
            assert result.dtype==np.uint8 and result.shape==image.shape
            assert np.array_equal(image,before) and not np.shares_memory(result,image)

def test_non_square_asymmetric_convolution_corner_edge_interior():
    image=np.array([[1,2,3],[4,5,6]],np.uint8)
    kernel=np.array([[1,2,0],[0,-1,3],[4,0,2]],float)
    # Flipped kernel [[2,0,4],[3,-1,0],[0,2,1]].
    # Hand sums: corner 12, top edge 17, bottom-middle edge 21.
    result=convolve2d(image,kernel)
    assert result[0,0]==12 and result[0,1]==17 and result[1,1]==21

def test_single_pixel_and_image_smaller_than_kernel_zero_padding():
    one=np.array([[9]],np.uint8)
    assert convolve2d(one,np.ones((3,3))).item()==9
    assert mean_blur(one).item()==1 and median_filter(one).item()==0
    small=np.array([[1,2],[3,4]],np.uint8)
    assert convolve2d(small,np.ones((5,5)))[0,0]==10

def test_constant_and_rgb_zero_padding_expected_values():
    constant=np.full((3,3),90,np.uint8)
    assert mean_blur(constant).tolist()==[[40,60,40],[60,90,60],[40,60,40]]
    rgb=np.array([[[9,18,27]]],np.uint8)
    assert mean_blur(rgb).tolist()==[[[1,2,3]]]

def test_gaussian_normalization_and_zero_padded_blur():
    kernel=gaussian_kernel(3,1.0)
    assert np.isclose(kernel.sum(),1.0) and np.allclose(kernel,kernel[::-1,::-1])
    assert gaussian_blur(np.array([[100]],np.uint8),3,1.0).item()==20

def test_sharpen_sobel_signed_intermediate_and_emboss():
    ramp=np.arange(1,10,dtype=np.uint8).reshape(3,3)
    assert sharpen(ramp)[1,1]==5
    rising=np.tile(np.array([0,0,255],np.uint8),(3,1)); falling=255-rising
    assert edge_detection(rising)[1,1]==255
    assert edge_detection(falling)[1,1]==255
    # Zero-sum emboss kernel: true convolution center is
    # sum of flipped kernel * ramp = -24, plus the 128 bias => 104.
    k=np.array([[-2,-1,0],[-1,0,1],[0,1,2]],float)[::-1,::-1]
    expected=int(np.floor(np.sum(k*ramp.astype(float))+128+0.5))
    assert expected==104
    assert emboss(ramp)[1,1]==104
    # Away from the zero-padded border a flat image has no relief, so even a
    # bright level maps to the 128 bias instead of saturating at 255.
    assert np.all(emboss(np.full((5,5),200,np.uint8))[1:-1,1:-1]==128)

def test_point_operations_already_enforce_canonical_contract():
    from core.point_operations import (adjust_brightness, adjust_contrast,
        binary_threshold, gamma_correction, negative, rgb_to_grayscale)
    bad=np.zeros((2,2),np.float64)
    calls=[lambda:adjust_brightness(bad,1),lambda:adjust_contrast(bad,1),
        lambda:negative(bad),lambda:rgb_to_grayscale(bad),
        lambda:gamma_correction(bad,1),lambda:binary_threshold(bad,127)]
    for call in calls:
        with pytest.raises(TypeError): call()
