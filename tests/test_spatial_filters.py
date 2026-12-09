import numpy as np
import pytest
from core.spatial_filters import (convolve2d, mean_blur, gaussian_kernel, gaussian_blur,
                                  median_filter, sharpen, edge_detection, emboss)
from core.image_manager import ImageStateManager, save_image

def test_asymmetric_true_convolution_zero_padding():
    image=np.array([[1,2,3]],dtype=np.uint8)
    kernel=np.array([[1,2,3]],dtype=float)
    # Zero padding gives neighborhoods [0,1,2], [1,2,3], [2,3,0].
    assert convolve2d(image,kernel).tolist()==[[4,10,12]]

def test_fractional_negative_and_clipping():
    assert convolve2d(np.array([[10]],np.uint8),np.array([[-2]],float)).tolist()==[[0]]
    assert convolve2d(np.array([[10]],np.uint8),np.array([[.55]],float)).tolist()==[[6]]
    assert convolve2d(np.array([[250]],np.uint8),np.array([[2]],float)).tolist()==[[255]]

def test_mean_constant_impulse_and_rgb():
    constant=np.full((3,4),50,dtype=np.uint8)
    assert mean_blur(constant)[1,1]==50 and mean_blur(constant)[0,0]==22
    impulse=np.zeros((3,3),np.uint8); impulse[1,1]=255
    # Every 3x3 neighborhood contains the impulse exactly once.
    assert mean_blur(impulse).tolist()==[[28,28,28],[28,28,28],[28,28,28]]
    rgb=np.zeros((1,3,3),np.uint8); rgb[0,1]=[255,0,100]
    assert mean_blur(rgb).shape==(1,3,3)

def test_gaussian_kernel_and_blur():
    k=gaussian_kernel(3,1.0)
    assert np.allclose(k,k[::-1,::-1]) and np.isclose(k.sum(),1)
    constant=np.full((4,5),80,np.uint8); blurred=gaussian_blur(constant)
    assert blurred[1,2]==80 and blurred[0,0]<80
    impulse=np.zeros((3,3),np.uint8); impulse[1,1]=255
    out=gaussian_blur(impulse,3,1.0)
    assert out[1,1]>out[0,0] and out[1,1]>0

def test_median_noise_border_and_rgb_independence():
    image=np.array([[0,0,0],[0,255,0],[0,0,0]],np.uint8)
    assert median_filter(image).tolist()==[[0,0,0],[0,0,0],[0,0,0]]
    rgb=np.zeros((3,3,3),np.uint8); rgb[1,1]=[255,10,128]
    out=median_filter(rgb)
    assert np.array_equal(out,np.zeros_like(rgb))

def test_sharpen_and_emboss_manual_center():
    ramp=np.array([[10,20,30],[40,50,60],[70,80,90]],np.uint8)
    # sharpen center = 5*50-20-40-60-80 = 50
    assert sharpen(ramp)[1,1]==50
    flat=np.full((3,3),100,np.uint8)
    # The emboss kernel sums to zero, so a flat region maps to the 128 bias.
    assert emboss(flat)[1,1]==128
    # emboss kernel is asymmetric; a horizontal ramp has a nonzero orientation response.
    assert emboss(ramp)[1,1] != 128

def test_edges_constant_and_step_polarity():
    constant_edges=edge_detection(np.full((4,4),50,np.uint8))
    assert np.array_equal(constant_edges[1:3,1:3],np.zeros((2,2),np.uint8))
    assert constant_edges[0,0]==212 and constant_edges[0,1]==200
    step=np.zeros((5,5),np.uint8); step[:,3:]=255
    out=edge_detection(step)
    assert out[:,2].max()>0
    assert out.shape==step.shape

def test_non_square_single_pixel_and_rgb_edges():
    one=np.array([[7]],np.uint8)
    assert mean_blur(one).item()==1 and median_filter(one).item()==0
    rgb=np.zeros((2,4,3),np.uint8); rgb[:,2:]=[255,100,20]
    assert edge_detection(rgb).shape==rgb.shape

def test_immutability_and_state_chaining(tmp_path):
    image=np.arange(9,dtype=np.uint8).reshape(3,3); before=image.copy()
    result=mean_blur(image)
    assert np.array_equal(image,before) and not np.shares_memory(image,result)
    path=tmp_path/'s.png'; save_image(image,path); manager=ImageStateManager(); manager.load(path)
    manager.apply_result(mean_blur(manager.current)); manager.apply_result(sharpen(manager.current))
    assert manager.history_length==2

@pytest.mark.parametrize('bad', [np.zeros((2,),np.uint8),np.zeros((2,2),float),np.zeros((2,2,4),np.uint8)])
def test_invalid_images(bad):
    with pytest.raises((TypeError,ValueError)): mean_blur(bad)

@pytest.mark.parametrize('kernel', [np.ones((2,2)),np.ones((0,3)),np.array([[np.nan]]),np.array([[1+2j]]),np.array([[True]])])
def test_invalid_kernels(kernel):
    with pytest.raises((TypeError,ValueError)): convolve2d(np.zeros((2,2),np.uint8),kernel)

def test_invalid_divisor_and_parameters():
    with pytest.raises(ValueError): convolve2d(np.zeros((2,2),np.uint8),np.ones((1,1)),divisor=0)
    with pytest.raises(ValueError): mean_blur(np.zeros((2,2),np.uint8),2)
    with pytest.raises(ValueError): mean_blur(np.zeros((2,2),np.uint8),17)
    with pytest.raises(ValueError): gaussian_blur(np.zeros((2,2),np.uint8),3,0)
    with pytest.raises(TypeError): mean_blur(np.zeros((2,2),np.uint8),True)
