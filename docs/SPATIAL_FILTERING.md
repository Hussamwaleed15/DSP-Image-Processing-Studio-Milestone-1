# Spatial Filtering Guide

## Shared engine

`convolve2d(image, kernel, divisor=1.0)` implements true two-dimensional convolution: the kernel is flipped vertically and horizontally before multiplication. It uses `float64` accumulation, independent RGB channels, and the approved zero-padding rule: every coordinate outside the image contributes zero. No `numpy.pad`, convolution, median, or filtering helper is used.

**Vectorised evaluation.** Instead of looping over every pixel in Python, the engine loops over the kernel taps. For each tap `(j, i)` it multiplies the whole zero-padded image, shifted by that offset, by the tap weight and adds it to the result. A 3×3 kernel is therefore 9 array multiply-adds, whatever the image size. The arithmetic is exactly the convolution sum, only the order of the loops changed, so the results are identical to a per-pixel loop (verified against the original pixel-loop implementation).

For a 1×3 image `[1,2,3]` and kernel `[1,2,3]`, the flipped kernel is `[3,2,1]`. At the left edge zero padding gives `[0,1,2]`, so the result is `0*3+1*2+2*1=4`. The interior gives 10, and the right edge `[2,3,0]` gives 12.

Zero padding and reflection are different policies. Zero padding treats the exterior as black; it can darken blur borders and creates an image-to-zero transition for sharpening/Sobel. Reflection repeats or mirrors image samples and usually preserves constant borders. Zero padding is used here because `PHASE_0_SUPERVISOR_FINDINGS.md` explicitly approved it; Phase 4 may not silently replace that decision.

For an H×W image and k×k kernel, direct convolution is O(HWk²); RGB multiplies the channel work by three.

**Separable kernels.** The box (mean) and Gaussian kernels are outer products of two 1D kernels: `G(x,y)=g(x)·g(y)`. Convolving every row with `g` and then every column with `g` gives the same result as the 2D kernel at O(HW·2k) instead of O(HWk²), e.g. 18 instead of 81 operations per pixel for 9×9. `gaussian_kernel_1d` builds `g`; `gaussian_kernel` still returns the full 2D kernel for display and explanation.

## Operations

### Mean blur

Official Project 6 example (PDF pp14–15), **DERIVED FROM COURSE** from moving-average/amplitude material (Lecture 2 pp11–13), with the 2-D neighborhood and padding rule as additional image knowledge. A size k (odd, 1–15) uses every weight `1/k²`. A 3×3 constant image of 90 produces 90 at its center, 60 at an edge, and 40 at a corner because outside samples are zero.

### Gaussian blur

Official example, **REQUIRED ADDITIONAL KNOWLEDGE** for the Gaussian formula and sigma. For radius coordinates `(x,y)`, `G=exp(-(x²+y²)/(2σ²))`; the finite kernel is normalized by its sum. Size is odd 1–15 and sigma is positive finite. Normalization preserves a constant intensity only where the complete kernel overlaps the image. With zero padding, an edge or corner has missing image samples replaced by zeros, so the supported weights sum to less than one and the result darkens. Complexity is O(HWk²).

For a normalized 3×3 Gaussian with `sigma=1`, the approximate weights are:

```text
[0.075114  0.123841  0.075114]
[0.123841  0.204180  0.123841]
[0.075114  0.123841  0.075114]
```

For a constant image of intensity 100, a fully supported interior neighborhood uses all weights and gives `100 × 1 = 100`. At a non-corner top edge, only the center and lower two kernel rows overlap, whose weights sum to approximately `0.725931`; the response is `72.5931`, half-up rounded to 73. At a top-left corner, the four supported weights sum to approximately `0.526976`; the response is `52.6976`, half-up rounded to 53. These are padding effects, not failures of kernel normalization.

### Median filter

Official example, **REQUIRED ADDITIONAL KNOWLEDGE** for order statistics. Collect each odd k×k neighborhood, sort values with Python `sorted`, choose the middle item, and process RGB channels independently. A 3×3 salt impulse 255 in zeros becomes 0. Complexity is O(HWk² log(k²)).

### Sharpening

Official example, **REQUIRED ADDITIONAL KNOWLEDGE** for the selected Laplacian-style kernel:

```text
[ 0 -1  0 ]
[-1  5 -1 ]
[ 0 -1  0 ]
```

At a center value 50 with neighbors 20,40,60,80, the response is `5(50)-20-40-60-80=50`. Negative and >255 responses are retained in float64 until final clipping.

### Edge detection

Official example, **REQUIRED ADDITIONAL KNOWLEDGE** for Sobel kernels and magnitude. The explicit kernels are `Gx=[[-1,0,1],[-2,0,2],[-1,0,1]]` and `Gy=[[-1,-2,-1],[0,0,0],[1,2,1]]`; true convolution flips each kernel, signed responses are calculated independently, then displayed as Euclidean magnitude `sqrt(Gx²+Gy²)`. A fully supported constant-intensity interior neighborhood has `Gx=0` and `Gy=0` because the positive and negative weights cancel. Zero padding changes that conclusion at the image boundary: the transition from a nonzero constant image to exterior zeros can create a padding-induced response even though the image itself has no internal edge. Complexity is two O(HW·9) passes.

For a constant 3×3 image of intensity 100, the center neighborhood gives `Gx=0`, `Gy=0`, and magnitude 0. At the top-middle pixel, the flipped horizontal kernel still cancels, so `Gx=0`, while the missing top row is zero and the supported lower row gives `Gy=-400`; the magnitude is `sqrt(0²+(-400)²)=400`, displayed as 255 after clipping. At the top-left corner, the signed responses are `Gx=-300` and `Gy=-300`; the magnitude is `sqrt(300²+300²)=424.264...`, displayed as 255. The signs encode direction and reverse when edge polarity reverses; the magnitude discards polarity. These border responses must be described as padding-induced unless a real image transition also occurs there.

### Emboss

Official example, **REQUIRED ADDITIONAL KNOWLEDGE**. The intentionally asymmetric, zero-sum kernel is:

```text
[-2 -1  0]
[-1  0  1]
[ 0  1  2]
```

True convolution makes orientation visible. A bias of 128 is added before clipping. Because the kernel sums to zero, flat regions give a response of 0 and display as mid-gray 128, while edges appear raised (brighter) or sunken (darker). An earlier version used a centre weight of 1 (sum 1), which added the original intensity to the bias and saturated every pixel brighter than 127 to white. RGB channels are independent.

## Validation and limitations

Kernels must be finite real non-boolean 2-D arrays with positive odd dimensions. Divisors are finite and nonzero; sizes are odd integers 1–15; sigma is positive finite. Every public image operation validates canonical nonempty `uint8` grayscale `(H,W)` or RGB `(H,W,3)` input before processing. Internal signed/fractional calculations legitimately use `float64`; only final public image results are clipped and half-up rounded to canonical `uint8` copies. The median filter sorts the k² shifted copies of each image strip along one axis and takes the middle element; large images are processed in strips to bound memory.

## Oral questions (English / Egyptian Arabic)

1. **Convolution or correlation?** Convolution flips both kernel axes. **بالمصري:** بنقلب الـkernel في الاتجاهين قبل الضرب.
2. **Why asymmetric tests?** Symmetric blur kernels cannot reveal a missing flip. **بالمصري:** الـkernel غير المتماثل يبين لو القلب اتعمل صح.
3. **Why zero padding?** It is the explicit approved Phase 0 baseline and makes outside samples deterministic zeros. **بالمصري:** ده القرار المعتمد من المرحلة صفر، وأي نقطة بره الصورة قيمتها صفر.
4. **What happens at borders?** Blurs can darken and high-pass filters see a transition to zero. **بالمصري:** الـblur ممكن يغمّق الحواف، وفلتر الـedge بيشوف انتقال للصفر بره الصورة.
5. **Why float64?** Kernels may be negative, fractional, or exceed 255. **بالمصري:** عشان مانعملش overflow أثناء التجميع.
6. **Why normalize Gaussian?** Its weights sum to one, so a fully supported constant neighborhood is preserved; zero-padded edges and corners can still darken because some weights multiply exterior zeros. **بالمصري:** مجموع الأوزان واحد في جوه الصورة، لكن عند الحافة جزء من الأوزان بيضرب في أصفار الـpadding فالقيمة ممكن تقل.
7. **What does sigma control?** Spread of Gaussian weights. **بالمصري:** سيجما بتحدد انتشار التمويه.
8. **Why median for impulse noise?** Sorting ignores an isolated extreme better than averaging. **بالمصري:** الوسيط بيشيل النقطة الشاذة بدل ما المتوسط يتسحب ناحيتها.
9. **Why no `numpy.median`?** The assignment requires the operation from scratch; the window values are gathered explicitly, sorted, and the middle one is taken. **بالمصري:** ممنوع دالة جاهزة تنفذ المطلوب.
10. **Why Sobel magnitude?** It combines horizontal and vertical signed responses. **بالمصري:** بنجمع تأثير الاتجاهين في قيمة واحدة.
11. **What happens to edge polarity?** Magnitude is nonnegative, so opposite polarity has the same strength. **بالمصري:** الاتجاه يغير الإشارة لكن الـmagnitude يفضل موجب.
12. **Why emboss bias 128?** It centers signed relief responses for display. **بالمصري:** بنضيف 128 عشان القيم السالبة تظهر حوالين الرمادي.
13. **Does RGB become grayscale?** No; channels are filtered independently. **بالمصري:** كل لون بيتعالج لوحده.
14. **What is the complexity?** Direct k×k filtering costs O(HWk²) per channel; separable kernels (mean, Gaussian) cost O(HW·2k). **بالمصري:** كل بكسل بيشوف كل عناصر الـkernel.
15. **Why clip only at the end?** Early clipping destroys negative/high-pass information. **بالمصري:** القص بدري يضيع تفاصيل الـedges.
16. **Does a constant image always give zero Sobel output?** Only a fully supported constant neighborhood does. Zero padding can create an artificial image-to-zero transition at borders. **بالمصري:** جوه الصورة الثابتة الناتج صفر، لكن عند الحدود الانتقال للصفر بره الصورة ممكن يعمل edge سببه الـpadding.
