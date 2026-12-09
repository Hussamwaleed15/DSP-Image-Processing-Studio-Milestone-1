# Fourier Fundamentals

## Academic scope and classification

Project 6 page 15 directly requires a two-dimensional Fourier transform, magnitude spectrum, filtering, and inverse transform. This guide covers the fundamentals: direct DFT, direct IDFT, separable 2D DFT/IDFT, spectrum display, and reconstruction. Ideal low/high-pass filtering is described in `FREQUENCY_DOMAIN_FILTERING.md`.

The course material's Z-transform background is **related foundation**, but it is not explicit DFT or FFT coverage. Complex exponentials, discrete Fourier sums, separability, spectrum centering, and logarithmic visualization are therefore labeled **REQUIRED ADDITIONAL KNOWLEDGE**. Repeated finite sums and linear-system ideas are **DERIVED FROM COURSE**. The official project specification, not a claim about lecture coverage, is the authority for this phase.

## Direct one-dimensional DFT and IDFT

For `N` samples:

`X[k] = sum(x[n] exp(-j 2 pi k n / N)), n=0..N-1`

`x[n] = (1/N) sum(X[k] exp(+j 2 pi k n / N)), k=0..N-1`

The implementation uses these sums directly. The forward transform has no normalization; the inverse applies `1/N`. Inputs may be finite real or complex one-dimensional numeric arrays. Outputs are independent `complex128` arrays. No coefficient is clipped or rounded.

Manual examples:

- `x=[1,0,0,0]` gives `X=[1,1,1,1]`.
- `x=[0,1,0,0]` gives `X=[1,-j,-1,j]`; the equal magnitudes and changing phase encode a shifted impulse.
- `x=[3,3,3,3]` gives `X=[12,0,0,0]`; only DC remains.
- `x=[1,-1,1,-1]` gives `X=[0,0,4,0]`; the alternating pattern is the highest discrete frequency for length four.

Each direct transform uses `N` output sums with `N` terms, so time is `O(N^2)` and output space is `O(N)`.

## Separable two-dimensional transform

For an `H x W` image:

`F[u,v] = sum_y sum_x f[y,x] exp(-j 2 pi (u y/H + v x/W))`.

The exponential product separates into a vertical factor and a horizontal factor. Therefore the implementation first transforms every row and then every column. The inverse performs direct IDFTs along both axes. For an `H x W` array, time is `O(H W^2 + W H^2)` and the working/output storage is `O(HW)`.

**Matrix form.** The 1D DFT of a length-N vector is the matrix product `X = W_N x`, with `W_N[k,n] = exp(-j 2 pi k n / N)` (built by `dft_matrix`). Transforming every row is `f @ W_W` and transforming every column is `W_H @ (...)`, so `dft2` computes `F = W_H f W_W`; the inverse uses `exp(+j 2 pi k n / N) / N`. This is the same direct DFT sum (no FFT butterflies or radix splitting); NumPy only executes the multiply-adds. `k*n` is reduced modulo N before forming the angle to keep large matrices accurate. `direct_dft`/`direct_idft` remain as the literal term-by-term reference, and a test checks that both forms agree.

For a 2D impulse whose only value is 1 at `(0,0)`, every frequency coefficient is `1+0j`. For a constant `2x3` image with value 5, `F[0,0]=30` and all other coefficients are zero within floating-point tolerance.

The image-facing forward transform is grayscale-first: it accepts a nonempty 2D `uint8` image only. The inverse accepts a finite 2D numeric spectrum. Both preserve inputs and return independent complex storage.

## Magnitude, phase, DC, and symmetry

- `|F[u,v]|` is magnitude: the strength of that frequency component.
- `angle(F[u,v])` is phase: spatial alignment information needed for reconstruction.
- `F[0,0]` is DC and equals the sum of the image samples under the chosen normalization.
- For a real input, `F[(-u) mod H, (-v) mod W]` is the complex conjugate of `F[u,v]`.

The display function computes `log(1+|F|)` so a large DC value does not hide smaller components. Centering moves coefficient `(0,0)` to `(floor(H/2), floor(W/2))` by explicit modular index mapping. Centering and logarithms are display preparation only; reconstruction always uses the original unmodified complex spectrum.

`ui/spectrum_view.py` receives a precomputed real 2D display array. Matplotlib only draws it; the view performs no DFT, centering, magnitude, or logarithmic calculation.

## Reconstruction and numerical tolerance

Direct IDFT of a DFT should recover the original samples. Floating-point complex exponentials can leave tiny residual imaginary parts such as `10^-14`. `idft2` preserves those values in a complex result. The separate `reconstruct_uint8` helper accepts a residual only when:

`max(|imaginary part|) <= tolerance * max(1, max(|real part|))`.

The default tolerance is `1e-9`. After this check, the real component is clipped to `[0,255]` and converted with nonnegative half-up rounding `floor(value+0.5)`. A material imaginary residual is rejected rather than silently discarded.

Manual reconstruction example: a non-square image `[[0,10,30],[90,170,255]]` is transformed to complex coefficients, inverted, checked for residual error, and returned exactly as the original `uint8` values.

## Educational size guard and limitations

The term-by-term 1D helpers reject lengths above 64. The matrix-form image/spectrum functions accept dimensions up to `1024x1024` (`MAX_IMAGE_DIMENSION`): a 512x512 low-pass filter (forward DFT, mask, inverse DFT) takes about 0.2 s and 1024x1024 about 1 s. Larger images should be reduced with Geometric → Scale first; the GUI says so in its error message.

Magnitude alone cannot reconstruct an image because phase is missing. Log magnitude is for display and is not a transform coefficient array. No FFT is used. In the GUI, RGB images are converted to grayscale (Y = 0.299R + 0.587G + 0.114B) before frequency processing.

## Oral-exam explanation

**English:** The DFT expresses a finite signal as complex sinusoidal components. Magnitude says how strong each component is, while phase says how it is aligned. A 2D image is transformed by applying the direct 1D definition across rows and columns. IDFT reverses the process when the complete unmodified complex spectrum is preserved.

**بالمصري:** الـDFT بيفك الإشارة لمكوّنات ترددية مركبة. الـmagnitude بيقول قوة كل تردد، والـphase بيحفظ مكان ومحاذاة التفاصيل. للصورة بنطبق التعريف المباشر على الصفوف وبعدها الأعمدة. الـIDFT بيرجع الصورة لما نحتفظ بالطيف المركب كامل من غير تعديل.

## Likely questions

1. **Why complex numbers?** They store sinusoidal magnitude and phase together.
2. **Why is DC the sample sum?** At zero frequency every exponential equals one.
3. **Why rows then columns?** The 2D exponential is the product of independent horizontal and vertical factors.
4. **Why no FFT?** This phase requires a transparent educational implementation of the direct definition.
5. **Why use log magnitude?** Frequency magnitudes often span a large dynamic range.
6. **Why center the display?** It places low frequencies near the visual center; it does not change the underlying information.
7. **Why preserve complex output?** Discarding phase or imaginary components destroys information required for exact inversion.
8. **Why a tolerance?** Floating-point approximations of complex exponentials leave tiny numerical residuals.
9. **Why limit image size?** The direct separable algorithm remains polynomially expensive and is unsuitable for normal large images.
10. **Are filters included?** Yes: ideal low-pass and high-pass masks, described in `FREQUENCY_DOMAIN_FILTERING.md`.
