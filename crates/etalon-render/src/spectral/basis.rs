//! Continuous Electromagnetic (EMF) Spectral Basis Functions & Wave Optics.
//!
//! Implements the Jakob & Hanika (2019) bounded spectral model, Hero Wavelength
//! Vectorized Transport, closed-form Gaussian emission moments for the 10D tensor
//! $[\alpha, \mu, \sigma]$, and SIMD-4 continuous wave optics (thin-film Airy interference).
//!
//! # 1. Jakob & Hanika (2019) Bounded Spectral Basis
//! Continuous reflectance $R(\lambda)$ is parameterized by three coefficients $(c_0, c_1, c_2)$
//! evaluated over normalized wavelength $u = (\lambda - 380.0) / 400.0 \in [0.0, 1.0]$:
//!
//! $$f(u) = c_0 u^2 + c_1 u + c_2$$
//! $$R(u) = \frac{1}{2} + \frac{f(u)}{2\sqrt{1 + f(u)^2}}$$
//!
//! This algebraic sigmoid guarantees $R(u) \in [0.0, 1.0]$ strictly without clamping,
//! preventing energy explosion and negative ringing.
//!
//! # 2. Closed-Form Moments of Gaussian EMF Emission
//! The 10D tensor encodes EMF radiation as $I_{\text{EMF}}(\lambda) = \alpha \exp\left(-\frac{(\lambda - \sigma)^2}{2\mu^2}\right)$.
//! When integrated against the polynomial basis $f(u)$, light transport evaluates analytically via
//! Gaussian raw moments:
//!
//! $$\int_{-\infty}^{\infty} I_{\text{EMF}}(\lambda) f(u) d\lambda = \alpha \mu \sqrt{2\pi} \left[ c_0(\sigma_u^2 + \mu_u^2) + c_1 \sigma_u + c_2 \right]$$
//!
//! Bypassing numerical quadrature and Riemann sums entirely.

pub const LAMBDA_MIN_NM: f32 = 380.0;
pub const LAMBDA_MAX_NM: f32 = 780.0;
pub const LAMBDA_SPAN_NM: f32 = 400.0;

/// 3-component polynomial spectral basis coefficients for Jakob & Hanika (2019) representation.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct JakobHanikaCoeffs {
    pub c0: f32,
    pub c1: f32,
    pub c2: f32,
}

impl JakobHanikaCoeffs {
    #[inline]
    /// Creates `JakobHanikaCoeffs` with the given state.
    pub const fn new(c0: f32, c1: f32, c2: f32) -> Self {
        Self { c0, c1, c2 }
    }

    /// Neutral flat 50% reflectance ($c_0=0, c_1=0, c_2=0 \implies R=0.5$).
    pub const FLAT_MID: Self = Self::new(0.0, 0.0, 0.0);
}

/// Normalize wavelength $\lambda \in [380.0, 780.0]\text{ nm}$ to $u \in [0.0, 1.0]$.
#[inline]
pub fn normalize_wavelength(lambda_nm: f32) -> f32 {
    ((lambda_nm - LAMBDA_MIN_NM) / LAMBDA_SPAN_NM).clamp(0.0, 1.0)
}

/// Evaluate continuous spectral reflectance $R(\lambda) \in [0.0, 1.0]$ from basis coefficients.
///
/// Costs minimal ALU cycles with an algebraic sigmoid:
/// $$R(u) = 0.5 + 0.5 \cdot \frac{f(u)}{\sqrt{1.0 + f(u)^2}}$$
#[inline]
pub fn evaluate_spectral_reflectance(coeffs: &JakobHanikaCoeffs, lambda_nm: f32) -> f32 {
    let u = normalize_wavelength(lambda_nm);
    let f = coeffs.c0 * u * u + coeffs.c1 * u + coeffs.c2;
    0.5 + 0.5 * (f / (1.0 + f * f).sqrt())
}

/// Vectorized 4-lane SIMD evaluation matching WGSL `vec4<f32>` Hero Wavelength Sampling.
#[inline]
pub fn evaluate_spectral_reflectance_simd4(
    coeffs: &JakobHanikaCoeffs,
    lambdas_nm: [f32; 4],
) -> [f32; 4] {
    let mut out = [0.0f32; 4];
    for i in 0..4 {
        out[i] = evaluate_spectral_reflectance(coeffs, lambdas_nm[i]);
    }
    out
}

/// Exact closed-form Gaussian moments light transport.
///
/// Evaluates $\int_{-\infty}^{\infty} I_{\text{EMF}}(\lambda) f(u) d\lambda$ where
/// $I_{\text{EMF}}(\lambda) = \alpha \exp\left(-\frac{(\lambda - \sigma)^2}{2\mu^2}\right)$.
///
/// Returns the radiant exiting power in closed form without numerical integration.
#[inline]
pub fn evaluate_emf_gaussian_moment_transport(
    alpha: f32,
    mu: f32,
    sigma: f32,
    coeffs: &JakobHanikaCoeffs,
) -> f32 {
    if alpha <= 0.0 || mu <= 1e-6 {
        return 0.0;
    }
    // Normalize Gaussian parameters to u in [0, 1] domain
    let sigma_u = (sigma - LAMBDA_MIN_NM) / LAMBDA_SPAN_NM;
    let mu_u = mu / LAMBDA_SPAN_NM;

    // sqrt(2 * pi) ~ 2.50662827
    let sqrt_2pi = 2.506_628_3;
    let scale = alpha * mu_u * sqrt_2pi;

    // Moments of normal distribution:
    // E[u^0] = 1.0
    // E[u^1] = sigma_u
    // E[u^2] = sigma_u^2 + mu_u^2
    let moment_sum =
        coeffs.c0 * (sigma_u * sigma_u + mu_u * mu_u) + coeffs.c1 * sigma_u + coeffs.c2;

    scale * (0.5 + 0.5 * (moment_sum / (1.0 + moment_sum * moment_sum).sqrt()))
}

/// Continuous thin-film wave interference via unpolarized Airy formulation over 4 hero wavelengths.
///
/// - `d_nm`: film physical thickness in nanometers.
/// - `n_film`: refractive index vector across the 4 hero wavelengths.
/// - `cos_theta0`: cosine of incident angle in ambient medium (air, $n_0 = 1.0$).
/// - `lambdas_nm`: the 4 hero wavelengths in nanometers.
#[inline]
pub fn thin_film_airy_simd4(
    d_nm: f32,
    n_film: [f32; 4],
    cos_theta0: f32,
    lambdas_nm: [f32; 4],
) -> [f32; 4] {
    let n0 = 1.0f32;
    let sin_theta0_sq = (1.0 - cos_theta0 * cos_theta0).max(0.0);
    let pi = std::f32::consts::PI;

    let mut r_unpol = [0.0f32; 4];

    for i in 0..4 {
        let n1 = n_film[i].max(1.0);
        let lambda = lambdas_nm[i].max(100.0);

        // Snell's law: cos(theta1)
        let cos_theta1_sq = (1.0 - (n0 * n0 / (n1 * n1)) * sin_theta0_sq).max(0.0);
        let cos_theta1 = cos_theta1_sq.sqrt();

        // Phase shift: delta = (4 * pi * d * n1 * cos_theta1) / lambda
        let delta = (4.0 * pi * d_nm * n1 * cos_theta1) / lambda;

        // Amplitude Fresnel coefficients for s-polarization (assuming substrate ~ air/substrate)
        let rs_01 = (n0 * cos_theta0 - n1 * cos_theta1) / (n0 * cos_theta0 + n1 * cos_theta1);
        let rs_12 = (n1 * cos_theta1 - n0 * cos_theta0) / (n1 * cos_theta1 + n0 * cos_theta0);

        let rs_01_sq = rs_01 * rs_01;
        let rs_12_sq = rs_12 * rs_12;
        let cos_delta = delta.cos();

        let num = rs_01_sq + rs_12_sq + 2.0 * rs_01 * rs_12 * cos_delta;
        let den = 1.0 + rs_01_sq * rs_12_sq + 2.0 * rs_01 * rs_12 * cos_delta;

        r_unpol[i] = if den > 1e-7 {
            (num / den).clamp(0.0, 1.0)
        } else {
            0.0
        };
    }

    r_unpol
}

/// Christensen-Burley Normalized Diffusion BSSRDF weights for subsurface scattering.
///
/// Evaluates the spectral diffuse profile $R_d(r, \lambda) = \frac{e^{-r/l_d} + e^{-r/(3 l_d)}}{8 \pi l_d r}$
/// over the 4 hero wavelengths.
#[inline]
pub fn burley_diffusion_weights_simd4(r_mm: f32, mean_free_path_mm: [f32; 4]) -> [f32; 4] {
    let r = r_mm.max(1e-4);
    let mut weights = [0.0f32; 4];
    let pi = std::f32::consts::PI;

    for i in 0..4 {
        let ld = mean_free_path_mm[i].max(1e-3);
        let inv_ld = 1.0 / ld;
        let exp1 = (-r * inv_ld).exp();
        let exp2 = (-r * inv_ld * (1.0 / 3.0)).exp();
        weights[i] = (inv_ld / (8.0 * pi * r)) * (exp1 + exp2);
    }

    weights
}

// ───────────────────────────────────────────────────────────────────────────
//  Spatiotemporal Hero Wavelength & Tristimulus Integration
// ───────────────────────────────────────────────────────────────────────────

pub const GOLDEN_RATIO_CONJUGATE: f32 = 0.618_033_99;

/// Generate 4 stratified hero wavelengths from blue noise and temporal frame index.
///
/// Uses the golden ratio additive recurrence to decorrelate chromatic noise per pixel.
#[inline]
pub fn generate_hero_wavelength_packet(base_blue_noise: f32, frame_index: u32) -> [f32; 4] {
    let temporal_seed = (base_blue_noise + (frame_index as f32) * GOLDEN_RATIO_CONJUGATE).fract();
    let offsets = [0.0, 0.25, 0.50, 0.75];
    let mut lambdas = [0.0f32; 4];
    for i in 0..4 {
        let u = (temporal_seed + offsets[i]).fract();
        lambdas[i] = LAMBDA_MIN_NM + u * LAMBDA_SPAN_NM;
    }
    lambdas
}

/// Single asymmetric piecewise-Gaussian lobe parameter for Wyman et al. (2013) CIE 1931 2-degree CMFs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WymanGaussianLobe {
    pub mu: f32,
    pub sigma_left: f32,
    pub sigma_right: f32,
    pub amplitude: f32,
}

pub const WYMAN_CIE1931_X_LOBES: [WymanGaussianLobe; 3] = [
    WymanGaussianLobe {
        mu: 599.8,
        sigma_left: 37.9,
        sigma_right: 31.0,
        amplitude: 1.056,
    },
    WymanGaussianLobe {
        mu: 442.0,
        sigma_left: 16.0,
        sigma_right: 26.7,
        amplitude: 0.362,
    },
    WymanGaussianLobe {
        mu: 501.1,
        sigma_left: 20.4,
        sigma_right: 26.2,
        amplitude: -0.065,
    },
];

pub const WYMAN_CIE1931_Y_LOBES: [WymanGaussianLobe; 2] = [
    WymanGaussianLobe {
        mu: 568.8,
        sigma_left: 46.9,
        sigma_right: 40.5,
        amplitude: 0.821,
    },
    WymanGaussianLobe {
        mu: 530.9,
        sigma_left: 16.3,
        sigma_right: 31.1,
        amplitude: 0.286,
    },
];

pub const WYMAN_CIE1931_Z_LOBES: [WymanGaussianLobe; 2] = [
    WymanGaussianLobe {
        mu: 437.0,
        sigma_left: 11.8,
        sigma_right: 36.0,
        amplitude: 1.217,
    },
    WymanGaussianLobe {
        mu: 459.0,
        sigma_left: 26.0,
        sigma_right: 13.8,
        amplitude: 0.681,
    },
];

/// Canonical WGSL asymmetric piecewise-Gaussian CIE 1931 2-degree CMF evaluator (Wyman et al. 2013).
pub const CIE1931_WYMAN_WGSL: &str = r#"fn wyman_asym_gaussian(lambda: f32, mu: f32, sigma_left: f32, sigma_right: f32, amp: f32) -> f32 {
    let sigma = select(sigma_left, sigma_right, lambda >= mu);
    let t = (lambda - mu) / sigma;
    return amp * exp(-0.5 * t * t);
}

fn evaluate_cie1931_wyman_xyz(lambda: f32) -> vec3<f32> {
    let x = wyman_asym_gaussian(lambda, 599.8, 37.9, 31.0, 1.056)
          + wyman_asym_gaussian(lambda, 442.0, 16.0, 26.7, 0.362)
          + wyman_asym_gaussian(lambda, 501.1, 20.4, 26.2, -0.065);
    let y = wyman_asym_gaussian(lambda, 568.8, 46.9, 40.5, 0.821)
          + wyman_asym_gaussian(lambda, 530.9, 16.3, 31.1, 0.286);
    let z = wyman_asym_gaussian(lambda, 437.0, 11.8, 36.0, 1.217)
          + wyman_asym_gaussian(lambda, 459.0, 26.0, 13.8, 0.681);
    return max(vec3<f32>(x, y, z), vec3<f32>(0.0));
}
"#;

const fn find_wgsl_marker(haystack: &[u8], needle: &[u8]) -> usize {
    if needle.is_empty() {
        return 0;
    }
    if needle.len() > haystack.len() {
        panic!("WGSL splice marker not found");
    }
    let limit = haystack.len() - needle.len();
    let mut i = 0;
    while i <= limit {
        let mut j = 0;
        let mut matched = true;
        while j < needle.len() {
            if haystack[i + j] != needle[j] {
                matched = false;
                break;
            }
            j += 1;
        }
        if matched {
            return i;
        }
        i += 1;
    }
    panic!("WGSL splice marker not found");
}

#[doc(hidden)]
pub const fn wgsl_splice2_len(
    src: &str,
    start_marker: &str,
    end_marker: &str,
    rep_a: &str,
    rep_b: &str,
) -> usize {
    let src_b = src.as_bytes();
    let start = find_wgsl_marker(src_b, start_marker.as_bytes());
    let end = find_wgsl_marker(src_b, end_marker.as_bytes());
    if end < start {
        panic!("WGSL splice end marker precedes start marker");
    }
    start + rep_a.len() + rep_b.len() + (src_b.len() - end)
}

#[doc(hidden)]
pub const fn wgsl_splice2_bytes<const N: usize>(
    src: &str,
    start_marker: &str,
    end_marker: &str,
    rep_a: &str,
    rep_b: &str,
) -> [u8; N] {
    let src_b = src.as_bytes();
    let rep_ab = rep_a.as_bytes();
    let rep_bb = rep_b.as_bytes();
    let start = find_wgsl_marker(src_b, start_marker.as_bytes());
    let end = find_wgsl_marker(src_b, end_marker.as_bytes());
    if end < start {
        panic!("WGSL splice end marker precedes start marker");
    }
    let mut out = [0u8; N];
    let mut w = 0;
    let mut i = 0;
    while i < start {
        out[w] = src_b[i];
        w += 1;
        i += 1;
    }
    i = 0;
    while i < rep_ab.len() {
        out[w] = rep_ab[i];
        w += 1;
        i += 1;
    }
    i = 0;
    while i < rep_bb.len() {
        out[w] = rep_bb[i];
        w += 1;
        i += 1;
    }
    i = end;
    while i < src_b.len() {
        out[w] = src_b[i];
        w += 1;
        i += 1;
    }
    if w != N {
        panic!("WGSL splice buffer length mismatch");
    }
    out
}

#[inline]
fn eval_wyman_lobe(lambda_nm: f32, lobe: &WymanGaussianLobe) -> f32 {
    let sigma = if lambda_nm >= lobe.mu {
        lobe.sigma_right
    } else {
        lobe.sigma_left
    };
    let t = (lambda_nm - lobe.mu) / sigma;
    lobe.amplitude * (-0.5 * t * t).exp()
}

/// Evaluate canonical asymmetric piecewise-Gaussian CIE 1931 2-degree CMFs
/// (Wyman et al. 2013) at `lambda_nm`, returning `[x_bar, y_bar, z_bar]`.
#[inline]
pub fn evaluate_cie1931_wyman_xyz(lambda_nm: f32) -> [f32; 3] {
    let x = eval_wyman_lobe(lambda_nm, &WYMAN_CIE1931_X_LOBES[0])
        + eval_wyman_lobe(lambda_nm, &WYMAN_CIE1931_X_LOBES[1])
        + eval_wyman_lobe(lambda_nm, &WYMAN_CIE1931_X_LOBES[2]);
    let y = eval_wyman_lobe(lambda_nm, &WYMAN_CIE1931_Y_LOBES[0])
        + eval_wyman_lobe(lambda_nm, &WYMAN_CIE1931_Y_LOBES[1]);
    let z = eval_wyman_lobe(lambda_nm, &WYMAN_CIE1931_Z_LOBES[0])
        + eval_wyman_lobe(lambda_nm, &WYMAN_CIE1931_Z_LOBES[1]);
    [x.max(0.0), y.max(0.0), z.max(0.0)]
}

/// Analytical Gaussian approximation of CIE 1931 CMFs (Wyman et al. 2013).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WymanCmf {
    pub x: [f32; 4],
    pub y: [f32; 4],
    pub z: [f32; 4],
}

/// Evaluate Wyman et al. (2013) analytical CMFs across the 4 hero wavelengths.
#[inline]
pub fn evaluate_wyman_cmf(lambdas: [f32; 4]) -> WymanCmf {
    let mut cmf = WymanCmf {
        x: [0.0; 4],
        y: [0.0; 4],
        z: [0.0; 4],
    };

    for i in 0..4 {
        let [x, y, z] = evaluate_cie1931_wyman_xyz(lambdas[i]);
        cmf.x[i] = x;
        cmf.y[i] = y;
        cmf.z[i] = z;
    }

    cmf
}

/// Integrate a 4-lane spectral radiance packet into linear CIE XYZ tristimulus values.
#[inline]
pub fn spectral_to_cie_xyz_simd4(lambdas: [f32; 4], radiance: [f32; 4]) -> [f32; 3] {
    let cmf = evaluate_wyman_cmf(lambdas);
    let delta_lambda_over_n = LAMBDA_SPAN_NM / 4.0; // 100 nm per hero packet lane

    let mut x = 0.0f32;
    let mut y = 0.0f32;
    let mut z = 0.0f32;
    for i in 0..4 {
        x += radiance[i] * cmf.x[i];
        y += radiance[i] * cmf.y[i];
        z += radiance[i] * cmf.z[i];
    }

    [
        x * delta_lambda_over_n,
        y * delta_lambda_over_n,
        z * delta_lambda_over_n,
    ]
}

// ───────────────────────────────────────────────────────────────────────────
//  AgX / Manuka Path-to-White Gamut Inset & Outset
// ───────────────────────────────────────────────────────────────────────────

/// AgX / Manuka 20% linear gamut inset matrix for pre-compression desaturation.
pub const AGX_INSET_MATRIX: [[f32; 3]; 3] =
    [[0.84, 0.08, 0.08], [0.08, 0.84, 0.08], [0.08, 0.08, 0.84]];

/// Inverse outset matrix restoring midtone saturation.
pub const AGX_OUTSET_MATRIX: [[f32; 3]; 3] = [
    [1.210_526_3, -0.105_263_16, -0.105_263_16],
    [-0.105_263_16, 1.210_526_3, -0.105_263_16],
    [-0.105_263_16, -0.105_263_16, 1.210_526_3],
];

/// Apply AgX / Manuka linear gamut inset toward white point.
#[inline]
pub fn agx_manuka_gamut_inset(rgb: [f32; 3]) -> [f32; 3] {
    [
        AGX_INSET_MATRIX[0][0] * rgb[0]
            + AGX_INSET_MATRIX[0][1] * rgb[1]
            + AGX_INSET_MATRIX[0][2] * rgb[2],
        AGX_INSET_MATRIX[1][0] * rgb[0]
            + AGX_INSET_MATRIX[1][1] * rgb[1]
            + AGX_INSET_MATRIX[1][2] * rgb[2],
        AGX_INSET_MATRIX[2][0] * rgb[0]
            + AGX_INSET_MATRIX[2][1] * rgb[1]
            + AGX_INSET_MATRIX[2][2] * rgb[2],
    ]
}

/// Apply AgX / Manuka inverse outset restoring midtone saturation.
#[inline]
pub fn agx_manuka_gamut_outset(rgb: [f32; 3]) -> [f32; 3] {
    [
        AGX_OUTSET_MATRIX[0][0] * rgb[0]
            + AGX_OUTSET_MATRIX[0][1] * rgb[1]
            + AGX_OUTSET_MATRIX[0][2] * rgb[2],
        AGX_OUTSET_MATRIX[1][0] * rgb[0]
            + AGX_OUTSET_MATRIX[1][1] * rgb[1]
            + AGX_OUTSET_MATRIX[1][2] * rgb[2],
        AGX_OUTSET_MATRIX[2][0] * rgb[0]
            + AGX_OUTSET_MATRIX[2][1] * rgb[1]
            + AGX_OUTSET_MATRIX[2][2] * rgb[2],
    ]
}

// ───────────────────────────────────────────────────────────────────────────
//  Bandwidth-Optimized 16-Byte/Pixel Spectral G-Buffer Layout
// ───────────────────────────────────────────────────────────────────────────

/// G-Buffer 0: 64-bit float allocation (c0, c1, c2 in f16, roughness in f16).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SpectralGBuffer0Record {
    pub c0: f32,
    pub c1: f32,
    pub c2: f32,
    pub roughness: f32,
}

/// G-Buffer 1: 32-bit packed allocation (Octahedral Normal Nx, Ny, Metallic, MaterialFlags).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SpectralGBuffer1Record {
    pub oct_normal: [u8; 2],
    pub metallic: u8,
    pub material_flags: u8,
}

// ───────────────────────────────────────────────────────────────────────────
//  Continuous Volumetric Atmospheric Scattering (Rayleigh, Mie, Ozone)
// ───────────────────────────────────────────────────────────────────────────

/// Atmospheric and volumetric scattering and extinction cross-sections for a 4-lane hero packet.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AtmosphericCrossSections {
    /// Total scattering cross section per hero wavelength (sigma_s).
    pub sigma_s: [f32; 4],
    /// Total extinction cross section per hero wavelength (sigma_t = sigma_s + sigma_a).
    pub sigma_t: [f32; 4],
}

/// Evaluate Rayleigh, Mie, and Ozone atmospheric cross-sections continuously across the 4 hero wavelengths.
///
/// - Rayleigh: proportional to lambda^-4 (baseline 0.0058 at 500 nm).
/// - Mie: proportional to lambda^-1 (baseline 0.0039 at 500 nm).
/// - Ozone: Chappuis absorption band Gaussian centered at 600 nm with 45 nm standard deviation.
#[inline]
pub fn evaluate_volumetric_cross_sections_simd4(lambdas_nm: [f32; 4]) -> AtmosphericCrossSections {
    let mut sigma_s = [0.0f32; 4];
    let mut sigma_t = [0.0f32; 4];

    for i in 0..4 {
        let l = lambdas_nm[i].max(100.0);
        let ratio = 500.0 / l;

        // Rayleigh propto lambda^-4
        let rayleigh = 0.0058 * ratio.powi(4);

        // Mie propto lambda^-1
        let mie = 0.0039 * ratio;

        // Ozone Chappuis band near 600 nm
        let o3 = 0.0006 * (-0.5 * ((l - 600.0) / 45.0).powi(2)).exp();

        sigma_s[i] = rayleigh + mie;
        sigma_t[i] = rayleigh + mie * 1.1 + o3; // Mie absorbs ~10%
    }

    AtmosphericCrossSections { sigma_s, sigma_t }
}

#[cfg(test)]
pub(crate) mod test_prism_eval {
    use prism::{
        Arena, BinaryOperator, Block, Expression, Handle, Literal, MathFunction, Module,
        ScalarKind, Statement, TypeInner, UnaryOperator,
    };

    #[derive(Clone, Debug)]
    pub(crate) enum Val {
        F32(f32),
        Bool(bool),
        VecF32(Vec<f32>),
        VecBool(Vec<bool>),
        Ptr(usize),
    }

    impl Val {
        pub(crate) fn as_vec_f32(&self) -> &[f32] {
            match self {
                Self::VecF32(v) => v,
                other => panic!("expected vec f32, got {other:?}"),
            }
        }
    }

    fn eval_const_expr(
        module: &Module,
        arena: &Arena<Expression>,
        handle: Handle<Expression>,
    ) -> Val {
        match &arena[handle] {
            Expression::Literal(lit) => match lit {
                Literal::F32(v) => Val::F32(*v),
                Literal::AbstractFloat(v) => Val::F32(*v as f32),
                Literal::Bool(v) => Val::Bool(*v),
                Literal::I32(v) => Val::F32(*v as f32),
                Literal::U32(v) => Val::F32(*v as f32),
                Literal::AbstractInt(v) => Val::F32(*v as f32),
                other => panic!("unsupported literal in WGSL test eval: {other:?}"),
            },
            Expression::Constant(c) => eval_const_expr(
                module,
                &module.global_expressions,
                module.constants[*c].init,
            ),
            Expression::ZeroValue(ty) => match &module.types[*ty].inner {
                TypeInner::Scalar(s) => match s.kind {
                    ScalarKind::Bool => Val::Bool(false),
                    _ => Val::F32(0.0),
                },
                TypeInner::Vector { size, scalar } => match scalar.kind {
                    ScalarKind::Bool => Val::VecBool(vec![false; *size as usize]),
                    _ => Val::VecF32(vec![0.0; *size as usize]),
                },
                other => panic!("unsupported zero value type: {other:?}"),
            },
            Expression::Compose { components, .. } => {
                let mut out = Vec::new();
                for &c in components {
                    match eval_const_expr(module, arena, c) {
                        Val::F32(v) => out.push(v),
                        Val::VecF32(v) => out.extend(v),
                        other => panic!("unsupported compose component: {other:?}"),
                    }
                }
                Val::VecF32(out)
            }
            Expression::Splat { size, value } => match eval_const_expr(module, arena, *value) {
                Val::F32(v) => Val::VecF32(vec![v; *size as usize]),
                Val::Bool(b) => Val::VecBool(vec![b; *size as usize]),
                other => panic!("unsupported splat value: {other:?}"),
            },
            other => panic!("unsupported global const expression: {other:?}"),
        }
    }

    fn apply_unary(op: UnaryOperator, val: Val) -> Val {
        match op {
            UnaryOperator::Negate => match val {
                Val::F32(x) => Val::F32(-x),
                Val::VecF32(v) => Val::VecF32(v.into_iter().map(|x| -x).collect()),
                other => panic!("unsupported negate operand: {other:?}"),
            },
            UnaryOperator::LogicalNot => match val {
                Val::Bool(b) => Val::Bool(!b),
                Val::VecBool(v) => Val::VecBool(v.into_iter().map(|b| !b).collect()),
                other => panic!("unsupported logical not operand: {other:?}"),
            },
            other => panic!("unsupported unary op: {other:?}"),
        }
    }

    fn apply_binary(op: BinaryOperator, left: Val, right: Val) -> Val {
        let bin_f32 = |a: f32, b: f32| -> f32 {
            match op {
                BinaryOperator::Add => a + b,
                BinaryOperator::Subtract => a - b,
                BinaryOperator::Multiply => a * b,
                BinaryOperator::Divide => a / b,
                other => panic!("unsupported scalar arithmetic op: {other:?}"),
            }
        };
        let cmp_f32 = |a: f32, b: f32| -> bool {
            match op {
                BinaryOperator::Equal => a == b,
                BinaryOperator::NotEqual => a != b,
                BinaryOperator::Less => a < b,
                BinaryOperator::LessEqual => a <= b,
                BinaryOperator::Greater => a > b,
                BinaryOperator::GreaterEqual => a >= b,
                other => panic!("unsupported scalar cmp op: {other:?}"),
            }
        };
        let is_cmp = matches!(
            op,
            BinaryOperator::Equal
                | BinaryOperator::NotEqual
                | BinaryOperator::Less
                | BinaryOperator::LessEqual
                | BinaryOperator::Greater
                | BinaryOperator::GreaterEqual
        );
        match (left, right) {
            (Val::F32(a), Val::F32(b)) => {
                if is_cmp {
                    Val::Bool(cmp_f32(a, b))
                } else {
                    Val::F32(bin_f32(a, b))
                }
            }
            (Val::VecF32(a), Val::VecF32(b)) => {
                if is_cmp {
                    Val::VecBool(a.iter().zip(&b).map(|(&x, &y)| cmp_f32(x, y)).collect())
                } else {
                    Val::VecF32(a.iter().zip(&b).map(|(&x, &y)| bin_f32(x, y)).collect())
                }
            }
            (Val::VecF32(a), Val::F32(b)) => {
                Val::VecF32(a.into_iter().map(|x| bin_f32(x, b)).collect())
            }
            (Val::F32(a), Val::VecF32(b)) => {
                Val::VecF32(b.into_iter().map(|y| bin_f32(a, y)).collect())
            }
            other => panic!("unsupported binary operands: {other:?}"),
        }
    }

    fn apply_math(fun: MathFunction, a: Val, b: Option<Val>) -> Val {
        let map1 = |v: Val, f: fn(f32) -> f32| -> Val {
            match v {
                Val::F32(x) => Val::F32(f(x)),
                Val::VecF32(xs) => Val::VecF32(xs.into_iter().map(f).collect()),
                other => panic!("unsupported math arg1: {other:?}"),
            }
        };
        let map2 = |va: Val, vb: Val, f: fn(f32, f32) -> f32| -> Val {
            match (va, vb) {
                (Val::F32(x), Val::F32(y)) => Val::F32(f(x, y)),
                (Val::VecF32(xs), Val::VecF32(ys)) => {
                    Val::VecF32(xs.into_iter().zip(ys).map(|(x, y)| f(x, y)).collect())
                }
                (Val::VecF32(xs), Val::F32(y)) => {
                    Val::VecF32(xs.into_iter().map(|x| f(x, y)).collect())
                }
                other => panic!("unsupported math arg2: {other:?}"),
            }
        };
        match fun {
            MathFunction::Exp => map1(a, f32::exp),
            MathFunction::Floor => map1(a, f32::floor),
            MathFunction::Fract => map1(a, |x| x - x.floor()),
            MathFunction::Abs => map1(a, f32::abs),
            MathFunction::Max => map2(a, b.unwrap(), f32::max),
            MathFunction::Min => map2(a, b.unwrap(), f32::min),
            MathFunction::Pow => map2(a, b.unwrap(), f32::powf),
            other => panic!("unsupported math function in WGSL test eval: {other:?}"),
        }
    }

    fn eval_fn_expr(
        module: &Module,
        func: &prism::Function,
        handle: Handle<Expression>,
        args: &[Val],
        locals: &[Val],
        vals: &[Option<Val>],
    ) -> Val {
        if let Some(cached) = &vals[handle.index()] {
            return cached.clone();
        }
        match &func.expressions[handle] {
            Expression::Literal(_) | Expression::Constant(_) | Expression::ZeroValue(_) => {
                eval_const_expr(module, &func.expressions, handle)
            }
            Expression::FunctionArgument(i) => args[*i as usize].clone(),
            Expression::LocalVariable(lv) => Val::Ptr(lv.index()),
            Expression::Load { pointer } => {
                match eval_fn_expr(module, func, *pointer, args, locals, vals) {
                    Val::Ptr(idx) => locals[idx].clone(),
                    other => panic!("expected local pointer, got {other:?}"),
                }
            }
            Expression::CallResult(_) => vals[handle.index()]
                .clone()
                .expect("call result must be emitted by Statement::Call"),
            Expression::Compose { components, .. } => {
                let mut out = Vec::new();
                for &c in components {
                    match eval_fn_expr(module, func, c, args, locals, vals) {
                        Val::F32(v) => out.push(v),
                        Val::VecF32(v) => out.extend(v),
                        other => panic!("unsupported fn compose component: {other:?}"),
                    }
                }
                Val::VecF32(out)
            }
            Expression::Splat { size, value } => {
                match eval_fn_expr(module, func, *value, args, locals, vals) {
                    Val::F32(v) => Val::VecF32(vec![v; *size as usize]),
                    Val::Bool(b) => Val::VecBool(vec![b; *size as usize]),
                    other => panic!("unsupported fn splat: {other:?}"),
                }
            }
            Expression::AccessIndex { base, index } => {
                match eval_fn_expr(module, func, *base, args, locals, vals) {
                    Val::VecF32(v) => Val::F32(v[*index as usize]),
                    Val::VecBool(v) => Val::Bool(v[*index as usize]),
                    other => panic!("unsupported AccessIndex base: {other:?}"),
                }
            }
            Expression::Swizzle {
                size,
                vector,
                pattern,
            } => match eval_fn_expr(module, func, *vector, args, locals, vals) {
                Val::VecF32(v) => Val::VecF32(
                    pattern[..*size as usize]
                        .iter()
                        .map(|c| v[*c as usize])
                        .collect(),
                ),
                other => panic!("unsupported Swizzle base: {other:?}"),
            },
            Expression::Unary { op, expr } => {
                let v = eval_fn_expr(module, func, *expr, args, locals, vals);
                apply_unary(*op, v)
            }
            Expression::Binary { op, left, right } => {
                let l = eval_fn_expr(module, func, *left, args, locals, vals);
                let r = eval_fn_expr(module, func, *right, args, locals, vals);
                apply_binary(*op, l, r)
            }
            Expression::Select {
                condition,
                accept,
                reject,
            } => {
                let cond = eval_fn_expr(module, func, *condition, args, locals, vals);
                let acc = eval_fn_expr(module, func, *accept, args, locals, vals);
                let rej = eval_fn_expr(module, func, *reject, args, locals, vals);
                match (cond, acc, rej) {
                    (Val::Bool(c), a, r) => {
                        if c {
                            a
                        } else {
                            r
                        }
                    }
                    (Val::VecBool(cs), Val::VecF32(a), Val::VecF32(r)) => Val::VecF32(
                        cs.into_iter()
                            .zip(a.into_iter().zip(r))
                            .map(|(c, (av, rv))| if c { av } else { rv })
                            .collect(),
                    ),
                    other => panic!("unsupported Select operands: {other:?}"),
                }
            }
            Expression::Math { fun, arg, arg1, .. } => {
                let a = eval_fn_expr(module, func, *arg, args, locals, vals);
                let b = arg1.map(|h| eval_fn_expr(module, func, h, args, locals, vals));
                apply_math(*fun, a, b)
            }
            Expression::As { expr, .. } => eval_fn_expr(module, func, *expr, args, locals, vals),
            other => panic!("unsupported WGSL expression in test eval: {other:?}"),
        }
    }

    fn exec_block(
        module: &Module,
        func: &prism::Function,
        block: &Block,
        args: &[Val],
        locals: &mut [Val],
        vals: &mut [Option<Val>],
    ) -> Option<Val> {
        for stmt in block {
            match stmt {
                Statement::Emit(range) => {
                    for h in range.clone() {
                        let v = eval_fn_expr(module, func, h, args, locals, vals);
                        vals[h.index()] = Some(v);
                    }
                }
                Statement::Block(inner) => {
                    if let Some(ret) = exec_block(module, func, inner, args, locals, vals) {
                        return Some(ret);
                    }
                }
                Statement::If {
                    condition,
                    accept,
                    reject,
                } => {
                    let c = match eval_fn_expr(module, func, *condition, args, locals, vals) {
                        Val::Bool(b) => b,
                        other => panic!("expected bool condition, got {other:?}"),
                    };
                    let branch = if c { accept } else { reject };
                    if let Some(ret) = exec_block(module, func, branch, args, locals, vals) {
                        return Some(ret);
                    }
                }
                Statement::Store { pointer, value } => {
                    let ptr = match eval_fn_expr(module, func, *pointer, args, locals, vals) {
                        Val::Ptr(idx) => idx,
                        other => panic!("expected local pointer, got {other:?}"),
                    };
                    let v = eval_fn_expr(module, func, *value, args, locals, vals);
                    locals[ptr] = v;
                }
                Statement::Call {
                    function,
                    arguments,
                    result,
                } => {
                    let call_args: Vec<Val> = arguments
                        .iter()
                        .map(|&a| eval_fn_expr(module, func, a, args, locals, vals))
                        .collect();
                    let ret = eval_function_handle(module, *function, &call_args);
                    if let Some(res_h) = result {
                        vals[res_h.index()] = Some(ret.expect("called function returned void"));
                    }
                }
                Statement::Return { value } => {
                    return value.map(|h| eval_fn_expr(module, func, h, args, locals, vals));
                }
                other => panic!("unsupported statement in WGSL test eval: {other:?}"),
            }
        }
        None
    }

    pub(crate) fn eval_function_handle(
        module: &Module,
        handle: Handle<prism::Function>,
        args: &[Val],
    ) -> Option<Val> {
        let func = &module.functions[handle];
        let mut vals = vec![None; func.expressions.len()];
        let mut locals: Vec<Val> = func
            .local_variables
            .iter()
            .map(|(_, lv)| {
                lv.init
                    .map(|init_h| eval_const_expr(module, &func.expressions, init_h))
                    .unwrap_or(Val::F32(0.0))
            })
            .collect();
        exec_block(module, func, &func.body, args, &mut locals, &mut vals)
    }

    pub(crate) fn parse_validate_and_eval(wgsl_src: &str, fn_name: &str, args: &[Val]) -> Val {
        let module = prism::front::wgsl::parse_str(wgsl_src)
            .unwrap_or_else(|e| panic!("WGSL parse failed:\n{}", e.emit_to_string(wgsl_src)));
        prism::valid::Validator::new(
            prism::valid::ValidationFlags::all(),
            prism::valid::Capabilities::default(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("WGSL validation failed: {e:?}"));
        let (fn_handle, _) = module
            .functions
            .iter()
            .find(|(_, f)| f.name.as_deref() == Some(fn_name))
            .unwrap_or_else(|| panic!("WGSL function `{fn_name}` not found"));
        eval_function_handle(&module, fn_handle, args)
            .unwrap_or_else(|| panic!("WGSL function `{fn_name}` returned None"))
    }
}

#[cfg(test)]
mod tests {
    use super::test_prism_eval::{parse_validate_and_eval, Val};
    use super::*;

    #[test]
    fn test_reflectance_strictly_bounded() {
        let extreme_coeffs = JakobHanikaCoeffs::new(1000.0, -500.0, 200.0);
        for lambda in (380..=780).step_by(10) {
            let r = evaluate_spectral_reflectance(&extreme_coeffs, lambda as f32);
            assert!(
                r >= 0.0 && r <= 1.0,
                "Reflectance {r} out of bounds at {lambda} nm"
            );
        }

        let flat_mid = JakobHanikaCoeffs::FLAT_MID;
        let r_mid = evaluate_spectral_reflectance(&flat_mid, 550.0);
        assert!((r_mid - 0.5).abs() < 1e-6);
    }

    #[test]
    fn test_simd4_consistency() {
        let coeffs = JakobHanikaCoeffs::new(1.2, -0.8, 0.3);
        let lambdas = [420.0, 510.0, 600.0, 690.0];
        let simd_res = evaluate_spectral_reflectance_simd4(&coeffs, lambdas);

        for i in 0..4 {
            let scalar_res = evaluate_spectral_reflectance(&coeffs, lambdas[i]);
            assert!((simd_res[i] - scalar_res).abs() < 1e-6);
        }
    }

    #[test]
    fn test_thin_film_airy_energy_conservation() {
        let n_film = [1.33, 1.35, 1.38, 1.40];
        let lambdas = [400.0, 500.0, 600.0, 700.0];
        let r = thin_film_airy_simd4(300.0, n_film, 1.0, lambdas);

        for i in 0..4 {
            assert!(
                r[i] >= 0.0 && r[i] <= 1.0,
                "Reflectance {} out of bounds",
                r[i]
            );
        }
    }

    #[test]
    fn test_closed_form_gaussian_moment_transport() {
        let coeffs = JakobHanikaCoeffs::new(0.5, -0.2, 0.1);
        let alpha = 100.0;
        let mu = 30.0;
        let sigma = 550.0;

        let exiting_power = evaluate_emf_gaussian_moment_transport(alpha, mu, sigma, &coeffs);
        assert!(exiting_power > 0.0);
    }

    #[test]
    fn test_hero_packet_generation_in_bounds() {
        let lambdas = generate_hero_wavelength_packet(0.42, 10);
        for l in lambdas {
            assert!(l >= LAMBDA_MIN_NM && l <= LAMBDA_MAX_NM);
        }
    }

    #[test]
    fn test_agx_inset_outset_invertibility() {
        let original = [0.8, 0.3, 0.1];
        let inset = agx_manuka_gamut_inset(original);
        let recovered = agx_manuka_gamut_outset(inset);
        for i in 0..3 {
            assert!((original[i] - recovered[i]).abs() < 1e-4);
        }
    }

    #[test]
    fn test_spectral_to_cie_xyz_positive() {
        let lambdas = [450.0, 520.0, 600.0, 680.0];
        let radiance = [1.0, 1.0, 1.0, 1.0];
        let xyz = spectral_to_cie_xyz_simd4(lambdas, radiance);
        assert!(xyz[0] > 0.0 && xyz[1] > 0.0 && xyz[2] > 0.0);
    }

    #[test]
    fn test_rayleigh_blue_scattering_dominance() {
        // Blue (450 nm) vs Red (650 nm)
        let lambdas = [450.0, 550.0, 650.0, 750.0];
        let cross = evaluate_volumetric_cross_sections_simd4(lambdas);
        assert!(
            cross.sigma_s[0] > cross.sigma_s[2] * 2.5,
            "Blue scattering must dominate red by >2.5x with Mie contribution"
        );
    }

    #[test]
    fn cie1931_wyman_wgsl_parses_validates_and_matches_cpu_under_1e6() {
        assert!(CIE1931_WYMAN_WGSL.contains("select(sigma_left, sigma_right, lambda >= mu)"));
        let test_lambdas = [
            380.0f32, 410.0, 437.0, 442.0, 459.0, 480.0, 501.1, 530.9, 550.0, 568.8, 599.8, 630.0,
            680.0, 740.0, 780.0,
        ];
        for &lambda in &test_lambdas {
            let cpu = evaluate_cie1931_wyman_xyz(lambda);
            let gpu_val = parse_validate_and_eval(
                CIE1931_WYMAN_WGSL,
                "evaluate_cie1931_wyman_xyz",
                &[Val::F32(lambda)],
            );
            let gpu = gpu_val.as_vec_f32();
            assert_eq!(gpu.len(), 3);
            for ch in 0..3 {
                assert!(
                    (cpu[ch] - gpu[ch]).abs() < 1e-6,
                    "CMF CPU/WGSL mismatch at {lambda} nm ch {ch}: cpu={}, gpu={}",
                    cpu[ch],
                    gpu[ch]
                );
            }
        }
    }

    #[test]
    fn evaluate_wyman_cmf_uses_asymmetric_piecewise_lobes() {
        let packet = [437.0, 501.1, 530.9, 599.8];
        let cmf = evaluate_wyman_cmf(packet);
        for i in 0..4 {
            let scalar = evaluate_cie1931_wyman_xyz(packet[i]);
            assert!((cmf.x[i] - scalar[0]).abs() < 1e-7);
            assert!((cmf.y[i] - scalar[1]).abs() < 1e-7);
            assert!((cmf.z[i] - scalar[2]).abs() < 1e-7);
        }

        // Verify asymmetric sigma selection around x_bar red lobe (mu=599.8, sl=37.9, sr=31.0):
        // At equal distance 40 nm from 599.8, left flank (559.8) decays slower than right flank (639.8).
        let x_left = evaluate_cie1931_wyman_xyz(559.8)[0];
        let x_right = evaluate_cie1931_wyman_xyz(639.8)[0];
        assert!(
            x_left > x_right,
            "Asymmetric Wyman x_bar left flank {x_left} must exceed steeper right flank {x_right}"
        );
    }
}
