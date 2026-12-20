//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//!
//! Frozen 32-byte `CohortDescriptor` structural deformation ABI and synchronized
//! Euler-Bernoulli cantilever beam solver (`WP-SOTA-14`).

use bytemuck::{Pod, Zeroable};

/// Structural cohort responds to wind/fluid drag forcing in `cohort_deform.wgsl`.
pub const COHORT_FLAG_WIND_COUPLED: u32 = 1 << 0;
/// Structural cohort emits aeroacoustic/foliage sound.
pub const COHORT_FLAG_ACOUSTIC_EMITTER: u32 = 1 << 1;
/// Structural cohort participates in radiative-thermal coupling.
pub const COHORT_FLAG_THERMAL_ACTIVE: u32 = 1 << 2;
/// Union of all defined `CohortDescriptor::flags` bits.
pub const COHORT_KNOWN_FLAGS: u32 =
    COHORT_FLAG_WIND_COUPLED | COHORT_FLAG_ACOUSTIC_EMITTER | COHORT_FLAG_THERMAL_ACTIVE;

/// Frozen 32-byte GPU structural cohort descriptor matching `vibe::puppeteer::abi::CohortDescriptor`
/// and `V1.9-V1.3-RECONCILIATION-BRIDGE.md` Section 6.3 byte-for-byte.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct CohortDescriptor {
    pub instance_offset: u32,
    pub instance_count: u32,
    pub diameter_min_m: f32,
    pub diameter_max_m: f32,
    pub matter_id: u32,
    pub flexural_rigidity_ei: f32,
    pub structural_damping: f32,
    pub flags: u32,
}

const _: [(); 32] = [(); std::mem::size_of::<CohortDescriptor>()];
const _: [(); 16] = [(); std::mem::align_of::<CohortDescriptor>()];

/// Validation error for malformed `CohortDescriptor` records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CohortValidationError {
    NonFiniteField,
    InvalidDiameterRange,
    NonPositiveRigidity,
    NegativeDamping,
    UnknownFlags(u32),
}

impl CohortDescriptor {
    /// Computes circular-cross-section Euler-Bernoulli flexural rigidity `EI = E * (pi / 4) * r^4`
    /// in `N*m^2`, preserving exact `r^4` quartic scaling.
    #[inline]
    pub fn euler_bernoulli_ei(youngs_modulus_pa: f32, radius_m: f32) -> f32 {
        if !youngs_modulus_pa.is_finite()
            || !radius_m.is_finite()
            || youngs_modulus_pa <= 0.0
            || radius_m <= 0.0
        {
            return 0.0;
        }
        let r = f64::from(radius_m);
        let i_area = std::f64::consts::FRAC_PI_4 * r * r * r * r;
        (f64::from(youngs_modulus_pa) * i_area) as f32
    }

    /// Constructs a wind-coupled circular structural cohort with exact `EI = E * (pi/4) * r^4`.
    #[inline]
    pub fn from_circular_cantilever(
        instance_offset: u32,
        instance_count: u32,
        radius_m: f32,
        matter_id: u32,
        youngs_modulus_pa: f32,
        structural_damping: f32,
        flags: u32,
    ) -> Self {
        let diameter = 2.0 * radius_m;
        Self {
            instance_offset,
            instance_count,
            diameter_min_m: diameter,
            diameter_max_m: diameter,
            matter_id,
            flexural_rigidity_ei: Self::euler_bernoulli_ei(youngs_modulus_pa, radius_m),
            structural_damping,
            flags,
        }
    }

    /// Fail-closed validation of physical invariants and flag bits.
    pub fn validate(&self) -> Result<(), CohortValidationError> {
        if !self.diameter_min_m.is_finite()
            || !self.diameter_max_m.is_finite()
            || !self.flexural_rigidity_ei.is_finite()
            || !self.structural_damping.is_finite()
        {
            return Err(CohortValidationError::NonFiniteField);
        }
        if self.diameter_min_m <= 0.0 || self.diameter_max_m < self.diameter_min_m {
            return Err(CohortValidationError::InvalidDiameterRange);
        }
        if self.flexural_rigidity_ei <= 0.0 {
            return Err(CohortValidationError::NonPositiveRigidity);
        }
        if self.structural_damping < 0.0 {
            return Err(CohortValidationError::NegativeDamping);
        }
        let unknown = self.flags & !COHORT_KNOWN_FLAGS;
        if unknown != 0 {
            return Err(CohortValidationError::UnknownFlags(unknown));
        }
        Ok(())
    }
}

/// 64-byte uniform controlling `cohort_deform.wgsl`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct CohortDeformUniform {
    /// `xyz` = uniform distributed load vector `w` (N/m); `w` = default cantilever length `L` (m).
    pub wind_load_and_length: [f32; 4],
    /// `xyz` = tip point load vector `P` (N); `w` = simulation time `t` (s).
    pub tip_load_and_time: [f32; 4],
    /// `x` = gust amplitude fraction, `y` = gust angular frequency (rad/s), `z` = max tip slope clamp, `w` = 0.
    pub dynamics: [f32; 4],
    /// `[vertex_count, cohort_count, flags, 0]`.
    pub counts: [u32; 4],
}

const _: [(); 64] = [(); std::mem::size_of::<CohortDeformUniform>()];
const _: [(); 16] = [(); std::mem::align_of::<CohortDeformUniform>()];

impl Default for CohortDeformUniform {
    fn default() -> Self {
        Self {
            wind_load_and_length: [0.0, 0.0, 0.0, 1.0],
            tip_load_and_time: [0.0, 0.0, 0.0, 0.0],
            dynamics: [0.0, 0.0, 1.25, 0.0],
            counts: [0; 4],
        }
    }
}

/// 64-byte immutable rest-pose vertex record consumed by `cohort_deform.wgsl`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct CohortRestVertexGpu {
    /// `xyz` = rest position (m), `w` = normalized beam coordinate `s in [0, 1]`.
    pub pos_s: [f32; 4],
    /// `xyz` = rest unit normal, `w` = local beam length `L` (m, falls back to uniform `L` when `<= 0`).
    pub normal_len: [f32; 4],
    /// `xyz` = root anchor (m), `w` = radial distance from centerline (m).
    pub root_and_radius: [f32; 4],
    /// `[cohort_id, meshlet_id, vertex_flags, 0]`.
    pub ids: [u32; 4],
}

const _: [(); 64] = [(); std::mem::size_of::<CohortRestVertexGpu>()];
const _: [(); 16] = [(); std::mem::align_of::<CohortRestVertexGpu>()];

#[inline]
fn rodrigues_rotate_by_slope(v: [f32; 3], slope_xz: [f32; 2]) -> [f32; 3] {
    let slope_mag = (slope_xz[0] * slope_xz[0] + slope_xz[1] * slope_xz[1]).sqrt();
    if slope_mag <= 1.0e-6 {
        return v;
    }
    let dir = [slope_xz[0] / slope_mag, slope_xz[1] / slope_mag];
    let angle = slope_mag.atan();
    let (s, c) = angle.sin_cos();
    let axis = [dir[1], 0.0_f32, -dir[0]];
    let cross = [
        axis[1] * v[2] - axis[2] * v[1],
        axis[2] * v[0] - axis[0] * v[2],
        axis[0] * v[1] - axis[1] * v[0],
    ];
    let dot = axis[0] * v[0] + axis[1] * v[1] + axis[2] * v[2];
    [
        v[0] * c + cross[0] * s + axis[0] * dot * (1.0 - c),
        v[1] * c + cross[1] * s + axis[1] * dot * (1.0 - c),
        v[2] * c + cross[2] * s + axis[2] * dot * (1.0 - c),
    ]
}

/// Exact analytical Euler-Bernoulli cantilever centerline deflection `delta(s)` in metres,
/// synchronized with the elastic tip-slope clamp in `cohort_deform.wgsl`.
#[allow(clippy::too_many_arguments)]
pub fn euler_bernoulli_cantilever_deflection_m(
    cohort: &CohortDescriptor,
    s: f32,
    beam_len_m: f32,
    wind_load_n_per_m: [f32; 3],
    tip_load_n: [f32; 3],
    gust_amp: f32,
    gust_omega: f32,
    time_s: f32,
) -> [f32; 3] {
    euler_bernoulli_cantilever_state_m(
        cohort,
        s,
        beam_len_m,
        wind_load_n_per_m,
        tip_load_n,
        gust_amp,
        gust_omega,
        1.25,
        time_s,
    )
    .0
}

/// Returns `(centerline_delta, slope_xz)` synchronized with `cohort_deform.wgsl`.
#[allow(clippy::too_many_arguments)]
pub fn euler_bernoulli_cantilever_state_m(
    cohort: &CohortDescriptor,
    s: f32,
    beam_len_m: f32,
    wind_load_n_per_m: [f32; 3],
    tip_load_n: [f32; 3],
    gust_amp: f32,
    gust_omega: f32,
    max_slope: f32,
    time_s: f32,
) -> ([f32; 3], [f32; 2]) {
    if (cohort.flags & COHORT_FLAG_WIND_COUPLED) == 0
        || cohort.flexural_rigidity_ei <= 1.0e-6
        || beam_len_m <= 1.0e-5
    {
        return ([0.0; 3], [0.0; 2]);
    }
    let s = s.clamp(0.0, 1.0);
    let s2 = s * s;
    let damp = (-cohort.structural_damping.max(0.0) * time_s.max(0.0)).exp();
    let load_scale = 1.0 + gust_amp * damp * (gust_omega * time_s.max(0.0)).sin();
    let l2 = beam_len_m * beam_len_m;
    let l3 = l2 * beam_len_m;
    let l4 = l3 * beam_len_m;
    let inv_ei = 1.0 / cohort.flexural_rigidity_ei;

    let tip_ks_u = (l3 * inv_ei / 6.0) * load_scale;
    let tip_ks_p = (l2 * inv_ei / 2.0) * load_scale;
    let tip_slope_x = wind_load_n_per_m[0] * tip_ks_u + tip_load_n[0] * tip_ks_p;
    let tip_slope_z = wind_load_n_per_m[2] * tip_ks_u + tip_load_n[2] * tip_ks_p;
    let tip_slope_mag = (tip_slope_x * tip_slope_x + tip_slope_z * tip_slope_z).sqrt();
    let slope_cap = max_slope.max(0.05);
    let sat = if tip_slope_mag > slope_cap {
        slope_cap / tip_slope_mag
    } else {
        1.0
    };
    let eff_scale = load_scale * sat;

    let k_uniform = (l4 * inv_ei / 24.0) * s2 * (6.0 - 4.0 * s + s2) * eff_scale;
    let k_tip = (l3 * inv_ei / 6.0) * s2 * (3.0 - s) * eff_scale;
    let delta = [
        wind_load_n_per_m[0] * k_uniform + tip_load_n[0] * k_tip,
        wind_load_n_per_m[1] * k_uniform + tip_load_n[1] * k_tip,
        wind_load_n_per_m[2] * k_uniform + tip_load_n[2] * k_tip,
    ];

    let ks_uniform = (l3 * inv_ei / 6.0) * s * (3.0 - 3.0 * s + s2) * eff_scale;
    let ks_tip = (l2 * inv_ei / 2.0) * s * (2.0 - s) * eff_scale;
    let slope_xz = [
        wind_load_n_per_m[0] * ks_uniform + tip_load_n[0] * ks_tip,
        wind_load_n_per_m[2] * ks_uniform + tip_load_n[2] * ks_tip,
    ];
    (delta, slope_xz)
}

/// Evaluates the full deformed vertex position including Rodrigues cross-section rotation around
/// the bent cantilever centerline (`root + s * L * (+Y) + delta`), matching `cohort_deform.wgsl`.
#[allow(clippy::too_many_arguments)]
pub fn euler_bernoulli_deformed_vertex_pos_m(
    cohort: &CohortDescriptor,
    rv: &CohortRestVertexGpu,
    default_beam_len_m: f32,
    wind_load_n_per_m: [f32; 3],
    tip_load_n: [f32; 3],
    gust_amp: f32,
    gust_omega: f32,
    max_slope: f32,
    time_s: f32,
) -> [f32; 3] {
    let beam_len = if rv.normal_len[3] > 1.0e-5 {
        rv.normal_len[3]
    } else {
        default_beam_len_m
    };
    let s = rv.pos_s[3].clamp(0.0, 1.0);
    let (delta, slope_xz) = euler_bernoulli_cantilever_state_m(
        cohort,
        s,
        beam_len,
        wind_load_n_per_m,
        tip_load_n,
        gust_amp,
        gust_omega,
        max_slope,
        time_s,
    );
    if (cohort.flags & COHORT_FLAG_WIND_COUPLED) == 0
        || cohort.flexural_rigidity_ei <= 1.0e-6
        || beam_len <= 1.0e-5
    {
        return [rv.pos_s[0], rv.pos_s[1], rv.pos_s[2]];
    }
    let center_rest = [
        rv.root_and_radius[0],
        rv.root_and_radius[1] + s * beam_len,
        rv.root_and_radius[2],
    ];
    let radial = [
        rv.pos_s[0] - center_rest[0],
        rv.pos_s[1] - center_rest[1],
        rv.pos_s[2] - center_rest[2],
    ];
    let rotated_radial = rodrigues_rotate_by_slope(radial, slope_xz);
    [
        center_rest[0] + delta[0] + rotated_radial[0],
        center_rest[1] + delta[1] + rotated_radial[1],
        center_rest[2] + delta[2] + rotated_radial[2],
    ]
}
