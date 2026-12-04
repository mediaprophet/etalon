//! Procedural Leaf Biophysics & Dual-Graph Venation.
//!
//! Models leaves as dual-system biophysical structures:
//! - 1D Vascular Skeleton (midrib, secondary veins, reticulate anastomosing loops)
//! - Murray's Law radius tapering ($r_p^3 = r_1^3 + r_2^3$)
//! - Hagen-Poiseuille hydraulic conductance ($K_h = \frac{\pi r^4}{8 \eta L}$)
//! - Turgor-coupled mechanical stiffness ($E_{\text{eff}} = E_{\text{tissue}} + k_{\text{hydro}} P_t$)
//! - Leaf Economics Spectrum (LES) allometric parameterization

pub const MAX_VEIN_EDGES: usize = 96;
pub const NO_PARENT_VEIN: u16 = 0xFFFF;

/// A single vascular vein segment within the leaf dual-graph skeleton.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VeinEdge {
    /// Normalized 2D coordinate on leaf lamina [-1.0, 1.0]
    pub start: [f32; 2],
    /// Normalized 2D coordinate on leaf lamina [-1.0, 1.0]
    pub end: [f32; 2],
    /// Parent vein index (or `NO_PARENT_VEIN` for petiole insertion)
    pub parent_idx: u16,
    /// Vein radius in millimeters (governed by Murray's Law)
    pub radius_mm: f32,
    /// Hagen-Poiseuille hydraulic conductance ($m^4 \cdot s^{-1} \cdot Pa^{-1}$)
    pub conductance: f32,
    /// Vascular hierarchy order: 1 = primary midrib, 2 = secondary, 3 = reticulate loop
    pub order: u8,
    /// Anastomosing fusion flag (true if this edge closes a structural loop)
    pub is_loop_closure: bool,
}

impl Default for VeinEdge {
    fn default() -> Self {
        Self {
            start: [0.0, 0.0],
            end: [0.0, 0.0],
            parent_idx: NO_PARENT_VEIN,
            radius_mm: 0.1,
            conductance: 1e-12,
            order: 1,
            is_loop_closure: false,
        }
    }
}

/// Continuous Leaf Economics Spectrum (LES) profile.
///
/// Drives leaf morphology, venation density, and mechanics without hardcoding species.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LeafEconomicsProfile {
    /// Leaf Mass per Area (LMA) in $g/m^2$ (e.g. 40.0 for deciduous, 220.0 for sclerophyllous eucalyptus)
    pub lma_g_m2: f32,
    /// Vein Length per Area (VLA) in $mm / mm^2$ (typically 5.0 to 20.0)
    pub vein_density_mm_per_mm2: f32,
    /// Loopiness $\alpha$-index $[0.0, 1.0]$: 0.0 = open tree-branching, 1.0 = fully closed reticulate loops
    pub loopiness_alpha: f32,
    /// Secondary vein branching angle $\theta$ in radians (e.g. $0.65 \approx 37^\circ$)
    pub branching_angle_rad: f32,
    /// Bulk tissue Young's modulus without water in MPa (e.g. 5.0 - 50.0 MPa)
    pub tissue_elastic_modulus_mpa: f32,
    /// Turgor coupling coefficient $k_{\text{hydro}}$ (dimensionless stiffness multiplier per MPa turgor)
    pub turgor_coupling_k: f32,
    /// Nominal leaf length along midrib in meters
    pub leaf_length_m: f32,
    /// Nominal leaf maximum width in meters
    pub leaf_width_m: f32,
}

impl LeafEconomicsProfile {
    /// Archetype: Sclerophyllous Australian Eucalyptus (thick, tough, reticulate, drought-tolerant).
    pub const fn eucalyptus_sclerophyll() -> Self {
        Self {
            lma_g_m2: 210.0,
            vein_density_mm_per_mm2: 16.5,
            loopiness_alpha: 0.85,
            branching_angle_rad: 0.55,
            tissue_elastic_modulus_mpa: 45.0,
            turgor_coupling_k: 22.0,
            leaf_length_m: 0.16,
            leaf_width_m: 0.035,
        }
    }

    /// Archetype: Herbaceous Broadleaf (thin lamina, high turgor dependency, wilts quickly).
    pub const fn herbaceous_broadleaf() -> Self {
        Self {
            lma_g_m2: 45.0,
            vein_density_mm_per_mm2: 7.0,
            loopiness_alpha: 0.40,
            branching_angle_rad: 0.78,
            tissue_elastic_modulus_mpa: 4.5,
            turgor_coupling_k: 85.0,
            leaf_length_m: 0.09,
            leaf_width_m: 0.065,
        }
    }

    /// Archetype: Linear Monocot Grass Blade.
    pub const fn monocot_grass() -> Self {
        Self {
            lma_g_m2: 60.0,
            vein_density_mm_per_mm2: 12.0,
            loopiness_alpha: 0.05,
            branching_angle_rad: 0.08, // Parallel venation
            tissue_elastic_modulus_mpa: 18.0,
            turgor_coupling_k: 60.0,
            leaf_length_m: 0.25,
            leaf_width_m: 0.012,
        }
    }
}

/// Zero-heap planar leaf vascular skeleton with coupled biophysics.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct LeafVascularSkeleton {
    pub edges: [VeinEdge; MAX_VEIN_EDGES],
    pub edge_count: usize,
    pub profile: LeafEconomicsProfile,
    /// Current internal turgor pressure in MPa (0.0 = completely flaccid/wilted, ~1.5 MPa = fully turgid)
    pub turgor_pressure_mpa: f32,
    /// Terminal vein tip base radius in mm
    pub tip_radius_mm: f32,
}

impl LeafVascularSkeleton {
    /// Constructs a procedural vascular skeleton based on an LES profile.
    pub fn new(profile: LeafEconomicsProfile, turgor_pressure_mpa: f32) -> Self {
        let mut skeleton = Self {
            edges: [VeinEdge::default(); MAX_VEIN_EDGES],
            edge_count: 0,
            profile,
            turgor_pressure_mpa,
            tip_radius_mm: 0.08,
        };
        skeleton.generate_venation();
        skeleton.propagate_murray_law();
        skeleton.evaluate_hydraulics(1.002e-3); // Water viscosity at 20°C in Pa·s
        skeleton
    }

    /// Procedurally seeds primary midrib, secondary ribs, and reticulate loops.
    pub fn generate_venation(&mut self) {
        self.edge_count = 0;

        // 1. Primary midrib: 5 segments along the central axis from petiole (y=0) to apex (y=1)
        let midrib_segments = 5;
        let mut prev_idx = NO_PARENT_VEIN;

        for i in 0..midrib_segments {
            if self.edge_count >= MAX_VEIN_EDGES {
                break;
            }
            let y0 = (i as f32) / (midrib_segments as f32);
            let y1 = ((i + 1) as f32) / (midrib_segments as f32);

            let idx = self.edge_count;
            self.edges[idx] = VeinEdge {
                start: [0.0, y0],
                end: [0.0, y1],
                parent_idx: prev_idx,
                radius_mm: self.tip_radius_mm,
                conductance: 0.0,
                order: 1,
                is_loop_closure: false,
            };
            self.edge_count += 1;
            prev_idx = idx as u16;
        }

        let midrib_end_idx = self.edge_count;

        // 2. Secondary lateral veins branching off midrib nodes
        let angle = self.profile.branching_angle_rad;
        let cos_a = angle.cos();
        let sin_a = angle.sin();
        let max_w = self.profile.leaf_width_m / self.profile.leaf_length_m.max(1e-3);

        for m_idx in 1..midrib_end_idx {
            let base_pt = self.edges[m_idx].start;
            let len = (1.0 - base_pt[1] * 0.6) * max_w * 0.9;

            // Right secondary branch
            if self.edge_count < MAX_VEIN_EDGES {
                let r_idx = self.edge_count;
                let end_r = [base_pt[0] + sin_a * len, base_pt[1] + cos_a * len * 0.7];
                self.edges[r_idx] = VeinEdge {
                    start: base_pt,
                    end: end_r,
                    parent_idx: m_idx as u16,
                    radius_mm: self.tip_radius_mm,
                    conductance: 0.0,
                    order: 2,
                    is_loop_closure: false,
                };
                self.edge_count += 1;
            }

            // Left secondary branch
            if self.edge_count < MAX_VEIN_EDGES {
                let l_idx = self.edge_count;
                let end_l = [base_pt[0] - sin_a * len, base_pt[1] + cos_a * len * 0.7];
                self.edges[l_idx] = VeinEdge {
                    start: base_pt,
                    end: end_l,
                    parent_idx: m_idx as u16,
                    radius_mm: self.tip_radius_mm,
                    conductance: 0.0,
                    order: 2,
                    is_loop_closure: false,
                };
                self.edge_count += 1;
            }
        }

        // 3. Reticulate loop closures (anastomosing network) if loopiness_alpha > 0.3
        if self.profile.loopiness_alpha > 0.3 && self.edge_count + 2 < MAX_VEIN_EDGES {
            let count_before_loops = self.edge_count;
            for i in (midrib_end_idx..count_before_loops).step_by(2) {
                if i + 2 < count_before_loops && self.edge_count < MAX_VEIN_EDGES {
                    // Bridge adjacent secondary vein tips
                    let loop_idx = self.edge_count;
                    self.edges[loop_idx] = VeinEdge {
                        start: self.edges[i].end,
                        end: self.edges[i + 2].end,
                        parent_idx: i as u16,
                        radius_mm: self.tip_radius_mm * 0.7,
                        conductance: 0.0,
                        order: 3,
                        is_loop_closure: true,
                    };
                    self.edge_count += 1;
                }
            }
        }
    }

    /// Propagates Murray's Law from leaf tips backward to the petiole:
    /// $r_p^3 = \sum r_{\text{child}}^3 \implies r_p = (\sum r_c^3)^{1/3}$
    pub fn propagate_murray_law(&mut self) {
        if self.edge_count == 0 {
            return;
        }

        // Reset radii to base tip radius
        for i in 0..self.edge_count {
            self.edges[i].radius_mm = self.tip_radius_mm;
        }

        // Bottom-up pass in reverse index order
        for i in (0..self.edge_count).rev() {
            let p_idx = self.edges[i].parent_idx;
            if p_idx != NO_PARENT_VEIN && (p_idx as usize) < self.edge_count {
                let r_child = self.edges[i].radius_mm;
                let r_parent = self.edges[p_idx as usize].radius_mm;

                // Murray's law accumulation: r_new = (r_p^3 + r_c^3)^(1/3)
                let r_cubed_sum = r_parent.powi(3) + r_child.powi(3);
                self.edges[p_idx as usize].radius_mm = r_cubed_sum.cbrt();
            }
        }
    }

    /// Evaluates Hagen-Poiseuille hydraulic conductance for every vascular edge:
    /// $K_h = \frac{\pi r^4}{8 \eta L}$
    pub fn evaluate_hydraulics(&mut self, dynamic_viscosity_pa_s: f32) {
        let eta = dynamic_viscosity_pa_s.max(1e-6);
        let scale_l = self.profile.leaf_length_m;

        for i in 0..self.edge_count {
            let edge = &mut self.edges[i];
            let dx = (edge.end[0] - edge.start[0]) * self.profile.leaf_width_m;
            let dy = (edge.end[1] - edge.start[1]) * scale_l;
            let length_m = (dx * dx + dy * dy).sqrt().max(1e-4);

            let radius_m = (edge.radius_mm * 1e-3).max(1e-6);
            let r4 = radius_m.powi(4);

            // Poiseuille formula: (pi * r^4) / (8 * eta * L)
            edge.conductance = (std::f32::consts::PI * r4) / (8.0 * eta * length_m);
        }
    }

    /// Computes the effective Young's modulus governed by tissue structure + hydraulic turgor:
    /// $E_{\text{eff}} = E_{\text{tissue}} + k_{\text{hydro}} \cdot P_t$
    #[inline]
    pub fn effective_elastic_modulus_mpa(&self) -> f32 {
        self.profile.tissue_elastic_modulus_mpa
            + self.profile.turgor_coupling_k * self.turgor_pressure_mpa.max(0.0)
    }

    /// Evaluates leaf cantilever droop angle in radians due to gravity and wind pressure.
    ///
    /// When turgor drops, $E_{\text{eff}}$ decreases, causing the leaf to wilt downward.
    pub fn evaluate_droop_angle(&self, wind_speed_m_s: f32) -> f32 {
        let e_eff_pa = self.effective_elastic_modulus_mpa() * 1e6;
        let petiole_r_m = self.edges[0].radius_mm.max(1.2) * 1e-3;

        // Second moment of area for circular petiole: I = pi * r^4 / 4
        let second_moment_i = (std::f32::consts::PI * petiole_r_m.powi(4)) / 4.0;
        let flexural_rigidity = (e_eff_pa * second_moment_i).max(1e-12);

        // Total leaf mass in kg = Area * LMA
        let leaf_area_m2 = self.profile.leaf_length_m * self.profile.leaf_width_m * 0.7; // ~0.7 ellipse factor
        let dry_mass_kg = leaf_area_m2 * (self.profile.lma_g_m2 * 1e-3);
        let water_mass_kg = leaf_area_m2 * (self.turgor_pressure_mpa * 0.15); // Water content proportional to turgor
        let total_mass_kg = dry_mass_kg + water_mass_kg;

        // Gravitational downward bending moment M_g = m * g * (L / 2)
        let mg = total_mass_kg * 9.80665;
        let arm = self.profile.leaf_length_m * 0.5;
        let moment_gravity = mg * arm;

        // Dynamic wind drag torque
        let air_density = 1.204;
        let q_wind = 0.5 * air_density * wind_speed_m_s * wind_speed_m_s;
        let drag_force = q_wind * leaf_area_m2 * 0.6; // C_d ~ 0.6
        let moment_wind = drag_force * arm;

        let total_moment = (moment_gravity * moment_gravity + moment_wind * moment_wind).sqrt();

        // Tip deflection angular slope theta ~ M * L / (E * I)
        let angle_rad = (total_moment * self.profile.leaf_length_m) / flexural_rigidity;
        angle_rad.clamp(0.0, std::f32::consts::FRAC_PI_2 * 0.95)
    }

    /// Derives optical biophysics parameters coupled from this skeleton's LES profile and turgor.
    #[inline]
    pub fn optical_biophysics(&self) -> LeafOpticalBiophysicsParams {
        LeafOpticalBiophysicsParams::from_skeleton(self)
    }

    /// Synthesizes a multi-band `HotZeroHeap` optical/polarimetric/RF surface spectrum for this leaf.
    #[inline]
    pub fn synthesize_emf_surface_spectrum(
        &self,
        incidence_rad: f32,
        polarization_azimuth_rad: f32,
    ) -> LeafEmfSurfaceSpectrum {
        let params = self.optical_biophysics();
        LeafEmfSurfaceSpectrum::synthesize(&params, incidence_rad, polarization_azimuth_rad)
    }
}

/// Optical, thermal, and dielectric leaf biophysics parameters coupled from LMA and turgor.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LeafOpticalBiophysicsParams {
    pub structure_n: f32,
    pub chlorophyll_ab_ug_cm2: f32,
    pub carotenoid_ug_cm2: f32,
    pub anthocyanin_ug_cm2: f32,
    pub equivalent_water_cm: f32,
    pub dry_matter_g_cm2: f32,
    pub cuticle_ior: f32,
    pub cuticle_roughness: f32,
    pub leaf_temp_offset_k: f32,
}

impl LeafOpticalBiophysicsParams {
    /// Couples optical pigment, water, cuticle, and thermal parameters directly from LES and turgor.
    #[inline]
    pub fn from_economics_and_turgor(
        profile: &LeafEconomicsProfile,
        turgor_pressure_mpa: f32,
    ) -> Self {
        let lma = profile.lma_g_m2.max(10.0);
        let turgor_frac = (turgor_pressure_mpa.max(0.0) / 1.5).clamp(0.0, 1.2);
        let turgor_unit = turgor_frac.min(1.0);
        let drought_stress = 1.0 - turgor_unit;

        let dry_matter_g_cm2 = lma * 1e-4;
        let structure_n = (1.15 + (lma / 220.0).clamp(0.0, 1.5) * 1.15).clamp(1.0, 3.0);
        let base_ewt = 0.004 + 0.00008 * lma;
        let equivalent_water_cm = base_ewt * (0.15 + 0.85 * turgor_frac);

        let stress_retain = 0.35 + 0.65 * turgor_unit;
        let chlorophyll_ab_ug_cm2 =
            ((22.0 + 0.16 * lma.clamp(20.0, 300.0)) * stress_retain).clamp(2.0, 90.0);
        let carotenoid_ug_cm2 = (4.5 + 0.045 * lma.clamp(20.0, 300.0)).clamp(1.5, 25.0);
        let anthocyanin_ug_cm2 = 0.5 + 14.0 * drought_stress * drought_stress;

        let cuticle_ior = (1.41 + 0.00038 * lma.clamp(20.0, 300.0)).clamp(1.38, 1.56);
        let cuticle_roughness =
            (0.28 - 0.0004 * lma.clamp(20.0, 300.0) + 0.22 * drought_stress).clamp(0.08, 0.75);
        let leaf_temp_offset_k = 4.2 - 6.7 * turgor_unit;

        Self {
            structure_n,
            chlorophyll_ab_ug_cm2,
            carotenoid_ug_cm2,
            anthocyanin_ug_cm2,
            equivalent_water_cm,
            dry_matter_g_cm2,
            cuticle_ior,
            cuticle_roughness,
            leaf_temp_offset_k,
        }
    }

    /// Couples optical biophysics parameters directly from a live `LeafVascularSkeleton`.
    #[inline]
    pub fn from_skeleton(skeleton: &LeafVascularSkeleton) -> Self {
        Self::from_economics_and_turgor(&skeleton.profile, skeleton.turgor_pressure_mpa)
    }
}

const LWIR_PACK_MARKER_BIT: u32 = 1 << 23;
const LWIR_EPS_MAX_Q: u32 = 2047;
const LWIR_DT_MIN_K: f32 = -32.0;
const LWIR_DT_STEP_K: f32 = 0.03125;
const LWIR_DT_MAX_Q: u32 = 4095;

/// Packs LWIR emissivity `[0.0, 1.0]` and temperature offset `[-32.0, +95.96875]` K into an exact 24-bit integer `f32`.
#[inline]
pub fn pack_lwir_emissivity_dt(emissivity: f32, leaf_temp_offset_k: f32) -> f32 {
    let q_eps = (emissivity.clamp(0.0, 1.0) * (LWIR_EPS_MAX_Q as f32)).round() as u32;
    let q_dt = ((leaf_temp_offset_k - LWIR_DT_MIN_K) / LWIR_DT_STEP_K)
        .round()
        .clamp(0.0, LWIR_DT_MAX_Q as f32) as u32;
    let code = LWIR_PACK_MARKER_BIT | ((q_eps & LWIR_EPS_MAX_Q) << 12) | (q_dt & LWIR_DT_MAX_Q);
    code as f32
}

/// Unpacks `(emissivity, leaf_temp_offset_k)` from `lwir_emissivity_packed_dt`.
#[inline]
pub fn unpack_lwir_emissivity_dt(packed: f32) -> (f32, f32) {
    if packed >= (LWIR_PACK_MARKER_BIT as f32) && packed <= 16_777_215.0 {
        let code = packed as u32;
        let q_eps = (code >> 12) & LWIR_EPS_MAX_Q;
        let q_dt = code & LWIR_DT_MAX_Q;
        let eps = (q_eps as f32) / (LWIR_EPS_MAX_Q as f32);
        let dt_k = LWIR_DT_MIN_K + (q_dt as f32) * LWIR_DT_STEP_K;
        (eps, dt_k)
    } else if packed > 0.0 && packed <= 1.0 {
        (packed, 0.0)
    } else {
        (0.96, 0.0)
    }
}

#[inline]
fn airy_stokes_leaf_band(scattering_s: f32, absorption_k: f32, surface_refl: f32) -> (f32, f32) {
    let s = scattering_s.max(1e-4);
    let k = absorption_k.max(0.0);
    let (r_int, t_int) = if k < 1e-5 {
        (s / (1.0 + s), 1.0 / (1.0 + s))
    } else {
        let ks = k / s;
        let a = 1.0 + ks;
        let b = (ks * (2.0 + ks)).sqrt();
        let u = (b * s).min(40.0);
        let tanh_u = u.tanh();
        let denom = (a * tanh_u + b).max(1e-7);
        (
            (tanh_u / denom).clamp(0.0, 1.0),
            (b / (u.cosh() * denom)).clamp(0.0, 1.0),
        )
    };
    let r_s = surface_refl.clamp(0.0, 0.5);
    let t_s = 1.0 - r_s;
    let one_minus_rs_ri = 1.0 - r_s * r_int;
    let denom = (one_minus_rs_ri * one_minus_rs_ri - (r_s * t_int) * (r_s * t_int)).max(1e-6);
    let r_num = t_s * t_s * (r_int * one_minus_rs_ri + r_s * t_int * t_int);
    let r_tot = (r_s + r_num / denom).clamp(0.0, 1.0);
    let t_tot = ((t_s * t_s * t_int) / denom).clamp(0.0, 1.0 - r_tot);
    (r_tot, t_tot)
}

#[inline]
fn solve_linear_3x3(a: [[f32; 3]; 3], b: [f32; 3]) -> Option<[f32; 3]> {
    let det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    if det.abs() < 1e-12 || !det.is_finite() {
        return None;
    }
    let inv_det = 1.0 / det;
    let d0 = b[0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (b[1] * a[2][2] - a[1][2] * b[2])
        + a[0][2] * (b[1] * a[2][1] - a[1][1] * b[2]);
    let d1 = a[0][0] * (b[1] * a[2][2] - a[1][2] * b[2])
        - b[0] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * b[2] - b[1] * a[2][0]);
    let d2 = a[0][0] * (a[1][1] * b[2] - b[1] * a[2][1])
        - a[0][1] * (a[1][0] * b[2] - b[1] * a[2][0])
        + b[0] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    Some([d0 * inv_det, d1 * inv_det, d2 * inv_det])
}

/// Deterministic `HotZeroHeap` multi-band botanical leaf EMF surface spectrum.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct LeafEmfSurfaceSpectrum {
    /// `[c0, c1, c2, tau_vis]`: Jakob-Hanika visible (380-780 nm) basis + diffuse PAR transmittance.
    pub e0_visible_basis: [f32; 4],
    /// `[uv_350_reflectance, nir_850_plateau_albedo, swir_1600_hydration_refl, lwir_emissivity_packed_dt]`.
    pub e1_bio_optical: [f32; 4],
    /// `[q_over_i, u_over_i, alpha_l_db_m, alpha_c_db_m]`.
    pub e2_polarimetric_rf: [f32; 4],
}

impl LeafEmfSurfaceSpectrum {
    pub const EPISTEMIC_SOURCE_CLASS: crate::spectral::EmfEpistemicSourceClass =
        crate::spectral::EmfEpistemicSourceClass::ConstitutiveBiophysicalModel;
    pub const BAND_VALIDITY_MASK: crate::spectral::EmfBandValidityMask =
        crate::spectral::EmfBandValidityMask::ALL_BIOPHYSICAL;

    /// Synthesizes a multi-band EMF surface spectrum purely from biophysical leaf traits and illumination geometry.
    pub fn synthesize(
        params: &LeafOpticalBiophysicsParams,
        incidence_rad: f32,
        polarization_azimuth_rad: f32,
    ) -> Self {
        let n_layers = params.structure_n.clamp(1.0, 4.0);
        let s_meso = 0.57 * n_layers;
        let n_cuticle = params.cuticle_ior.clamp(1.05, 2.0);
        let r0 = ((n_cuticle - 1.0) / (n_cuticle + 1.0)).powi(2);
        let r_surf = (r0 + 0.025 * (n_cuticle - 1.0)).clamp(0.01, 0.35);

        let cab = params.chlorophyll_ab_ug_cm2.max(0.0);
        let cxc = params.carotenoid_ug_cm2.max(0.0);
        let canth = params.anthocyanin_ug_cm2.max(0.0);
        let cw = params.equivalent_water_cm.max(0.0);
        let cm = params.dry_matter_g_cm2.max(0.0);

        const VIS_LAMBDAS: [f32; 6] = [440.0, 480.0, 550.0, 600.0, 650.0, 680.0];
        const VIS_WEIGHTS: [f32; 6] = [1.0, 0.8, 2.0, 0.8, 1.0, 2.0];
        const K_AB: [f32; 6] = [0.32, 0.16, 0.042, 0.085, 0.19, 0.38];
        const K_XC: [f32; 6] = [0.24, 0.20, 0.015, 0.002, 0.0, 0.0];
        const K_ANTH: [f32; 6] = [0.04, 0.06, 0.16, 0.03, 0.004, 0.002];
        const K_M: [f32; 6] = [15.0, 11.0, 8.0, 6.5, 5.5, 5.0];
        const K_W: [f32; 6] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.005];

        let mut ata = [[0.0f32; 3]; 3];
        let mut atb = [0.0f32; 3];
        let mut tau_sum = 0.0f32;
        let mut r550_diff = 0.15f32;

        for idx in 0..6 {
            let k_tot = cab * K_AB[idx]
                + cxc * K_XC[idx]
                + canth * K_ANTH[idx]
                + cm * K_M[idx]
                + cw * K_W[idx];
            let (r_band, t_band) = airy_stokes_leaf_band(s_meso, k_tot, r_surf);
            tau_sum += t_band;
            if idx == 2 {
                r550_diff = r_band;
            }

            let r_clamped = r_band.clamp(0.005, 0.995);
            let f_target = (2.0 * r_clamped - 1.0) / (2.0 * (r_clamped * (1.0 - r_clamped)).sqrt());
            let u = crate::spectral::normalize_wavelength(VIS_LAMBDAS[idx]);
            let phi = [u * u, u, 1.0];
            let w = VIS_WEIGHTS[idx];
            for r in 0..3 {
                atb[r] += w * phi[r] * f_target;
                for c in 0..3 {
                    ata[r][c] += w * phi[r] * phi[c];
                }
            }
        }
        ata[0][0] += 1e-5;
        ata[1][1] += 1e-5;
        ata[2][2] += 1e-5;
        let vis_coeffs = solve_linear_3x3(ata, atb).unwrap_or([0.0, 0.0, -1.2]);
        let tau_vis = (tau_sum / 6.0).clamp(0.0, 0.95);

        let k_uv = cab * 0.14 + cxc * 0.12 + canth * 0.10 + cm * 220.0;
        let (uv_350_reflectance, _) = airy_stokes_leaf_band(s_meso, k_uv, r_surf);

        let k_nir = cm * 6.8 + cw * 0.05 + 0.003;
        let (nir_850_plateau_albedo, _) = airy_stokes_leaf_band(s_meso, k_nir, r_surf);

        let k_swir = cw * 110.0 + cm * 12.0;
        let (swir_1600_hydration_refl, _) = airy_stokes_leaf_band(s_meso, k_swir, r_surf);

        let hydration_norm = (cw / 0.025).clamp(0.0, 1.0);
        let lwir_emissivity =
            (0.945 + 0.038 * hydration_norm - 0.025 * (n_cuticle - 1.4).max(0.0)).clamp(0.90, 0.99);
        let lwir_emissivity_packed_dt =
            pack_lwir_emissivity_dt(lwir_emissivity, params.leaf_temp_offset_k);

        // Brewster / Fresnel waxy cuticle linear Stokes ratios (verified Q^2 + U^2 <= I^2)
        let cos_i = incidence_rad.cos().clamp(0.0, 1.0);
        let sin_i_sq = (1.0 - cos_i * cos_i).max(0.0);
        let cos_t = (1.0 - sin_i_sq / (n_cuticle * n_cuticle)).max(0.0).sqrt();
        let rs_den = (cos_i + n_cuticle * cos_t).max(1e-6);
        let rp_den = (n_cuticle * cos_i + cos_t).max(1e-6);
        let r_s_pol = ((cos_i - n_cuticle * cos_t) / rs_den).powi(2);
        let r_p_pol = ((n_cuticle * cos_i - cos_t) / rp_den).powi(2);

        let roughness = params.cuticle_roughness.clamp(0.0, 1.0);
        let w_spec = (1.0 - 0.65 * roughness).clamp(0.15, 1.0);
        let i_spec = 0.5 * (r_s_pol + r_p_pol);
        let q_spec = 0.5 * (r_s_pol - r_p_pol).max(0.0);
        let i_tot = (w_spec * i_spec + r550_diff * 0.35).max(1e-6);
        let dolp = ((w_spec * q_spec) / i_tot).clamp(0.0, 1.0);

        let two_phi = 2.0 * polarization_azimuth_rad;
        let mut q_over_i = dolp * two_phi.cos();
        let mut u_over_i = dolp * two_phi.sin();
        let pol_sq = q_over_i * q_over_i + u_over_i * u_over_i;
        if pol_sq > 1.0 {
            let inv_norm = 1.0 / pol_sq.sqrt();
            q_over_i *= inv_norm;
            u_over_i *= inv_norm;
        }

        // L-band (1.26 GHz) & C-band (5.30 GHz) vegetation water-cloud RF attenuation (dB/m)
        let water_kg_m2 = cw * 10.0;
        let dry_kg_m2 = cm * 10.0;
        let alpha_l_db_m = (2.65 * water_kg_m2 + 0.32 * dry_kg_m2).max(0.0);
        let alpha_c_db_m = (24.5 * water_kg_m2 + 1.85 * dry_kg_m2).max(0.0);

        Self {
            e0_visible_basis: [vis_coeffs[0], vis_coeffs[1], vis_coeffs[2], tau_vis],
            e1_bio_optical: [
                uv_350_reflectance,
                nir_850_plateau_albedo,
                swir_1600_hydration_refl,
                lwir_emissivity_packed_dt,
            ],
            e2_polarimetric_rf: [q_over_i, u_over_i, alpha_l_db_m, alpha_c_db_m],
        }
    }

    #[inline]
    pub const fn visible_coeffs(&self) -> crate::spectral::JakobHanikaCoeffs {
        crate::spectral::JakobHanikaCoeffs::new(
            self.e0_visible_basis[0],
            self.e0_visible_basis[1],
            self.e0_visible_basis[2],
        )
    }

    #[inline]
    pub fn evaluate_visible_reflectance(&self, lambda_nm: f32) -> f32 {
        crate::spectral::evaluate_spectral_reflectance(&self.visible_coeffs(), lambda_nm)
    }

    #[inline]
    pub const fn par_transmittance(&self) -> f32 {
        self.e0_visible_basis[3]
    }

    #[inline]
    pub fn lwir_emissivity_and_dt(&self) -> (f32, f32) {
        unpack_lwir_emissivity_dt(self.e1_bio_optical[3])
    }

    #[inline]
    pub fn linear_polarization_degree(&self) -> f32 {
        (self.e2_polarimetric_rf[0] * self.e2_polarimetric_rf[0]
            + self.e2_polarimetric_rf[1] * self.e2_polarimetric_rf[1])
            .sqrt()
    }

    #[inline]
    pub fn with_physiological_override_8b(self, packed_override: [u16; 4]) -> Self {
        let (e0_visible_basis, e1_bio_optical) = apply_physiological_override_8b(
            self.e0_visible_basis,
            self.e1_bio_optical,
            packed_override,
        );
        Self {
            e0_visible_basis,
            e1_bio_optical,
            e2_polarimetric_rf: self.e2_polarimetric_rf,
        }
    }

    #[inline]
    pub const fn validate_standpoint(
        required_bands: crate::spectral::EmfBandValidityMask,
    ) -> Result<(), crate::spectral::EpistemicBandViolation> {
        crate::spectral::validate_standpoint_epistemic_admission(
            Self::EPISTEMIC_SOURCE_CLASS,
            Self::BAND_VALIDITY_MASK,
            required_bands,
        )
    }
}

/// Packs normalized `[drought, anthocyanin, fire_scorch]` in `[0.0, 1.0]` and stomatal `delta_t_k` into `[u16; 4]`.
#[inline]
pub fn pack_physiological_override_8b(
    drought: f32,
    anthocyanin: f32,
    fire_scorch: f32,
    delta_t_k: f32,
) -> [u16; 4] {
    let quant_u16 = |x: f32| (x.clamp(0.0, 1.0) * 65535.0).round() as u16;
    let dt_i16 = (delta_t_k / 0.01).round().clamp(-32768.0, 32767.0) as i16;
    [
        quant_u16(drought),
        quant_u16(anthocyanin),
        quant_u16(fire_scorch),
        dt_i16 as u16,
    ]
}

/// Analytically perturbs `E0/E1` leaf surface EMF channels from an 8-byte `IOVR` physiological override
/// (`[drought_u16, anthocyanin_u16, fire_scorch_u16, stomatal_dt_centi_k_i16]`) prior to `EMF -> RGBA` projection.
#[inline]
pub fn apply_physiological_override_8b(
    e0: [f32; 4],
    e1: [f32; 4],
    packed_override: [u16; 4],
) -> ([f32; 4], [f32; 4]) {
    if packed_override == [0, 0, 0, 0] {
        return (e0, e1);
    }

    let drought = (packed_override[0] as f32) / 65535.0;
    let antho = (packed_override[1] as f32) / 65535.0;
    let scorch = (packed_override[2] as f32) / 65535.0;
    let delta_t_stomatal = (packed_override[3] as i16) as f32 * 0.01;

    const DRY_TAN: [f32; 3] = [0.0, 0.9, -1.2];
    const ANTHO_RED: [f32; 3] = [-1.0, 2.5, -2.1];
    const CHAR_SOOT: [f32; 3] = [0.0, 0.25, -2.8];

    let lerp3 = |a: [f32; 3], b: [f32; 3], t: f32| -> [f32; 3] {
        [
            a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t,
        ]
    };

    let c_drought = lerp3([e0[0], e0[1], e0[2]], DRY_TAN, drought);
    let c_antho = lerp3(c_drought, ANTHO_RED, antho * (1.0 - 0.5 * scorch));
    let c_final = lerp3(c_antho, CHAR_SOOT, scorch);

    let tau_vis = (e0[3].clamp(0.0, 1.0)
        * (1.0 + 0.25 * drought)
        * (1.0 - 0.35 * antho)
        * (1.0 - 0.85 * scorch))
        .clamp(0.0, 0.95);

    let uv = (e1[0] * (1.0 - 0.25 * antho) * (1.0 - 0.55 * scorch)
        + 0.03 * drought * (1.0 - scorch))
        .clamp(0.0, 1.0);
    let nir =
        (e1[1] * (1.0 - 0.18 * drought) * (1.0 - 0.82 * scorch) + 0.04 * scorch).clamp(0.0, 1.0);
    let swir_dry = (e1[2] + 0.22).min(0.62);
    let swir = ((e1[2] + (swir_dry - e1[2]) * drought) * (1.0 - 0.72 * scorch) + 0.07 * scorch)
        .clamp(0.0, 1.0);

    let (eps, dt) = unpack_lwir_emissivity_dt(e1[3]);
    let eps_new = (eps - 0.008 * drought - 0.025 * scorch).clamp(0.85, 0.995);
    let dt_new = (dt + 3.0 * drought + 8.0 * scorch + delta_t_stomatal).clamp(-32.0, 95.96875);
    let lwir_packed = pack_lwir_emissivity_dt(eps_new, dt_new);

    (
        [c_final[0], c_final[1], c_final[2], tau_vis],
        [uv, nir, swir, lwir_packed],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_leaf_murray_law_propagation() {
        let profile = LeafEconomicsProfile::eucalyptus_sclerophyll();
        let skeleton = LeafVascularSkeleton::new(profile, 1.2);

        assert!(skeleton.edge_count > 5);
        let petiole = &skeleton.edges[0];
        let midrib_apex = &skeleton.edges[4];

        // Petiole must be substantially thicker than apex due to Murray's law accumulation
        assert!(
            petiole.radius_mm > midrib_apex.radius_mm,
            "Petiole radius {} must exceed apex radius {}",
            petiole.radius_mm,
            midrib_apex.radius_mm
        );
        assert!(petiole.conductance > midrib_apex.conductance);
    }

    #[test]
    fn test_turgor_loss_wilting() {
        let profile = LeafEconomicsProfile::herbaceous_broadleaf();
        let turgid = LeafVascularSkeleton::new(profile, 1.5);
        let wilted = LeafVascularSkeleton::new(profile, 0.0);

        // Effective modulus should drop dramatically without turgor
        assert!(
            turgid.effective_elastic_modulus_mpa() > wilted.effective_elastic_modulus_mpa() * 10.0
        );

        // Wilted leaf droop angle must be significantly higher
        let droop_turgid = turgid.evaluate_droop_angle(1.0);
        let droop_wilted = wilted.evaluate_droop_angle(1.0);
        assert!(
            droop_wilted > droop_turgid,
            "Wilted droop {} must exceed turgid droop {}",
            droop_wilted,
            droop_turgid
        );
    }

    #[test]
    fn test_leaf_optical_biophysics_coupling_from_lma_and_turgor() {
        let euc_turgid =
            LeafVascularSkeleton::new(LeafEconomicsProfile::eucalyptus_sclerophyll(), 1.2);
        let herb_turgid =
            LeafVascularSkeleton::new(LeafEconomicsProfile::herbaceous_broadleaf(), 1.5);
        let herb_wilted =
            LeafVascularSkeleton::new(LeafEconomicsProfile::herbaceous_broadleaf(), 0.0);

        let p_euc = euc_turgid.optical_biophysics();
        let p_herb = herb_turgid.optical_biophysics();
        let p_wilted = herb_wilted.optical_biophysics();

        assert!(p_euc.dry_matter_g_cm2 > p_herb.dry_matter_g_cm2);
        assert!(p_euc.structure_n > p_herb.structure_n);
        assert!(p_euc.cuticle_ior > p_herb.cuticle_ior);
        assert!(p_herb.equivalent_water_cm > p_wilted.equivalent_water_cm);
        assert!(p_herb.leaf_temp_offset_k < 0.0);
        assert!(p_wilted.leaf_temp_offset_k > 0.0);
    }

    #[test]
    fn test_leaf_emf_visible_red_edge_swir_and_lwir_physics() {
        for profile in [
            LeafEconomicsProfile::herbaceous_broadleaf(),
            LeafEconomicsProfile::eucalyptus_sclerophyll(),
            LeafEconomicsProfile::monocot_grass(),
        ] {
            let skeleton = LeafVascularSkeleton::new(profile, 1.35);
            let spec = skeleton.synthesize_emf_surface_spectrum(0.95, 0.25);

            for lambda in (380..=780).step_by(10) {
                let r = spec.evaluate_visible_reflectance(lambda as f32);
                assert!(r >= 0.0 && r <= 1.0, "Visible R out of bounds at {lambda}");
            }

            let r_440 = spec.evaluate_visible_reflectance(440.0);
            let r_550 = spec.evaluate_visible_reflectance(550.0);
            let r_680 = spec.evaluate_visible_reflectance(680.0);
            assert!(
                r_550 > r_440 && r_550 > r_680,
                "Green 550nm peak ({r_550}) must exceed 440nm ({r_440}) and 680nm trough ({r_680})"
            );
            assert!(spec.par_transmittance() > 0.0 && spec.par_transmittance() < 0.5);
            assert!(r_550 + spec.par_transmittance() <= 1.0);

            let nir = spec.e1_bio_optical[1];
            assert!(
                (0.45..=0.525).contains(&nir) && nir > r_680 * 3.0,
                "NIR 850nm plateau ({nir}) must exhibit red-edge jump over 680nm ({r_680})"
            );

            let (eps, dt_k) = spec.lwir_emissivity_and_dt();
            assert!((0.90..=0.99).contains(&eps));
            assert!(
                dt_k < 0.0,
                "Transpiring turgid leaf must cool below air: {dt_k}"
            );
        }

        // Higher mesophyll structure_n drives higher NIR plateau albedo
        let mut p_low_n = LeafOpticalBiophysicsParams::from_economics_and_turgor(
            &LeafEconomicsProfile::herbaceous_broadleaf(),
            1.5,
        );
        let mut p_high_n = p_low_n;
        p_low_n.structure_n = 1.15;
        p_high_n.structure_n = 2.60;
        let s_low_n = LeafEmfSurfaceSpectrum::synthesize(&p_low_n, 0.5, 0.0);
        let s_high_n = LeafEmfSurfaceSpectrum::synthesize(&p_high_n, 0.5, 0.0);
        assert!(s_high_n.e1_bio_optical[1] > s_low_n.e1_bio_optical[1]);

        // Drought water loss raises SWIR 1600nm reflectance and lowers RF attenuation
        let turgid = LeafVascularSkeleton::new(LeafEconomicsProfile::herbaceous_broadleaf(), 1.5)
            .synthesize_emf_surface_spectrum(0.5, 0.0);
        let wilted = LeafVascularSkeleton::new(LeafEconomicsProfile::herbaceous_broadleaf(), 0.0)
            .synthesize_emf_surface_spectrum(0.5, 0.0);
        assert!(wilted.e1_bio_optical[2] > turgid.e1_bio_optical[2]);
        assert!(turgid.e2_polarimetric_rf[3] > turgid.e2_polarimetric_rf[2]);
        assert!(turgid.e2_polarimetric_rf[2] > wilted.e2_polarimetric_rf[2]);
        assert!(turgid.e2_polarimetric_rf[3] > wilted.e2_polarimetric_rf[3]);
    }

    #[test]
    fn test_brewster_stokes_polarimetric_realizability() {
        let params = LeafOpticalBiophysicsParams::from_economics_and_turgor(
            &LeafEconomicsProfile::eucalyptus_sclerophyll(),
            1.4,
        );
        let brewster_angle = params.cuticle_ior.atan();
        let normal_spec = LeafEmfSurfaceSpectrum::synthesize(&params, 0.0, 0.0);
        let brewster_spec = LeafEmfSurfaceSpectrum::synthesize(&params, brewster_angle, 0.0);

        assert!(normal_spec.linear_polarization_degree() < 1e-4);
        assert!(brewster_spec.linear_polarization_degree() > 0.15);

        for deg in (0..=88).step_by(4) {
            let theta = (deg as f32).to_radians();
            for az_deg in (0..=180).step_by(15) {
                let phi = (az_deg as f32).to_radians();
                let spec = LeafEmfSurfaceSpectrum::synthesize(&params, theta, phi);
                let q = spec.e2_polarimetric_rf[0];
                let u = spec.e2_polarimetric_rf[1];
                let q2_u2 = q * q + u * u;
                assert!(
                    q2_u2 <= 1.0 + 1e-6,
                    "Stokes realizability violated at theta={deg}, phi={az_deg}: Q^2+U^2={q2_u2}"
                );
            }
        }
    }

    #[test]
    fn test_physiological_override_8b_perturbations() {
        let base = LeafVascularSkeleton::new(LeafEconomicsProfile::herbaceous_broadleaf(), 1.5)
            .synthesize_emf_surface_spectrum(0.7, 0.2);

        // Zero override is exact identity
        let (id_e0, id_e1) =
            apply_physiological_override_8b(base.e0_visible_basis, base.e1_bio_optical, [0; 4]);
        assert_eq!(id_e0, base.e0_visible_basis);
        assert_eq!(id_e1, base.e1_bio_optical);

        // Drought lifts 680nm reflectance, raises SWIR reflectance, and warms leaf delta-T
        let drought_ovr = pack_physiological_override_8b(0.9, 0.0, 0.0, 2.5);
        let drought = base.with_physiological_override_8b(drought_ovr);
        assert!(
            drought.evaluate_visible_reflectance(680.0) > base.evaluate_visible_reflectance(680.0)
        );
        assert!(drought.e1_bio_optical[2] > base.e1_bio_optical[2]);
        let (_, dt_base) = base.lwir_emissivity_and_dt();
        let (_, dt_drought) = drought.lwir_emissivity_and_dt();
        assert!(dt_drought > dt_base + 4.5);

        // Autumn anthocyanin suppresses 550nm green peak relative to 680nm red
        let antho_ovr = pack_physiological_override_8b(0.0, 1.0, 0.0, 0.0);
        let autumn = base.with_physiological_override_8b(antho_ovr);
        assert!(
            autumn.evaluate_visible_reflectance(550.0) < base.evaluate_visible_reflectance(550.0)
        );
        assert!(
            autumn.evaluate_visible_reflectance(680.0) > autumn.evaluate_visible_reflectance(550.0)
        );

        // Fire scorch darkens visible albedo and collapses NIR plateau & PAR transmittance
        let scorch_ovr = pack_physiological_override_8b(0.0, 0.0, 1.0, 6.0);
        let scorched = base.with_physiological_override_8b(scorch_ovr);
        assert!(scorched.evaluate_visible_reflectance(550.0) < 0.08);
        assert!(scorched.par_transmittance() < base.par_transmittance() * 0.25);
        assert!(scorched.e1_bio_optical[1] < 0.15);

        // Constitutive leaf spectrum passes scientific NDVI/SWIR/LWIR/RF standpoints
        assert_eq!(
            LeafEmfSurfaceSpectrum::validate_standpoint(
                crate::spectral::EmfBandValidityMask::NDVI
                    | crate::spectral::EmfBandValidityMask::SWIR_HYDRATION
                    | crate::spectral::EmfBandValidityMask::LWIR_THERMAL
                    | crate::spectral::EmfBandValidityMask::RF_ATTENUATION
                    | crate::spectral::EmfBandValidityMask::STOKES_POLARIMETRIC
            ),
            Ok(())
        );
    }
}
