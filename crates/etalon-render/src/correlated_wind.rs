//! `WP-SOTA-16` Unified `CorrelatedWindField` GPU ABI & 6-Coupling Physics Substrate.
//!
//! Byte layouts match `vibe::puppeteer::abi`, `V1.9-V1.3-RECONCILIATION-BRIDGE.md`
//! §§6.3–6.4, and `shaders/wind_field.wgsl` byte-for-byte.
//!
//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

use core::mem::{align_of, size_of};
use serde::{Deserialize, Serialize};

pub const WIND_FIELD_WGSL: &str = include_str!("shaders/wind_field.wgsl");
pub const MAX_ACTIVE_WIND_ENVELOPES: usize = 16;
pub const FLUTTER_ENERGY_COHORT_SLOTS: usize = 16;
pub const FLUTTER_ENERGY_UJ_PER_JOULE: f64 = 1_000_000.0;
pub const MAX_WIND_GRID_CELLS: usize = 16_777_216;
pub const AMBIENT_TEMP_MIN_K: f32 = 150.0;
pub const AMBIENT_TEMP_MAX_K: f32 = 400.0;
pub const MIN_CONVECTIVE_H_W_M2_K: f32 = 1.0;
pub const MAX_CONVECTIVE_H_W_M2_K: f32 = 250.0;
pub const AIR_DENSITY_KG_M3: f32 = 1.225;
pub const AIR_SPECIFIC_HEAT_J_KG_K: f32 = 1005.0;
pub const PSYCHROMETRIC_GAMMA_PA_K: f32 = 66.5;
pub const GRAVITY_M_S2: f32 = 9.80665;
pub const ALL_COHORTS_MASK: u32 = 0xFFFF_FFFF;
pub const DIRECTION_MODE_AURA: u32 = 0;
pub const DIRECTION_MODE_PULSE: u32 = 1;

fn all_finite4(v: [f32; 4]) -> bool {
    v.iter().all(|x| x.is_finite())
}

fn vec3_len(v: [f32; 3]) -> f32 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// Unified correlated atmospheric pressure & wind field uniform (`48 B`, align 16).
#[repr(C, align(16))]
#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Serialize,
    Deserialize,
    bytemuck::Pod,
    bytemuck::Zeroable,
)]
pub struct FluidPressureFieldGpu {
    pub cell_origin: [f32; 4], // xyz = world origin (m), w = ambient_temp_k [150, 400]
    pub cell_dimensions: [f32; 4], // xyz = cell size (m, > 0), w = relative_humidity [0, 1]
    pub grid_resolution: [u32; 4], // [Nx, Ny, Nz, sim_tick_low32]
}

const _: () =
    assert!(size_of::<FluidPressureFieldGpu>() == 48 && align_of::<FluidPressureFieldGpu>() == 16);

impl FluidPressureFieldGpu {
    pub const BYTE_LEN: usize = 48;

    pub fn validate(&self) -> Result<(), String> {
        if !all_finite4(self.cell_origin) || !all_finite4(self.cell_dimensions) {
            return Err("FluidPressureFieldGpu contains non-finite float".into());
        }
        if self.cell_dimensions[0] <= 0.0
            || self.cell_dimensions[1] <= 0.0
            || self.cell_dimensions[2] <= 0.0
        {
            return Err("FluidPressureFieldGpu.cell_dimensions xyz must be strictly > 0".into());
        }
        if !(AMBIENT_TEMP_MIN_K..=AMBIENT_TEMP_MAX_K).contains(&self.cell_origin[3]) {
            return Err(format!(
                "ambient_temp_k {} out of [150, 400] K",
                self.cell_origin[3]
            ));
        }
        if !(0.0..=1.0).contains(&self.cell_dimensions[3]) {
            return Err(format!(
                "relative_humidity {} out of [0, 1]",
                self.cell_dimensions[3]
            ));
        }
        let _ = self.cell_count()?;
        Ok(())
    }

    pub fn cell_count(&self) -> Result<usize, String> {
        let [nx, ny, nz, _] = self.grid_resolution;
        if nx == 0 || ny == 0 || nz == 0 {
            return Err("FluidPressureFieldGpu.grid_resolution dimensions must be >= 1".into());
        }
        let count = (nx as usize)
            .checked_mul(ny as usize)
            .and_then(|xy| xy.checked_mul(nz as usize))
            .ok_or_else(|| "FluidPressureFieldGpu grid cell count overflow".to_string())?;
        if count > MAX_WIND_GRID_CELLS {
            return Err(format!(
                "FluidPressureFieldGpu cell count {count} > {MAX_WIND_GRID_CELLS}"
            ));
        }
        Ok(count)
    }

    pub fn ambient_temp_k(&self) -> f32 {
        self.cell_origin[3]
    }

    pub fn relative_humidity(&self) -> f32 {
        self.cell_dimensions[3]
    }
}

/// Compact reduced-order Puppeteer direction envelope (`64 B`, align 16, max 16 active).
#[repr(C, align(16))]
#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Serialize,
    Deserialize,
    bytemuck::Pod,
    bytemuck::Zeroable,
)]
pub struct InstructiveDirectionEnvelopeGpu {
    pub origin_and_radius: [f32; 4], // xyz = focus (m), w = influence radius (m, > 0)
    pub wind_vector_and_gust: [f32; 4], // xyz = macro airflow u(x,t) (m/s), w = pressure_trough_pa
    pub time_bounds_and_phase: [f32; 4], // [start_s, duration_s, turbulence_intensity, moisture_flux_bias]
    pub cohort_mask_and_flags: [u32; 4], // [target_cohort_id, mode (0=aura|1=pulse), instrument_id, flags]
}

const _: () = assert!(
    size_of::<InstructiveDirectionEnvelopeGpu>() == 64
        && align_of::<InstructiveDirectionEnvelopeGpu>() == 16
);

impl InstructiveDirectionEnvelopeGpu {
    pub const BYTE_LEN: usize = 64;

    pub fn validate(&self) -> Result<(), String> {
        if !all_finite4(self.origin_and_radius)
            || !all_finite4(self.wind_vector_and_gust)
            || !all_finite4(self.time_bounds_and_phase)
        {
            return Err("InstructiveDirectionEnvelopeGpu contains non-finite float".into());
        }
        if self.origin_and_radius[3] <= 0.0 {
            return Err("InstructiveDirectionEnvelopeGpu influence radius must be > 0".into());
        }
        if self.time_bounds_and_phase[0] < 0.0 || self.time_bounds_and_phase[1] <= 0.0 {
            return Err(
                "InstructiveDirectionEnvelopeGpu requires start_s >= 0 and duration_s > 0".into(),
            );
        }
        if self.time_bounds_and_phase[2] < 0.0 {
            return Err("InstructiveDirectionEnvelopeGpu turbulence_intensity must be >= 0".into());
        }
        let mode = self.cohort_mask_and_flags[1];
        if mode != DIRECTION_MODE_AURA && mode != DIRECTION_MODE_PULSE {
            return Err(format!(
                "InstructiveDirectionEnvelopeGpu invalid mode {mode}"
            ));
        }
        Ok(())
    }
}

pub fn validate_direction_envelopes(
    envelopes: &[InstructiveDirectionEnvelopeGpu],
) -> Result<(), String> {
    if envelopes.len() > MAX_ACTIVE_WIND_ENVELOPES {
        return Err(format!(
            "Active wind envelope count {} > {MAX_ACTIVE_WIND_ENVELOPES}",
            envelopes.len()
        ));
    }
    for (idx, env) in envelopes.iter().enumerate() {
        env.validate()
            .map_err(|e| format!("envelope[{idx}]: {e}"))?;
    }
    Ok(())
}

/// 64-byte extension appended to `AtmosphereUniform` (`32 B -> 96 B`, zero extra bindings).
#[repr(C, align(16))]
#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Serialize,
    Deserialize,
    bytemuck::Pod,
    bytemuck::Zeroable,
)]
pub struct AtmosphereWindExtensionGpu {
    pub wind_origin_temp: [f32; 4], // xyz = grid world origin (m), w = ambient_temp_k
    pub wind_dims_rh: [f32; 4],     // xyz = grid world extent (m), w = relative_humidity [0, 1]
    pub wind_vel_gust: [f32; 4],    // xyz = macro wind u (m/s), w = turbulence_intensity
    pub wind_time_press: [f32; 4],  // [sim_time_s, pressure_trough_pa, buoyancy_scale, flags]
}

const _: () = assert!(
    size_of::<AtmosphereWindExtensionGpu>() == 64 && align_of::<AtmosphereWindExtensionGpu>() == 16
);

impl AtmosphereWindExtensionGpu {
    pub const BYTE_LEN: usize = 64;

    pub fn from_field(
        field: &FluidPressureFieldGpu,
        macro_wind_m_s: [f32; 3],
        turbulence: f32,
        sim_time_s: f32,
        pressure_trough_pa: f32,
        buoyancy_scale: f32,
    ) -> Result<Self, String> {
        field.validate()?;
        let ext = Self {
            wind_origin_temp: field.cell_origin,
            wind_dims_rh: [
                field.cell_dimensions[0] * field.grid_resolution[0] as f32,
                field.cell_dimensions[1] * field.grid_resolution[1] as f32,
                field.cell_dimensions[2] * field.grid_resolution[2] as f32,
                field.cell_dimensions[3],
            ],
            wind_vel_gust: [
                macro_wind_m_s[0],
                macro_wind_m_s[1],
                macro_wind_m_s[2],
                turbulence,
            ],
            wind_time_press: [sim_time_s, pressure_trough_pa, buoyancy_scale, 0.0],
        };
        ext.validate()?;
        Ok(ext)
    }

    pub fn validate(&self) -> Result<(), String> {
        if !all_finite4(self.wind_origin_temp)
            || !all_finite4(self.wind_dims_rh)
            || !all_finite4(self.wind_vel_gust)
            || !all_finite4(self.wind_time_press)
        {
            return Err("AtmosphereWindExtensionGpu contains non-finite float".into());
        }
        if !(AMBIENT_TEMP_MIN_K..=AMBIENT_TEMP_MAX_K).contains(&self.wind_origin_temp[3]) {
            return Err("AtmosphereWindExtensionGpu ambient_temp_k out of [150, 400] K".into());
        }
        if self.wind_dims_rh[0] <= 0.0 || self.wind_dims_rh[1] <= 0.0 || self.wind_dims_rh[2] <= 0.0
        {
            return Err("AtmosphereWindExtensionGpu world extent xyz must be > 0".into());
        }
        if !(0.0..=1.0).contains(&self.wind_dims_rh[3]) {
            return Err("AtmosphereWindExtensionGpu relative_humidity out of [0, 1]".into());
        }
        if self.wind_vel_gust[3] < 0.0
            || self.wind_time_press[0] < 0.0
            || self.wind_time_press[2] < 0.0
        {
            return Err(
                "AtmosphereWindExtensionGpu requires turbulence, sim_time_s, buoyancy_scale >= 0"
                    .into(),
            );
        }
        Ok(())
    }
}

/// Compact 64-byte per-cohort foliar flutter kinetic energy readback (`16 * u32` in uJ).
#[repr(C, align(16))]
#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    Serialize,
    Deserialize,
    bytemuck::Pod,
    bytemuck::Zeroable,
)]
pub struct FlutterEnergyReadbackGpu {
    pub cohort_energy_uj: [u32; FLUTTER_ENERGY_COHORT_SLOTS],
}

const _: () = assert!(
    size_of::<FlutterEnergyReadbackGpu>() == 64 && align_of::<FlutterEnergyReadbackGpu>() == 16
);

impl FlutterEnergyReadbackGpu {
    pub const BYTE_LEN: usize = 64;

    pub fn validate(&self) -> Result<(), String> {
        Ok(())
    }

    pub fn accumulate_joules(&mut self, cohort_slot: usize, energy_j: f32) -> Result<(), String> {
        if cohort_slot >= FLUTTER_ENERGY_COHORT_SLOTS {
            return Err(format!(
                "cohort_slot {cohort_slot} >= {FLUTTER_ENERGY_COHORT_SLOTS}"
            ));
        }
        if !energy_j.is_finite() || energy_j < 0.0 {
            return Err(format!(
                "flutter energy_j must be finite >= 0, got {energy_j}"
            ));
        }
        let add_uj = (f64::from(energy_j) * FLUTTER_ENERGY_UJ_PER_JOULE)
            .round()
            .clamp(0.0, f64::from(u32::MAX)) as u32;
        self.cohort_energy_uj[cohort_slot] =
            self.cohort_energy_uj[cohort_slot].saturating_add(add_uj);
        Ok(())
    }

    pub fn energy_joules(&self, cohort_slot: usize) -> Option<f64> {
        self.cohort_energy_uj
            .get(cohort_slot)
            .map(|&uj| f64::from(uj) / FLUTTER_ENERGY_UJ_PER_JOULE)
    }

    pub fn total_energy_joules(&self) -> f64 {
        self.cohort_energy_uj
            .iter()
            .map(|&uj| f64::from(uj) / FLUTTER_ENERGY_UJ_PER_JOULE)
            .sum()
    }
}

/// Coupling 1: Cylindrical flexural rigidity `EI = E * (pi / 4) * r^4` (N * m^2).
pub fn flexural_rigidity_ei(youngs_modulus_pa: f32, radius_m: f32) -> Result<f32, String> {
    if !youngs_modulus_pa.is_finite()
        || youngs_modulus_pa <= 0.0
        || !radius_m.is_finite()
        || radius_m <= 0.0
    {
        return Err("youngs_modulus_pa and radius_m must be finite and > 0".into());
    }
    let r2 = f64::from(radius_m) * f64::from(radius_m);
    let ei = f64::from(youngs_modulus_pa) * core::f64::consts::FRAC_PI_4 * r2 * r2;
    if !ei.is_finite() || ei <= 0.0 {
        return Err("flexural_rigidity_ei overflow/underflow".into());
    }
    Ok(ei as f32)
}

/// Coupling 1: Downstream phase lag `tau_c = (x_c . u_hat) / (|u| + 0.25)` (s).
pub fn wind_phase_lag_s(cohort_pos_m: [f32; 3], wind_vel_m_s: [f32; 3]) -> f32 {
    let speed = vec3_len(wind_vel_m_s);
    if !speed.is_finite() || speed <= 1.0e-6 {
        return 0.0;
    }
    let proj = (cohort_pos_m[0] * wind_vel_m_s[0]
        + cohort_pos_m[1] * wind_vel_m_s[1]
        + cohort_pos_m[2] * wind_vel_m_s[2])
        / speed;
    proj / (speed + 0.25)
}

/// Coupling 1: Aerodynamic drag load `w_d = 0.5 * rho_a * C_d * D * |u_rel| * u_rel` (N/m).
pub fn aerodynamic_drag_load_n_m(
    air_density_kg_m3: f32,
    drag_coeff: f32,
    diameter_m: f32,
    rel_wind_m_s: [f32; 3],
) -> [f32; 3] {
    let speed = vec3_len(rel_wind_m_s);
    if !speed.is_finite() {
        return [0.0; 3];
    }
    let coeff =
        0.5 * air_density_kg_m3.max(0.0) * drag_coeff.max(0.0) * diameter_m.max(0.0) * speed;
    [
        rel_wind_m_s[0] * coeff,
        rel_wind_m_s[1] * coeff,
        rel_wind_m_s[2] * coeff,
    ]
}

/// Coupling 2: Mixed natural + forced convective heat transfer `h_c(u)` in `[h_min, 250]`.
pub fn convective_heat_transfer_h(
    surface_temp_k: f32,
    ambient_temp_k: f32,
    wind_speed_m_s: f32,
    h_min: f32,
) -> f32 {
    if !surface_temp_k.is_finite() || !ambient_temp_k.is_finite() || !wind_speed_m_s.is_finite() {
        return MIN_CONVECTIVE_H_W_M2_K;
    }
    let h_nat = 1.31 * (surface_temp_k - ambient_temp_k).abs().cbrt();
    let h_forced = 5.7 + 3.8 * wind_speed_m_s.max(0.0);
    let floor = if h_min.is_finite() {
        h_min.clamp(0.0, MAX_CONVECTIVE_H_W_M2_K)
    } else {
        0.0
    };
    (h_nat * h_nat + h_forced * h_forced)
        .sqrt()
        .max(floor)
        .min(MAX_CONVECTIVE_H_W_M2_K)
}

/// Coupling 2: Sensible heat flux `H = h_c(u) * (T_s - T_a)` (W/m^2).
pub fn convective_sensible_flux_w_m2(
    surface_temp_k: f32,
    ambient_temp_k: f32,
    wind_speed_m_s: f32,
    h_min: f32,
) -> f32 {
    convective_heat_transfer_h(surface_temp_k, ambient_temp_k, wind_speed_m_s, h_min)
        * (surface_temp_k - ambient_temp_k)
}

/// Coupling 2: Boussinesq free thermal buoyancy updraft `w_buoy` (m/s).
pub fn thermal_buoyancy_updraft_m_s(
    surface_temp_k: f32,
    ambient_temp_k: f32,
    plume_height_m: f32,
) -> f32 {
    if !surface_temp_k.is_finite() || !ambient_temp_k.is_finite() || !plume_height_m.is_finite() {
        return 0.0;
    }
    let dt_pos = (surface_temp_k - ambient_temp_k).max(0.0);
    let ta_safe = ambient_temp_k.clamp(AMBIENT_TEMP_MIN_K, AMBIENT_TEMP_MAX_K);
    ((GRAVITY_M_S2 * dt_pos * plume_height_m.max(0.0)) / ta_safe).sqrt()
}

/// Coupling 3: Magnus saturation vapor pressure `e_s(T)` (Pa).
pub fn magnus_saturation_vapor_pressure_pa(temp_k: f32) -> f32 {
    let tc = temp_k.clamp(AMBIENT_TEMP_MIN_K, AMBIENT_TEMP_MAX_K) - 273.15;
    610.78 * ((17.27 * tc) / (tc + 237.3).max(1.0)).exp()
}

/// Coupling 3: Wind-dependent aerodynamic resistance `r_a(u) = r_a0 / (1 + k_u * |u|)` (s/m).
pub fn aerodynamic_resistance_s_m(r_a0: f32, k_u: f32, wind_speed_m_s: f32) -> f32 {
    r_a0.max(1.0e-4) / (1.0 + k_u.max(0.0) * wind_speed_m_s.max(0.0))
}

/// Coupling 3: Jarvis stomatal / evaporative latent heat flux `LE` (W/m^2).
pub fn evaporative_latent_flux_w_m2(
    surface_temp_k: f32,
    ambient_temp_k: f32,
    relative_humidity: f32,
    wind_speed_m_s: f32,
    r_a0: f32,
    k_u: f32,
    stomatal_resistance_s_m: f32,
) -> f32 {
    let vpd = magnus_saturation_vapor_pressure_pa(surface_temp_k)
        - relative_humidity.clamp(0.0, 1.0) * magnus_saturation_vapor_pressure_pa(ambient_temp_k);
    if !vpd.is_finite() || vpd <= 0.0 {
        return 0.0;
    }
    let denom =
        aerodynamic_resistance_s_m(r_a0, k_u, wind_speed_m_s) + stomatal_resistance_s_m.max(0.0);
    ((AIR_DENSITY_KG_M3 * AIR_SPECIFIC_HEAT_J_KG_K / PSYCHROMETRIC_GAMMA_PA_K) * vpd / denom)
        .max(0.0)
}

/// Coupling 4: Semi-Lagrangian particulate/pollen/smoke advection step (m).
pub fn advect_particulate_step(
    pos_m: [f32; 3],
    wind_vel_m_s: [f32; 3],
    buoyancy_updraft_m_s: f32,
    curl_vel_m_s: [f32; 3],
    settling_vel_m_s: f32,
    dt_s: f32,
) -> [f32; 3] {
    let dt = dt_s.max(0.0);
    [
        pos_m[0] + (wind_vel_m_s[0] + curl_vel_m_s[0]) * dt,
        pos_m[1]
            + (wind_vel_m_s[1] + buoyancy_updraft_m_s + curl_vel_m_s[1] - settling_vel_m_s) * dt,
        pos_m[2] + (wind_vel_m_s[2] + curl_vel_m_s[2]) * dt,
    ]
}

/// Coupling 5: Foliar flutter kinetic energy `E_k = 0.5 * m_eff * |delta / dt|^2` (J).
pub fn flutter_kinetic_energy_j(effective_mass_kg: f32, delta_disp_m: [f32; 3], dt_s: f32) -> f32 {
    if !effective_mass_kg.is_finite()
        || effective_mass_kg <= 0.0
        || !dt_s.is_finite()
        || dt_s <= 1.0e-6
    {
        return 0.0;
    }
    let v = vec3_len(delta_disp_m) / dt_s;
    0.5 * effective_mass_kg * v * v
}

/// Coupling 5: Maps reduced flutter kinetic energy (J) to procedural `.qac` RMS amplitude.
pub fn flutter_energy_to_qac_rms(energy_j: f64, radiation_efficiency: f64) -> f32 {
    if !energy_j.is_finite() || !radiation_efficiency.is_finite() {
        return 0.0;
    }
    (energy_j.max(0.0) * radiation_efficiency.max(0.0)).sqrt() as f32
}

/// Coupling 6: Cox-Munk (1954) capillary mean-square slope variance `(sigma2_along, sigma2_cross)`.
pub fn cox_munk_slope_variance(wind_speed_m_s: f32) -> (f32, f32) {
    let u = if wind_speed_m_s.is_finite() {
        wind_speed_m_s.max(0.0)
    } else {
        0.0
    };
    (0.00316 * u, 0.003 + 0.00192 * u)
}

/// Coupling 6: Anisotropic GGX water roughness `(alpha_along, alpha_cross, alpha_iso)`.
pub fn cox_munk_anisotropic_water_roughness(
    base_roughness: f32,
    wind_speed_m_s: f32,
) -> (f32, f32, f32) {
    let base2 = base_roughness.clamp(0.02, 1.0).powi(2);
    let (s2_a, s2_c) = cox_munk_slope_variance(wind_speed_m_s);
    (
        (base2 + 2.0 * s2_a).sqrt().clamp(0.02, 1.0),
        (base2 + 2.0 * s2_c).sqrt().clamp(0.02, 1.0),
        (base2 + s2_a + s2_c).sqrt().clamp(0.02, 1.0),
    )
}

/// CPU parity reference for `wind_field.wgsl::wind_advected_curl_gust` (`dot(pos.xz, u_hat) - |u| * t`).
pub fn sample_advected_gust_wind(
    world_pos_m: [f32; 3],
    base_wind_m_s: [f32; 3],
    turbulence: f32,
    time_s: f32,
) -> [f32; 3] {
    let speed = vec3_len(base_wind_m_s);
    let turb = turbulence.max(0.0);
    if !speed.is_finite() || speed <= 1.0e-5 || !turb.is_finite() || turb <= 1.0e-5 {
        return base_wind_m_s;
    }
    let xz_len = (base_wind_m_s[0] * base_wind_m_s[0] + base_wind_m_s[2] * base_wind_m_s[2]).sqrt();
    let u_hat = if xz_len > 1.0e-5 {
        [base_wind_m_s[0] / xz_len, base_wind_m_s[2] / xz_len]
    } else {
        [1.0, 0.0]
    };
    let perp = [-u_hat[1], u_hat[0]];
    let advected = world_pos_m[0] * u_hat[0] + world_pos_m[2] * u_hat[1] - speed * time_s;
    let cross = world_pos_m[0] * perp[0] + world_pos_m[2] * perp[1];
    let pa = advected * 0.27 + cross * 0.11;
    let pb = advected * 0.61 - cross * 0.37 + world_pos_m[1] * 0.23;
    let pc = cross * 0.43 + world_pos_m[1] * 0.31 - speed * time_s * 0.35;
    let amp = speed * turb.min(2.0);
    let gl = (0.65 * pa.sin() + 0.35 * pb.cos()) * amp * 0.35;
    let cl = (0.55 * (pa * 0.85 + 1.1).cos() - 0.45 * pc.sin()) * amp * 0.22;
    let cv = (0.35 * (pb - pc).sin()) * amp * 0.14;
    [
        base_wind_m_s[0] + u_hat[0] * gl + perp[0] * cl,
        base_wind_m_s[1] + cv,
        base_wind_m_s[2] + u_hat[1] * gl + perp[1] * cl,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::offset_of;

    #[test]
    fn frozen_abi_sizes_offsets_and_wgsl_prism_validation() {
        assert_eq!(
            (
                size_of::<FluidPressureFieldGpu>(),
                align_of::<FluidPressureFieldGpu>()
            ),
            (48, 16)
        );
        assert_eq!(offset_of!(FluidPressureFieldGpu, cell_origin), 0);
        assert_eq!(offset_of!(FluidPressureFieldGpu, cell_dimensions), 16);
        assert_eq!(offset_of!(FluidPressureFieldGpu, grid_resolution), 32);

        assert_eq!(
            (
                size_of::<InstructiveDirectionEnvelopeGpu>(),
                align_of::<InstructiveDirectionEnvelopeGpu>()
            ),
            (64, 16)
        );
        assert_eq!(
            offset_of!(InstructiveDirectionEnvelopeGpu, origin_and_radius),
            0
        );
        assert_eq!(
            offset_of!(InstructiveDirectionEnvelopeGpu, wind_vector_and_gust),
            16
        );
        assert_eq!(
            offset_of!(InstructiveDirectionEnvelopeGpu, time_bounds_and_phase),
            32
        );
        assert_eq!(
            offset_of!(InstructiveDirectionEnvelopeGpu, cohort_mask_and_flags),
            48
        );

        assert_eq!(
            (
                size_of::<AtmosphereWindExtensionGpu>(),
                align_of::<AtmosphereWindExtensionGpu>()
            ),
            (64, 16)
        );
        assert_eq!(offset_of!(AtmosphereWindExtensionGpu, wind_origin_temp), 0);
        assert_eq!(offset_of!(AtmosphereWindExtensionGpu, wind_dims_rh), 16);
        assert_eq!(offset_of!(AtmosphereWindExtensionGpu, wind_vel_gust), 32);
        assert_eq!(offset_of!(AtmosphereWindExtensionGpu, wind_time_press), 48);
        assert_eq!(
            (
                size_of::<FlutterEnergyReadbackGpu>(),
                align_of::<FlutterEnergyReadbackGpu>()
            ),
            (64, 16)
        );

        let module = prism::front::wgsl::parse_str(WIND_FIELD_WGSL).expect("wind_field.wgsl parse");
        prism::valid::Validator::new(
            prism::valid::ValidationFlags::all(),
            prism::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("wind_field.wgsl Prism validation");
        for (name, expected_span) in [
            ("FluidPressureField", 48u32),
            ("InstructiveDirectionEnvelope", 64u32),
            ("WindGridDispatchUniform", 32u32),
            ("AtmosphereWindExtension", 64u32),
        ] {
            let (_, ty) = module
                .types
                .iter()
                .find(|(_, ty)| ty.name.as_deref() == Some(name))
                .unwrap();
            let prism::TypeInner::Struct { span, .. } = &ty.inner else {
                panic!("expected struct `{name}`");
            };
            assert_eq!(*span, expected_span, "WGSL span mismatch for `{name}`");
        }
    }

    #[test]
    fn fail_closed_validation_rejects_invalid_abi_inputs() {
        let valid_field = FluidPressureFieldGpu {
            cell_origin: [-32.0, 0.0, -32.0, 293.15],
            cell_dimensions: [2.0, 2.0, 2.0, 0.45],
            grid_resolution: [32, 16, 32, 1],
        };
        assert!(valid_field.validate().is_ok());
        for bad in [
            FluidPressureFieldGpu {
                cell_origin: [0.0, 0.0, 0.0, 120.0],
                ..valid_field
            },
            FluidPressureFieldGpu {
                cell_dimensions: [2.0, 2.0, 2.0, 1.05],
                ..valid_field
            },
            FluidPressureFieldGpu {
                cell_dimensions: [0.0, 2.0, 2.0, 0.45],
                ..valid_field
            },
            FluidPressureFieldGpu {
                grid_resolution: [32, 0, 32, 1],
                ..valid_field
            },
            FluidPressureFieldGpu {
                cell_origin: [f32::NAN, 0.0, 0.0, 293.15],
                ..valid_field
            },
        ] {
            assert!(bad.validate().is_err());
        }

        let valid_env = InstructiveDirectionEnvelopeGpu {
            origin_and_radius: [0.0, 4.0, 0.0, 25.0],
            wind_vector_and_gust: [6.0, 0.0, 0.0, -12.0],
            time_bounds_and_phase: [0.0, 30.0, 0.25, 0.0],
            cohort_mask_and_flags: [ALL_COHORTS_MASK, DIRECTION_MODE_AURA, 1, 0],
        };
        assert!(valid_env.validate().is_ok());
        assert!(InstructiveDirectionEnvelopeGpu {
            cohort_mask_and_flags: [0, 7, 0, 0],
            ..valid_env
        }
        .validate()
        .is_err());
        assert!(InstructiveDirectionEnvelopeGpu {
            origin_and_radius: [0.0, 0.0, 0.0, 0.0],
            ..valid_env
        }
        .validate()
        .is_err());
        assert!(
            validate_direction_envelopes(&vec![valid_env; MAX_ACTIVE_WIND_ENVELOPES + 1]).is_err()
        );

        let ext = AtmosphereWindExtensionGpu::from_field(
            &valid_field,
            [6.0, 0.0, 0.0],
            0.2,
            1.5,
            -10.0,
            1.0,
        )
        .unwrap();
        assert!(ext.validate().is_ok());
    }

    #[test]
    fn six_physical_couplings_satisfy_blueprint_invariants() {
        // 1. EI(2r)/EI(r) == 16.0 +/- 1e-3, downstream phase lag, aerodynamic drag.
        let ei_ratio = flexural_rigidity_ei(1.0e10, 0.04).unwrap()
            / flexural_rigidity_ei(1.0e10, 0.02).unwrap();
        assert!((ei_ratio - 16.0).abs() <= 1.0e-3);
        assert!(
            wind_phase_lag_s([12.5, 0.0, 0.0], [6.0, 0.0, 0.0])
                > wind_phase_lag_s([0.0; 3], [6.0, 0.0, 0.0]) + 1.5
        );
        assert!(aerodynamic_drag_load_n_m(AIR_DENSITY_KG_M3, 1.1, 0.04, [6.0, 0.0, 0.0])[0] > 0.5);
        let u_adv_0 = sample_advected_gust_wind([0.0, 1.0, 0.0], [6.0, 0.0, 0.0], 0.4, 0.0);
        let u_adv_t = sample_advected_gust_wind([6.0, 1.0, 0.0], [6.0, 0.0, 0.0], 0.4, 1.0);
        assert!((u_adv_0[0] - u_adv_t[0]).abs() < 0.35); // coherent advection along x - u*t

        // 2. Forced convection h_c(6) >= 4.0 * h_c(0), <= 250, and w_buoy(Black) > w_buoy(White).
        let h_calm = convective_heat_transfer_h(310.0, 295.0, 0.0, MIN_CONVECTIVE_H_W_M2_K);
        let h_wind = convective_heat_transfer_h(310.0, 295.0, 6.0, MIN_CONVECTIVE_H_W_M2_K);
        assert!(h_wind >= 4.0 * h_calm);
        assert!(
            convective_heat_transfer_h(380.0, 290.0, 200.0, MIN_CONVECTIVE_H_W_M2_K)
                <= MAX_CONVECTIVE_H_W_M2_K
        );
        let w_black = thermal_buoyancy_updraft_m_s(325.0, 295.0, 2.0);
        assert!(w_black > thermal_buoyancy_updraft_m_s(300.0, 295.0, 2.0));

        // 3. Evaporative latent flux LE(RH=0.3) > LE(RH=0.85) and LE(u=6) > LE(u=0).
        assert!(
            evaporative_latent_flux_w_m2(303.0, 298.0, 0.30, 3.0, 80.0, 0.5, 40.0)
                > evaporative_latent_flux_w_m2(303.0, 298.0, 0.85, 3.0, 80.0, 0.5, 40.0)
        );
        assert!(
            evaporative_latent_flux_w_m2(303.0, 298.0, 0.40, 6.0, 80.0, 0.5, 40.0)
                > evaporative_latent_flux_w_m2(303.0, 298.0, 0.40, 0.0, 80.0, 0.5, 40.0)
        );

        // 4. Particulate advection moves > 0.5 m downwind with thermal lift.
        let p1 = advect_particulate_step(
            [0.0, 1.0, 0.0],
            [6.0, 0.0, 0.0],
            w_black,
            [0.1, 0.0, 0.0],
            0.05,
            0.25,
        );
        assert!(p1[0] > 0.5 && p1[1] > 1.0);

        // 5. Flutter KE(6)/KE(0) >= 10x drives procedural .qac RMS amplitude.
        let (mut rb_calm, mut rb_wind) = (
            FlutterEnergyReadbackGpu::default(),
            FlutterEnergyReadbackGpu::default(),
        );
        rb_calm
            .accumulate_joules(
                0,
                flutter_kinetic_energy_j(0.05, [0.001, 0.0, 0.0], 1.0 / 60.0),
            )
            .unwrap();
        rb_wind
            .accumulate_joules(
                0,
                flutter_kinetic_energy_j(0.05, [0.012, 0.003, 0.0], 1.0 / 60.0),
            )
            .unwrap();
        let (e0, e6) = (
            rb_calm.energy_joules(0).unwrap(),
            rb_wind.energy_joules(0).unwrap(),
        );
        assert!(
            e6 / e0 >= 10.0
                && flutter_energy_to_qac_rms(e6, 0.15) > flutter_energy_to_qac_rms(e0, 0.15)
        );

        // 6. Cox-Munk anisotropic roughness(6) > roughness(0) + 0.04.
        let (_, _, r0) = cox_munk_anisotropic_water_roughness(0.04, 0.0);
        let (ra6, rc6, r6) = cox_munk_anisotropic_water_roughness(0.04, 6.0);
        assert!(r6 > r0 + 0.04 && ra6 > rc6);
    }
}
