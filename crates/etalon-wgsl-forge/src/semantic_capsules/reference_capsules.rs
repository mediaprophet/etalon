//! Three reference `qinst:SemanticInstrument` physics capsules with Prism-valid
//! `@compute @workgroup_size(64)` WESL shaders and deterministic CPU oracles.
//!
//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

use std::collections::BTreeMap;
use std::f64::consts::PI;

use super::registry::{
    CapsuleOracleFn, CapsuleVerificationReport, DeterministicTestVector, SemanticCapsule,
    SemanticCapsuleError, SemanticCapsuleManifest, SemanticCapsuleRegistry, PC_PAYDOWN_POLICY_URI,
    SEMANTIC_CAPSULE_FORMAT_VERSION,
};

/// Stefan-Boltzmann constant in W / (m^2 * K^4) (CODATA 2018 exact).
pub const STEFAN_BOLTZMANN_SIGMA: f64 = 5.670_374_419e-8;

/// First cantilever eigenvalue squared `(beta_1 * L)^2` for Euler-Bernoulli beams.
const CANTILEVER_BETA1_L_SQ: f64 = 3.516_015_268_5;

pub const EULER_BERNOULLI_URI: &str =
    "https://ns.civics.au/qualiadb/semantic-instruments/euler-bernoulli-branch-sway";
pub const KIRCHHOFF_THERMAL_URI: &str =
    "https://ns.civics.au/qualiadb/semantic-instruments/kirchhoff-radiative-thermal";
pub const MONIN_OBUKHOV_URI: &str =
    "https://ns.civics.au/qualiadb/semantic-instruments/monin-obukhov-convective-cooling";

use super::shaders::{EULER_BERNOULLI_WESL, KIRCHHOFF_THERMAL_WESL, MONIN_OBUKHOV_WESL};

fn require_positive(
    inputs: &BTreeMap<String, f64>,
    field: &str,
) -> Result<f64, SemanticCapsuleError> {
    let v = inputs[field];
    if v <= 0.0 {
        return Err(SemanticCapsuleError::OutOfPhysicalBounds {
            field: field.to_string(),
            value: v,
            reason: "must be strictly positive",
        });
    }
    Ok(v)
}

fn require_non_negative(
    inputs: &BTreeMap<String, f64>,
    field: &str,
) -> Result<f64, SemanticCapsuleError> {
    let v = inputs[field];
    if v < 0.0 {
        return Err(SemanticCapsuleError::OutOfPhysicalBounds {
            field: field.to_string(),
            value: v,
            reason: "must be non-negative",
        });
    }
    Ok(v)
}

fn require_unit_interval(
    inputs: &BTreeMap<String, f64>,
    field: &str,
) -> Result<f64, SemanticCapsuleError> {
    let v = inputs[field];
    if !(0.0..=1.0).contains(&v) {
        return Err(SemanticCapsuleError::OutOfPhysicalBounds {
            field: field.to_string(),
            value: v,
            reason: "must lie in [0.0, 1.0]",
        });
    }
    Ok(v)
}

/// CPU oracle for Capsule 1: Euler-Bernoulli branch-cohort sway (`EI = E * (pi/4) * r^4`).
pub fn euler_bernoulli_oracle(
    inputs: &BTreeMap<String, f64>,
) -> Result<BTreeMap<String, f64>, SemanticCapsuleError> {
    let e = require_positive(inputs, "youngs_modulus_pa")?;
    let rho = require_positive(inputs, "mass_density_kg_m3")?;
    let eta = require_non_negative(inputs, "damping_loss_factor")?;
    let r = require_positive(inputs, "radius_m")?;
    let l = require_positive(inputs, "length_m")?;
    let force = require_non_negative(inputs, "lateral_force_n")?;

    let inertia = (PI / 4.0) * r.powi(4);
    let ei = e * inertia;
    let delta = (force * l.powi(3)) / (3.0 * ei);
    let area = PI * r.powi(2);
    let linear_mass = rho * area;
    let omega_0 = (CANTILEVER_BETA1_L_SQ / (l * l)) * (ei / linear_mass).sqrt();
    let phase_lag_rad = eta.atan2(1.0);

    let mut out = BTreeMap::new();
    out.insert("second_moment_i_m4".to_string(), inertia);
    out.insert("flexural_rigidity_ei_n_m2".to_string(), ei);
    out.insert("tip_deflection_m".to_string(), delta);
    out.insert("fundamental_omega_rad_s".to_string(), omega_0);
    out.insert("phase_lag_rad".to_string(), phase_lag_rad);
    Ok(out)
}

/// CPU oracle for Capsule 2: Kirchhoff radiative-thermal balance (`rho + tau + alpha == 1`).
pub fn kirchhoff_thermal_oracle(
    inputs: &BTreeMap<String, f64>,
) -> Result<BTreeMap<String, f64>, SemanticCapsuleError> {
    let rho_mass = require_positive(inputs, "mass_density_kg_m3")?;
    let thickness = require_positive(inputs, "thickness_m")?;
    let c_p = require_positive(inputs, "thermal_capacity_j_kg_k")?;
    let t_s = require_positive(inputs, "surface_temp_k")?;
    let eps_lwir = require_unit_interval(inputs, "thermal_emissivity_lwir")?;

    let rho_opt = require_unit_interval(inputs, "reflectance_rho")?;
    let tau_opt = require_unit_interval(inputs, "transmittance_tau")?;
    let alpha_solar = require_unit_interval(inputs, "solar_absorptance_alpha")?;
    let e_inc = require_non_negative(inputs, "incident_irradiance_w_m2")?;
    let t_sky = require_positive(inputs, "sky_temp_k")?;

    let conservation_sum = rho_opt + tau_opt + alpha_solar;
    if (conservation_sum - 1.0).abs() > 1.0e-5 {
        return Err(SemanticCapsuleError::EnergyConservationViolation {
            sum: conservation_sum,
        });
    }

    let p_abs = alpha_solar * e_inc;
    let p_em = eps_lwir * STEFAN_BOLTZMANN_SIGMA * (t_s.powi(4) - t_sky.powi(4));
    let net_flux = p_abs - p_em;
    let dt_dt = net_flux / (rho_mass * thickness * c_p);

    let mut out = BTreeMap::new();
    out.insert("absorbed_power_w_m2".to_string(), p_abs);
    out.insert("lwir_emission_w_m2".to_string(), p_em);
    out.insert("net_radiative_flux_w_m2".to_string(), net_flux);
    out.insert("temp_rate_k_s".to_string(), dt_dt);
    Ok(out)
}

/// CPU oracle for Capsule 3: Monin-Obukhov forced convective cooling (`H = h_c(u)(T_s - T_a)`).
pub fn monin_obukhov_oracle(
    inputs: &BTreeMap<String, f64>,
) -> Result<BTreeMap<String, f64>, SemanticCapsuleError> {
    let rho_mass = require_positive(inputs, "mass_density_kg_m3")?;
    let thickness = require_positive(inputs, "thickness_m")?;
    let c_p = require_positive(inputs, "thermal_capacity_j_kg_k")?;
    let t_s = require_positive(inputs, "surface_temp_k")?;
    let t_a = require_positive(inputs, "ambient_temp_k")?;
    let u = require_non_negative(inputs, "wind_speed_m_s")?;
    let h_0 = require_positive(inputs, "free_convection_h0")?;
    let k_u = require_non_negative(inputs, "forced_convection_ku")?;

    let h_c = h_0 + k_u * u.powf(0.8);
    let sensible_h = h_c * (t_s - t_a);
    let dt_dt = -sensible_h / (rho_mass * thickness * c_p);

    let mut out = BTreeMap::new();
    out.insert("convective_coeff_w_m2_k".to_string(), h_c);
    out.insert("sensible_heat_flux_w_m2".to_string(), sensible_h);
    out.insert("temp_rate_k_s".to_string(), dt_dt);
    Ok(out)
}

fn kv(pairs: &[(&str, f64)]) -> BTreeMap<String, f64> {
    pairs.iter().map(|&(k, v)| (k.to_string(), v)).collect()
}

/// Reference Capsule 1: Euler-Bernoulli Branch-Cohort Sway (`EI ∝ r^4`).
pub fn euler_bernoulli_branch_sway_capsule() -> SemanticCapsule {
    let r1 = 0.01_f64;
    let r2 = 0.02_f64;
    let e = 9.0e9_f64;
    let rho = 720.0_f64;
    let eta = 0.08_f64;
    let l = 1.5_f64;
    let f = 12.0_f64;

    let ei1 = e * (PI / 4.0) * r1.powi(4);
    let delta1 = (f * l.powi(3)) / (3.0 * ei1);
    let omega1 = (CANTILEVER_BETA1_L_SQ / (l * l)) * (ei1 / (rho * PI * r1 * r1)).sqrt();

    let ei2 = ei1 * 16.0;
    let delta2 = delta1 / 16.0;
    let omega2 = omega1 * 2.0;

    SemanticCapsule {
        manifest: SemanticCapsuleManifest {
            instrument_uri: EULER_BERNOULLI_URI.to_string(),
            release_id: format!("{EULER_BERNOULLI_URI}/releases/1.0.0"),
            format_version: SEMANTIC_CAPSULE_FORMAT_VERSION.to_string(),
            si_entry_point: "qinst.euler_bernoulli.branch_sway".to_string(),
            wesl_module_path: "qinst::mechanics::euler_bernoulli_branch_sway".to_string(),
            wgsl_entry_point: "euler_bernoulli_branch_sway_cs".to_string(),
            trait_or_phenomenon_uri:
                "https://ns.civics.au/qualiadb/phenomena#EulerBernoulliBranchCohortSway".to_string(),
            prov_was_attributed_to: "https://ns.civics.au/agents/web-civics-biomechanics-steward"
                .to_string(),
            odrl_has_policy: PC_PAYDOWN_POLICY_URI.to_string(),
            required_m64_fields: vec![
                "youngs_modulus_pa".into(),
                "mass_density_kg_m3".into(),
                "damping_loss_factor".into(),
                "radius_m".into(),
                "length_m".into(),
                "lateral_force_n".into(),
            ],
            required_emf_fields: Vec::new(),
            honesty_fail_closed: true,
        },
        wesl_source: EULER_BERNOULLI_WESL.to_string(),
        test_vectors: vec![
            DeterministicTestVector {
                name: "secondary_branch_r_10mm".to_string(),
                inputs: kv(&[
                    ("youngs_modulus_pa", e),
                    ("mass_density_kg_m3", rho),
                    ("damping_loss_factor", eta),
                    ("radius_m", r1),
                    ("length_m", l),
                    ("lateral_force_n", f),
                ]),
                expected_outputs: kv(&[
                    ("flexural_rigidity_ei_n_m2", ei1),
                    ("tip_deflection_m", delta1),
                    ("fundamental_omega_rad_s", omega1),
                ]),
                tolerance: 1.0e-9,
            },
            DeterministicTestVector {
                name: "doubled_radius_r_20mm_16x_rigidity".to_string(),
                inputs: kv(&[
                    ("youngs_modulus_pa", e),
                    ("mass_density_kg_m3", rho),
                    ("damping_loss_factor", eta),
                    ("radius_m", r2),
                    ("length_m", l),
                    ("lateral_force_n", f),
                ]),
                expected_outputs: kv(&[
                    ("flexural_rigidity_ei_n_m2", ei2),
                    ("tip_deflection_m", delta2),
                    ("fundamental_omega_rad_s", omega2),
                ]),
                tolerance: 1.0e-9,
            },
        ],
    }
}

/// Reference Capsule 2: Kirchhoff Radiative-Thermal Balance (`rho + tau + alpha = 1`, `eps_LWIR`).
pub fn kirchhoff_radiative_thermal_capsule() -> SemanticCapsule {
    let rho_mass = 7850.0_f64;
    let thickness = 0.001_f64;
    let c_p = 490.0_f64;
    let cap = rho_mass * thickness * c_p;
    let t_s = 300.0_f64;
    let t_sky = 285.0_f64;
    let e_inc = 1000.0_f64;
    let delta_t4 = t_s.powi(4) - t_sky.powi(4);

    let p_abs_black = 0.95 * e_inc;
    let p_em_black = 0.95 * STEFAN_BOLTZMANN_SIGMA * delta_t4;
    let dt_black = (p_abs_black - p_em_black) / cap;

    let p_abs_white = 0.18 * e_inc;
    let p_em_white = 0.93 * STEFAN_BOLTZMANN_SIGMA * delta_t4;
    let dt_white = (p_abs_white - p_em_white) / cap;

    SemanticCapsule {
        manifest: SemanticCapsuleManifest {
            instrument_uri: KIRCHHOFF_THERMAL_URI.to_string(),
            release_id: format!("{KIRCHHOFF_THERMAL_URI}/releases/1.0.0"),
            format_version: SEMANTIC_CAPSULE_FORMAT_VERSION.to_string(),
            si_entry_point: "qinst.kirchhoff.radiative_thermal".to_string(),
            wesl_module_path: "qinst::radiative::kirchhoff_thermal_balance".to_string(),
            wgsl_entry_point: "kirchhoff_radiative_thermal_cs".to_string(),
            trait_or_phenomenon_uri:
                "https://ns.civics.au/qualiadb/phenomena#KirchhoffRadiativeThermalBalance"
                    .to_string(),
            prov_was_attributed_to: "https://ns.civics.au/agents/web-civics-thermodynamics-steward"
                .to_string(),
            odrl_has_policy: PC_PAYDOWN_POLICY_URI.to_string(),
            required_m64_fields: vec![
                "mass_density_kg_m3".into(),
                "thickness_m".into(),
                "thermal_capacity_j_kg_k".into(),
                "surface_temp_k".into(),
                "thermal_emissivity_lwir".into(),
            ],
            required_emf_fields: vec![
                "reflectance_rho".into(),
                "transmittance_tau".into(),
                "solar_absorptance_alpha".into(),
                "incident_irradiance_w_m2".into(),
                "sky_temp_k".into(),
            ],
            honesty_fail_closed: true,
        },
        wesl_source: KIRCHHOFF_THERMAL_WESL.to_string(),
        test_vectors: vec![
            DeterministicTestVector {
                name: "carbon_black_panel_1000w_m2".to_string(),
                inputs: kv(&[
                    ("mass_density_kg_m3", rho_mass),
                    ("thickness_m", thickness),
                    ("thermal_capacity_j_kg_k", c_p),
                    ("surface_temp_k", t_s),
                    ("thermal_emissivity_lwir", 0.95),
                    ("reflectance_rho", 0.05),
                    ("transmittance_tau", 0.0),
                    ("solar_absorptance_alpha", 0.95),
                    ("incident_irradiance_w_m2", e_inc),
                    ("sky_temp_k", t_sky),
                ]),
                expected_outputs: kv(&[
                    ("absorbed_power_w_m2", p_abs_black),
                    ("lwir_emission_w_m2", p_em_black),
                    ("temp_rate_k_s", dt_black),
                ]),
                tolerance: 1.0e-9,
            },
            DeterministicTestVector {
                name: "titanium_white_panel_1000w_m2".to_string(),
                inputs: kv(&[
                    ("mass_density_kg_m3", rho_mass),
                    ("thickness_m", thickness),
                    ("thermal_capacity_j_kg_k", c_p),
                    ("surface_temp_k", t_s),
                    ("thermal_emissivity_lwir", 0.93),
                    ("reflectance_rho", 0.82),
                    ("transmittance_tau", 0.0),
                    ("solar_absorptance_alpha", 0.18),
                    ("incident_irradiance_w_m2", e_inc),
                    ("sky_temp_k", t_sky),
                ]),
                expected_outputs: kv(&[
                    ("absorbed_power_w_m2", p_abs_white),
                    ("lwir_emission_w_m2", p_em_white),
                    ("temp_rate_k_s", dt_white),
                ]),
                tolerance: 1.0e-9,
            },
        ],
    }
}

/// Reference Capsule 3: Monin-Obukhov Forced Convective Cooling (`H = h_c(u)(T_s - T_a)`).
pub fn monin_obukhov_convective_cooling_capsule() -> SemanticCapsule {
    let rho_mass = 7850.0_f64;
    let thickness = 0.001_f64;
    let c_p = 490.0_f64;
    let cap = rho_mass * thickness * c_p;
    let t_s = 335.0_f64;
    let t_a = 298.15_f64;
    let h_0 = 5.7_f64;
    let k_u = 3.8_f64;

    let hc_calm = h_0;
    let h_calm = hc_calm * (t_s - t_a);
    let dt_calm = -h_calm / cap;

    let u_breeze = 7.0_f64;
    let hc_breeze = h_0 + k_u * u_breeze.powf(0.8);
    let h_breeze = hc_breeze * (t_s - t_a);
    let dt_breeze = -h_breeze / cap;

    SemanticCapsule {
        manifest: SemanticCapsuleManifest {
            instrument_uri: MONIN_OBUKHOV_URI.to_string(),
            release_id: format!("{MONIN_OBUKHOV_URI}/releases/1.0.0"),
            format_version: SEMANTIC_CAPSULE_FORMAT_VERSION.to_string(),
            si_entry_point: "qinst.monin_obukhov.convective_cooling".to_string(),
            wesl_module_path: "qinst::atmosphere::monin_obukhov_convection".to_string(),
            wgsl_entry_point: "monin_obukhov_convective_cooling_cs".to_string(),
            trait_or_phenomenon_uri:
                "https://ns.civics.au/qualiadb/phenomena#MoninObukhovForcedConvectiveCooling"
                    .to_string(),
            prov_was_attributed_to:
                "https://ns.civics.au/agents/web-civics-atmospheric-physics-steward".to_string(),
            odrl_has_policy: PC_PAYDOWN_POLICY_URI.to_string(),
            required_m64_fields: vec![
                "mass_density_kg_m3".into(),
                "thickness_m".into(),
                "thermal_capacity_j_kg_k".into(),
                "surface_temp_k".into(),
            ],
            required_emf_fields: vec![
                "ambient_temp_k".into(),
                "wind_speed_m_s".into(),
                "free_convection_h0".into(),
                "forced_convection_ku".into(),
            ],
            honesty_fail_closed: true,
        },
        wesl_source: MONIN_OBUKHOV_WESL.to_string(),
        test_vectors: vec![
            DeterministicTestVector {
                name: "sun_heated_panel_calm_air_0_m_s".to_string(),
                inputs: kv(&[
                    ("mass_density_kg_m3", rho_mass),
                    ("thickness_m", thickness),
                    ("thermal_capacity_j_kg_k", c_p),
                    ("surface_temp_k", t_s),
                    ("ambient_temp_k", t_a),
                    ("wind_speed_m_s", 0.0),
                    ("free_convection_h0", h_0),
                    ("forced_convection_ku", k_u),
                ]),
                expected_outputs: kv(&[
                    ("convective_coeff_w_m2_k", hc_calm),
                    ("sensible_heat_flux_w_m2", h_calm),
                    ("temp_rate_k_s", dt_calm),
                ]),
                tolerance: 1.0e-9,
            },
            DeterministicTestVector {
                name: "sun_heated_panel_breeze_7_m_s".to_string(),
                inputs: kv(&[
                    ("mass_density_kg_m3", rho_mass),
                    ("thickness_m", thickness),
                    ("thermal_capacity_j_kg_k", c_p),
                    ("surface_temp_k", t_s),
                    ("ambient_temp_k", t_a),
                    ("wind_speed_m_s", u_breeze),
                    ("free_convection_h0", h_0),
                    ("forced_convection_ku", k_u),
                ]),
                expected_outputs: kv(&[
                    ("convective_coeff_w_m2_k", hc_breeze),
                    ("sensible_heat_flux_w_m2", h_breeze),
                    ("temp_rate_k_s", dt_breeze),
                ]),
                tolerance: 1.0e-9,
            },
        ],
    }
}

/// Returns the three canonical specialist reference capsules with their CPU oracles.
pub fn reference_capsules() -> Vec<(SemanticCapsule, CapsuleOracleFn)> {
    vec![
        (
            euler_bernoulli_branch_sway_capsule(),
            euler_bernoulli_oracle as CapsuleOracleFn,
        ),
        (
            kirchhoff_radiative_thermal_capsule(),
            kirchhoff_thermal_oracle as CapsuleOracleFn,
        ),
        (
            monin_obukhov_convective_cooling_capsule(),
            monin_obukhov_oracle as CapsuleOracleFn,
        ),
    ]
}

/// Registers and verifies all three reference specialist capsules into `registry`.
pub fn register_reference_capsules(
    registry: &mut SemanticCapsuleRegistry,
) -> Result<Vec<CapsuleVerificationReport>, SemanticCapsuleError> {
    let mut reports = Vec::with_capacity(3);
    for (capsule, oracle) in reference_capsules() {
        reports.push(registry.register_with_oracle(capsule, oracle)?);
    }
    Ok(reports)
}
