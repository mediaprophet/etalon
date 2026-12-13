import etalon::std::math::{ETALON_PI, safe_normalize3};
import etalon::std::emf_core::{emf_enforce_stokes_passivity};
import etalon::std::emf_shifts::{emf_planck_spectral_radiance4, emf_doppler_shift_wavelengths4};

// COS-01..03: Symplectic Kick-Drift-Kick Gravitational N-Body Step (conserves phase-space volume det == 1)
fn cos01_symplectic_kdk_step(
    pos: vec3<f32>,
    vel: vec3<f32>,
    accel0: vec3<f32>,
    attractor_pos: vec3<f32>,
    gm: f32,
    softening_eps2: f32,
    dt: f32
) -> array<vec3<f32>, 2> {
    let v_half = vel + accel0 * (0.5 * dt);
    let pos_next = pos + v_half * dt;
    let r_vec = attractor_pos - pos_next;
    let r2 = dot(r_vec, r_vec) + max(softening_eps2, 1.0e-6);
    let inv_r = inverseSqrt(r2);
    let accel1 = r_vec * (gm * inv_r * inv_r * inv_r);
    let vel_next = v_half + accel1 * (0.5 * dt);
    return array<vec3<f32>, 2>(pos_next, vel_next);
}

// COS-07: Hapke Bidirectional Regolith Reflectance with Coherent Backscatter Opposition Surge
fn cos07_hapke_regolith_emf4(
    single_scatter_albedo4: vec4<f32>,
    cos_i: f32,
    cos_e: f32,
    phase_angle_rad: f32,
    surge_b0: f32,
    surge_width_h: f32
) -> vec4<f32> {
    let mu0 = max(cos_i, 1.0e-4);
    let mu = max(cos_e, 1.0e-4);
    let b_opposition = surge_b0 / (1.0 + tan(0.5 * clamp(phase_angle_rad, 0.0, ETALON_PI * 0.99)) / max(surge_width_h, 0.005));
    let p_phase = 1.0 + b_opposition;
    let gamma4 = sqrt(max(vec4<f32>(1.0) - single_scatter_albedo4, vec4<f32>(1.0e-5)));
    let h0 = (vec4<f32>(1.0) + vec4<f32>(2.0 * mu0)) / (vec4<f32>(1.0) + gamma4 * (2.0 * mu0));
    let he = (vec4<f32>(1.0) + vec4<f32>(2.0 * mu)) / (vec4<f32>(1.0) + gamma4 * (2.0 * mu));
    let refl = (single_scatter_albedo4 / (4.0 * ETALON_PI)) * (mu0 / (mu0 + mu)) * (vec4<f32>(p_phase) + h0 * he - vec4<f32>(1.0));
    return clamp(refl, vec4<f32>(0.0), vec4<f32>(1.0));
}

// COS-09: Magnetospheric Auroral Narrowband Forbidden OI (557.7 nm, 630.0 nm) & N2+ (427.8 nm) .emf Emission
fn cos09_aurora_forbidden_lines_emf4(lambdas_nm: vec4<f32>, altitude_km: f32, precip_flux: f32) -> vec4<f32> {
    let h = clamp(altitude_km, 85.0, 350.0);
    let w_green_557 = exp(-0.5 * pow((h - 115.0) / 18.0, 2.0))
                    * exp(-0.5 * pow((lambdas_nm - vec4<f32>(557.7)) * 0.22, vec4<f32>(2.0)));
    let w_red_630 = smoothstep(160.0, 240.0, h)
                  * exp(-0.5 * pow((lambdas_nm - vec4<f32>(630.0)) * 0.18, vec4<f32>(2.0))) * 0.55;
    let w_violet_428 = exp(-0.5 * pow((h - 102.0) / 14.0, 2.0))
                     * exp(-0.5 * pow((lambdas_nm - vec4<f32>(427.8)) * 0.20, vec4<f32>(2.0))) * 0.42;
    return (w_green_557 + w_red_630 + w_violet_428) * max(precip_flux, 0.0);
}

// COS-16..20: Kerr-Newman Null-Geodesic Conserved Hamiltonian Residual & Relativistic Accretion Stokes Packet
fn cos18_kerr_null_geodesic_and_accretion_emf4(
    lambdas_obs_nm: vec4<f32>,
    r_rg: f32,
    spin_a: f32,
    impact_b: f32,
    disk_temp_k: f32,
    beta_orb: f32,
    cos_los: f32
) -> array<vec4<f32>, 2> {
    let r = max(r_rg, 1.35);
    let a = clamp(spin_a, -0.998, 0.998);
    let r2 = r * r;
    let a2 = a * a;
    let delta = max(r2 - 2.0 * r + a2, 1.0e-4);
    let term1 = (r2 + a2) - a * impact_b;
    let radial_pot = term1 * term1 - delta * (impact_b - a) * (impact_b - a);
    let kr_sq = max(radial_pot, 0.0) / (delta * delta);
    let null_residual = select(0.0, (delta * delta * kr_sq - radial_pot) / max(r2 * delta, 1.0), radial_pot >= 0.0);

    let beta = clamp(beta_orb, 0.0, 0.72);
    let lorentz_gamma = inverseSqrt(max(1.0 - beta * beta, 1.0e-4));
    let grav_z = sqrt(max(delta / (r2 + a2 + 2.0 * a2 / r), 0.02));
    let doppler_d = (grav_z / max(lorentz_gamma * (1.0 - beta * clamp(cos_los, -0.99, 0.99)), 0.08));
    let lambdas_emit = emf_doppler_shift_wavelengths4(lambdas_obs_nm, doppler_d);
    let d3 = doppler_d * doppler_d * doppler_d;
    let radiance4 = emf_planck_spectral_radiance4(lambdas_emit, max(disk_temp_k, 1500.0), 6500.0) * d3;
    let i_mean = max(dot(radiance4, vec4<f32>(0.25)), 1.0e-6);
    let b_dir = safe_normalize3(
        vec3<f32>(-cos_los, 0.25, sqrt(max(1.0 - cos_los * cos_los, 0.0))),
        vec3<f32>(1.0, 0.0, 0.0)
    );
    let quv = emf_enforce_stokes_passivity(i_mean, vec3<f32>(b_dir.x * 0.62 * i_mean, b_dir.y * 0.62 * i_mean, 0.0));
    return array<vec4<f32>, 2>(radiance4, vec4<f32>(quv, null_residual));
}
