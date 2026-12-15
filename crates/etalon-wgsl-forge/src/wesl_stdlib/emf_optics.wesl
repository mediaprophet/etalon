import etalon::std::containers::{EmfMediumProfile};
import etalon::std::math::{safe_normalize3};

struct EmfFresnelStokes4 {
    refl4: vec4<f32>,
    trans4: vec4<f32>,
    stokes_qu_ratio: vec2<f32>,
}

struct EmfDispersionRay4 {
    hero_dir: vec3<f32>,
    lane2_dir: vec3<f32>,
    lane3_dir: vec3<f32>,
    cos_theta_t4: vec4<f32>,
    tir_mask4: vec4<f32>,
    mis_weights4: vec4<f32>,
}

fn emf_cauchy_ior4(lambdas_nm: vec4<f32>, cauchy_a: f32, cauchy_b_nm2: f32, cauchy_c_nm4: f32) -> vec4<f32> {
    let wl_um = clamp(lambdas_nm * 1.0e-3, vec4<f32>(0.25), vec4<f32>(14.0));
    let inv_l2_um = vec4<f32>(1.0) / (wl_um * wl_um);
    let b_um2 = cauchy_b_nm2 * 1.0e-6;
    let c_um4 = cauchy_c_nm4 * 1.0e-12;
    return fma(vec4<f32>(c_um4), inv_l2_um * inv_l2_um, fma(vec4<f32>(b_um2), inv_l2_um, vec4<f32>(cauchy_a)));
}

fn emf_medium_ior4(medium: EmfMediumProfile, lambdas_nm: vec4<f32>) -> vec4<f32> {
    let base_n = emf_cauchy_ior4(
        lambdas_nm,
        medium.cauchy_sellmeier.x,
        medium.cauchy_sellmeier.y,
        medium.cauchy_sellmeier.z
    );
    let thermo_shift = (medium.dispersion_mods.y - 293.15) * (-4.5e-5) + medium.dispersion_mods.w * 0.015;
    return max(base_n + vec4<f32>(thermo_shift), vec4<f32>(1.0001));
}

fn emf_sellmeier_ior4(lambdas_nm: vec4<f32>, b0: f32, b1_c1_um2: vec2<f32>, b2_c2_um2: vec2<f32>) -> vec4<f32> {
    let l_um = clamp(lambdas_nm * 1.0e-3, vec4<f32>(0.25), vec4<f32>(14.0));
    let l2 = l_um * l_um;
    let t1 = (vec4<f32>(b1_c1_um2.x) * l2) / max(abs(l2 - vec4<f32>(b1_c1_um2.y)), vec4<f32>(1.0e-4));
    let t2 = (vec4<f32>(b2_c2_um2.x) * l2) / max(abs(l2 - vec4<f32>(b2_c2_um2.y)), vec4<f32>(1.0e-4));
    return sqrt(max(vec4<f32>(1.0 + b0) + t1 + t2, vec4<f32>(1.0002)));
}

fn emf_quan_fry_water_ior4(lambdas_nm: vec4<f32>, temp_c: f32, salinity_psu: f32) -> vec4<f32> {
    let wl_vis = clamp(lambdas_nm, vec4<f32>(310.0), vec4<f32>(2200.0));
    let inv_l = vec4<f32>(1.0) / wl_vis;
    let n_base = vec4<f32>(1.31279 + 0.0001779 * salinity_psu - 0.000045 * temp_c)
               + vec4<f32>(15.762) * inv_l
               - vec4<f32>(4382.0) * inv_l * inv_l
               + vec4<f32>(1.1455e6) * inv_l * inv_l * inv_l;
    let w_lwir = smoothstep(vec4<f32>(4500.0), vec4<f32>(8000.0), lambdas_nm);
    return mix(n_base, vec4<f32>(1.215), w_lwir);
}

fn emf_refract_dispersive4(incident: vec3<f32>, normal: vec3<f32>, eta4: vec4<f32>) -> EmfDispersionRay4 {
    let i_dir = safe_normalize3(incident, vec3<f32>(0.0, 0.0, -1.0));
    let n_dir = safe_normalize3(normal, vec3<f32>(0.0, 1.0, 0.0));
    let cos_i = clamp(-dot(i_dir, n_dir), 0.0, 1.0);
    let sin2_i = max(1.0 - cos_i * cos_i, 0.0);
    let k4 = vec4<f32>(1.0) - eta4 * eta4 * sin2_i;

    // Branchless wavelength-selective Total Internal Reflection: lanes with k4 < 0 reflect cleanly
    let tir_mask = vec4<f32>(1.0) - step(vec4<f32>(0.0), k4);
    let cos_t4 = sqrt(max(k4, vec4<f32>(0.0)));
    let refl_dir = reflect(i_dir, n_dir);

    let refr0 = safe_normalize3(eta4.x * i_dir + (eta4.x * cos_i - cos_t4.x) * n_dir, refl_dir);
    let refr2 = safe_normalize3(eta4.z * i_dir + (eta4.z * cos_i - cos_t4.z) * n_dir, refl_dir);
    let refr3 = safe_normalize3(eta4.w * i_dir + (eta4.w * cos_i - cos_t4.w) * n_dir, refl_dir);

    let active_lanes = vec4<f32>(1.0) - tir_mask;
    let lane_sum = max(dot(active_lanes, vec4<f32>(1.0)), 1.0);

    var out: EmfDispersionRay4;
    out.hero_dir = select(refr0, refl_dir, tir_mask.x > 0.5);
    out.lane2_dir = select(refr2, refl_dir, tir_mask.z > 0.5);
    out.lane3_dir = select(refr3, refl_dir, tir_mask.w > 0.5);
    out.cos_theta_t4 = cos_t4;
    out.tir_mask4 = tir_mask;
    out.mis_weights4 = (active_lanes * 4.0) / lane_sum;
    return out;
}

fn emf_fresnel_dielectric_stokes4(cos_i_in: f32, n_rel4: vec4<f32>, pol_azimuth_rad: f32) -> EmfFresnelStokes4 {
    let cos_i = clamp(cos_i_in, 0.0, 1.0);
    let sin2_i = max(1.0 - cos_i * cos_i, 0.0);
    let n_safe = max(n_rel4, vec4<f32>(0.25));
    let k4 = vec4<f32>(1.0) - vec4<f32>(sin2_i) / (n_safe * n_safe);
    let tir_mask = vec4<f32>(1.0) - step(vec4<f32>(0.0), k4);
    let cos_t = sqrt(max(k4, vec4<f32>(0.0)));
    let ci4 = vec4<f32>(cos_i);

    let rs_amp = (ci4 - n_safe * cos_t) / max(ci4 + n_safe * cos_t, vec4<f32>(1.0e-5));
    let rp_amp = (n_safe * ci4 - cos_t) / max(n_safe * ci4 + cos_t, vec4<f32>(1.0e-5));
    let rs_raw = rs_amp * rs_amp;
    let rp_raw = rp_amp * rp_amp;
    let rs = mix(rs_raw, vec4<f32>(1.0), tir_mask);
    let rp = mix(rp_raw, vec4<f32>(1.0), tir_mask);

    let r_unpol = clamp(0.5 * (rs + rp), vec4<f32>(0.0), vec4<f32>(1.0));
    let r_diff = max(0.5 * (rs - rp), vec4<f32>(0.0));
    let i_mean = max(dot(r_unpol, vec4<f32>(0.25)), 1.0e-6);
    let dolp = clamp(dot(r_diff, vec4<f32>(0.25)) / i_mean, 0.0, 1.0);

    var out: EmfFresnelStokes4;
    out.refl4 = r_unpol;
    out.trans4 = vec4<f32>(1.0) - r_unpol;
    out.stokes_qu_ratio = vec2<f32>(cos(2.0 * pol_azimuth_rad), sin(2.0 * pol_azimuth_rad)) * dolp;
    return out;
}

fn emf_fresnel_conductor_spectral4(
    cos_i_in: f32,
    eta4: vec4<f32>,
    kappa4: vec4<f32>,
    pol_azimuth_rad: f32
) -> EmfFresnelStokes4 {
    let c = clamp(cos_i_in, 1.0e-4, 1.0);
    let c2 = vec4<f32>(c * c);
    let nk2 = eta4 * eta4 + kappa4 * kappa4;
    let two_nc = 2.0 * eta4 * vec4<f32>(c);
    let rs = (nk2 - two_nc + c2) / max(nk2 + two_nc + c2, vec4<f32>(1.0e-5));
    let rp = (nk2 * c2 - two_nc + vec4<f32>(1.0)) / max(nk2 * c2 + two_nc + vec4<f32>(1.0), vec4<f32>(1.0e-5));
    let r_unpol = clamp(0.5 * (rs + rp), vec4<f32>(0.0), vec4<f32>(1.0));
    let dolp = clamp(dot(max(0.5 * (rs - rp), vec4<f32>(0.0)), vec4<f32>(0.25)) / max(dot(r_unpol, vec4<f32>(0.25)), 1.0e-5), 0.0, 1.0);
    var out: EmfFresnelStokes4;
    out.refl4 = r_unpol;
    out.trans4 = vec4<f32>(0.0);
    out.stokes_qu_ratio = vec2<f32>(cos(2.0 * pol_azimuth_rad), sin(2.0 * pol_azimuth_rad)) * dolp;
    return out;
}

fn emf_conductor_copper_eta4(lambdas_nm: vec4<f32>) -> vec4<f32> {
    let above_edge = smoothstep(vec4<f32>(545.0), vec4<f32>(625.0), lambdas_nm);
    return mix(vec4<f32>(1.18), vec4<f32>(0.22), above_edge);
}

fn emf_conductor_copper_kappa4(lambdas_nm: vec4<f32>) -> vec4<f32> {
    let above_edge = smoothstep(vec4<f32>(535.0), vec4<f32>(635.0), lambdas_nm);
    let ir_boost = smoothstep(vec4<f32>(800.0), vec4<f32>(9000.0), lambdas_nm) * 24.0;
    return mix(vec4<f32>(2.40), vec4<f32>(3.72), above_edge) + ir_boost;
}

fn emf_conductor_titanium_eta4(lambdas_nm: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(2.15) + smoothstep(vec4<f32>(420.0), vec4<f32>(1600.0), lambdas_nm) * 1.15;
}

fn emf_conductor_titanium_kappa4(lambdas_nm: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(2.92) + smoothstep(vec4<f32>(450.0), vec4<f32>(9000.0), lambdas_nm) * 8.5;
}
