import etalon::std::containers::{SpectralPacket};
import etalon::std::math::{ETALON_PI};

fn emf_beer_lambert_transmittance4(sigma_a4: vec4<f32>, distance_m: f32) -> vec4<f32> {
    return exp(-max(sigma_a4, vec4<f32>(0.0)) * max(distance_m, 0.0));
}

fn emf_beer_lambert_attenuate_packet(pkt_in: SpectralPacket, sigma_a4: vec4<f32>, distance_m: f32, ior4: vec4<f32>) -> SpectralPacket {
    var pkt = pkt_in;
    let trans = emf_beer_lambert_transmittance4(sigma_a4, distance_m);
    pkt.radiance = pkt_in.radiance * trans;
    // Modulo wavelength in micrometers first to avoid 1e9 nm float precision loss on mobile WebGL2 GPUs
    let wl_um = max(pkt_in.wavelengths_nm * 1.0e-3, vec4<f32>(0.08));
    let cycles = fract((ior4 * fract(max(distance_m, 0.0) * 100.0) * 1.0e4) / wl_um);
    pkt.phase_rad = fract(pkt_in.phase_rad / (2.0 * ETALON_PI) + cycles) * (2.0 * ETALON_PI);
    let mean_t = dot(trans, vec4<f32>(0.25));
    pkt.polarization = vec4<f32>(pkt_in.polarization.xyz * mean_t, pkt_in.polarization.w);
    return pkt;
}

fn emf_thin_film_phase_shift4(
    cos_i_in: f32,
    film_nm: f32,
    film_ior4: vec4<f32>,
    lambdas_nm: vec4<f32>,
    boundary_phase_rad: f32
) -> vec4<f32> {
    let cos_i = clamp(cos_i_in, 0.0, 1.0);
    let sin2_i = max(1.0 - cos_i * cos_i, 0.0);
    let n1 = max(film_ior4, vec4<f32>(1.01));
    let cos_t = sqrt(max(vec4<f32>(1.0) - vec4<f32>(sin2_i) / (n1 * n1), vec4<f32>(0.0)));
    return (4.0 * ETALON_PI * n1 * film_nm * cos_t) / max(lambdas_nm, vec4<f32>(80.0)) + vec4<f32>(boundary_phase_rad);
}

fn emf_airy_thin_film4(cos_i_in: f32, film_nm: f32, film_ior4: vec4<f32>, lambdas_nm: vec4<f32>) -> vec4<f32> {
    let n1 = max(film_ior4, vec4<f32>(1.01));
    let r_amp = (vec4<f32>(1.0) - n1) / (vec4<f32>(1.0) + n1);
    let r01 = r_amp * r_amp;
    let delta = emf_thin_film_phase_shift4(cos_i_in, film_nm, n1, lambdas_nm, ETALON_PI);
    let cos_d = cos(delta);
    let num = 2.0 * r01 * (vec4<f32>(1.0) - cos_d);
    let den = vec4<f32>(1.0) + r01 * r01 - 2.0 * r01 * cos_d;
    return clamp(num / max(den, vec4<f32>(1.0e-5)), vec4<f32>(0.0), vec4<f32>(1.0));
}

fn emf_planck_spectral_radiance4(lambdas_nm: vec4<f32>, temp_k: f32, ref_temp_k: f32) -> vec4<f32> {
    let wl_um = max(lambdas_nm * 1.0e-3, vec4<f32>(0.08));
    let t_safe = max(temp_k, 2.7);
    let tref = max(ref_temp_k, 50.0);
    let hc_over_k_um = 14387.77;
    let x = clamp(vec4<f32>(hc_over_k_um) / (wl_um * t_safe), vec4<f32>(0.08), vec4<f32>(62.0));
    let x_ref = clamp(vec4<f32>(hc_over_k_um) / (wl_um * tref), vec4<f32>(0.08), vec4<f32>(62.0));
    let num = exp(x_ref) - vec4<f32>(1.0);
    let den = max(exp(x) - vec4<f32>(1.0), vec4<f32>(1.0e-6));
    let mask_active = step(x, vec4<f32>(58.0));
    return (num / den) * mask_active;
}

fn emf_doppler_shift_wavelengths4(lambdas_obs_nm: vec4<f32>, doppler_d: f32) -> vec4<f32> {
    return lambdas_obs_nm / clamp(doppler_d, 0.08, 12.0);
}

fn emf_fizeau_fluid_wavelength_shift4(lambdas_nm: vec4<f32>, ior4: vec4<f32>, v_dot_k_over_c: f32) -> vec4<f32> {
    let drag = vec4<f32>(1.0) - vec4<f32>(1.0) / max(ior4 * ior4, vec4<f32>(1.0));
    return lambdas_nm * (vec4<f32>(1.0) - drag * clamp(v_dot_k_over_c, -0.25, 0.25));
}

fn emf_water_case2_absorption4(lambdas_nm: vec4<f32>, chl_mg_m3: f32, cdom_g_m3: f32) -> vec4<f32> {
    let red_rise = smoothstep(vec4<f32>(535.0), vec4<f32>(675.0), lambdas_nm) * 0.42;
    let nir_wall = smoothstep(vec4<f32>(715.0), vec4<f32>(880.0), lambdas_nm) * 2.85;
    let swir_wall = smoothstep(vec4<f32>(1200.0), vec4<f32>(1600.0), lambdas_nm) * 14.0;
    let pure_w = vec4<f32>(0.014) + red_rise + nir_wall + swir_wall;
    let cdom = cdom_g_m3 * 0.18 * exp(-0.0145 * clamp(lambdas_nm - vec4<f32>(440.0), vec4<f32>(-120.0), vec4<f32>(600.0)));
    let chl_blue = exp(-pow((lambdas_nm - vec4<f32>(442.0)) / vec4<f32>(38.0), vec4<f32>(2.0)));
    let chl_red = exp(-pow((lambdas_nm - vec4<f32>(672.0)) / vec4<f32>(22.0), vec4<f32>(2.0)));
    let chl = chl_mg_m3 * 0.032 * (chl_blue + 0.55 * chl_red);
    return pure_w + cdom + chl;
}

fn emf_atmosphere_rayleigh_beta4(lambdas_nm: vec4<f32>) -> vec4<f32> {
    let ratio = vec4<f32>(550.0) / clamp(lambdas_nm, vec4<f32>(280.0), vec4<f32>(14000.0));
    let r2 = ratio * ratio;
    return r2 * r2;
}

fn emf_atmosphere_mie_beta4(lambdas_nm: vec4<f32>, angstrom_alpha: f32) -> vec4<f32> {
    let ratio = vec4<f32>(550.0) / clamp(lambdas_nm, vec4<f32>(280.0), vec4<f32>(14000.0));
    return pow(ratio, vec4<f32>(clamp(angstrom_alpha, 0.2, 2.2)));
}

fn emf_atmosphere_ozone_chappuis4(lambdas_nm: vec4<f32>) -> vec4<f32> {
    let chappuis = exp(-pow((lambdas_nm - vec4<f32>(595.0)) / vec4<f32>(52.0), vec4<f32>(2.0)));
    let hartley_uv = smoothstep(vec4<f32>(345.0), vec4<f32>(300.0), lambdas_nm) * 3.5;
    return chappuis + hartley_uv;
}

fn emf_rayleigh_stokes_qu(view_dir: vec3<f32>, sun_dir: vec3<f32>, intensity: f32) -> vec2<f32> {
    let cos_g = clamp(dot(view_dir, sun_dir), -1.0, 1.0);
    let sin2_g = max(1.0 - cos_g * cos_g, 0.0);
    let dolp = (0.78 * sin2_g) / (1.0 + cos_g * cos_g);
    let pol_axis = cross(view_dir, sun_dir);
    let az = atan2(pol_axis.y, pol_axis.x + 1.0e-6);
    return vec2<f32>(cos(2.0 * az), sin(2.0 * az)) * dolp * intensity;
}
