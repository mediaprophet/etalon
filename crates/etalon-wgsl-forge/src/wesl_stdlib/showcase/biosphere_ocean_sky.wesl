import etalon::anvil::overrides;
import etalon::std::containers::{ArtisticDebugUniforms};
import etalon::std::math::{
    fullscreen_triangle_ndc, fullscreen_triangle_uv,
    safe_normalize3, branchless_camera_right
};
import etalon::std::noise::{fbm2d, domain_warped_fbm2d};
import etalon::std::color::{grade_oklab_perceptual, master_display_output};
import etalon::std::sdf_aa::{aa_isoline_rings};
import etalon::std::emf_core::{
    EMF_BAND_ALL_BIOPHYSICAL,
    EMF_SRC_CONSTITUTIVE_BIOPHYSICAL,
    emf_stratified_hero_wavelengths4
};
import etalon::std::emf_optics::{
    emf_quan_fry_water_ior4,
    emf_refract_dispersive4,
    emf_fresnel_dielectric_stokes4
};
import etalon::std::emf_shifts::{
    emf_beer_lambert_transmittance4,
    emf_planck_spectral_radiance4,
    emf_water_case2_absorption4,
    emf_atmosphere_rayleigh_beta4,
    emf_atmosphere_mie_beta4,
    emf_atmosphere_ozone_chappuis4,
    emf_rayleigh_stokes_qu
};
import etalon::std::emf_observer::{
    EmfWaveSample,
    emf_project_standpoint_linear_srgb
};

@group(0) @binding(0) var<uniform> dbg: ArtisticDebugUniforms;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var out: VsOut;
    out.pos = vec4<f32>(fullscreen_triangle_ndc(vid), 0.0, 1.0);
    out.uv = fullscreen_triangle_uv(vid);
    return out;
}

fn ocean_height_coarse(p: vec2<f32>, t: f32, warp_amp: f32) -> f32 {
    let dir0 = vec2<f32>(0.86, 0.51);
    let dir1 = vec2<f32>(-0.62, 0.78);
    let dir2 = vec2<f32>(0.34, -0.94);
    let w0 = sin(dot(p, dir0) * 0.75 + t * 1.45) * 0.34;
    let w1 = sin(dot(p, dir1) * 1.42 - t * 1.95) * 0.19;
    let w2 = sin(dot(p, dir2) * 2.85 + t * 2.60) * 0.09;
    let chop = fbm2d(p * 0.65 + vec2<f32>(t * 0.28, -t * 0.22), 1u) * 0.22 * clamp(warp_amp * 0.6, 0.2, 1.6);
    return w0 + w1 + w2 + chop;
}

fn ocean_height(p: vec2<f32>, t: f32, warp_amp: f32) -> f32 {
    let dir0 = vec2<f32>(0.86, 0.51);
    let dir1 = vec2<f32>(-0.62, 0.78);
    let dir2 = vec2<f32>(0.34, -0.94);
    let w0 = sin(dot(p, dir0) * 0.75 + t * 1.45) * 0.34;
    let w1 = sin(dot(p, dir1) * 1.42 - t * 1.95) * 0.19;
    let w2 = sin(dot(p, dir2) * 2.85 + t * 2.60) * 0.09;
    let chop = fbm2d(p * 0.65 + vec2<f32>(t * 0.28, -t * 0.22), 4u) * 0.26 * clamp(warp_amp * 0.6, 0.2, 1.6);
    return w0 + w1 + w2 + chop;
}

struct SkyEmfState {
    rad4: vec4<f32>,
    stokes_qu: vec2<f32>,
    kelvin: f32,
}

fn evaluate_horizon_emf(rd: vec3<f32>, sun_dir: vec3<f32>, lambdas_nm: vec4<f32>) -> SkyEmfState {
    let solar_toa = emf_planck_spectral_radiance4(lambdas_nm, 5778.0, 5778.0) * 2.35;
    let beta_r = emf_atmosphere_rayleigh_beta4(lambdas_nm) * 0.095;
    let beta_m = emf_atmosphere_mie_beta4(lambdas_nm, 1.18) * 0.028;
    let beta_o3 = emf_atmosphere_ozone_chappuis4(lambdas_nm) * 0.026;
    let beta_ext = beta_r + beta_m + beta_o3;

    let am_sun = 1.0 / max(sun_dir.y + 0.075, 0.052);
    let am_view = 1.0 / max(abs(rd.y) + 0.065, 0.055);
    let t_sun = emf_beer_lambert_transmittance4(beta_ext, am_sun * 0.92);
    let view_scatter = vec4<f32>(1.0) - emf_beer_lambert_transmittance4(beta_r + beta_m, am_view * 1.10);

    let cos_g = dot(rd, sun_dir);
    let phase_r = 0.75 * (1.0 + cos_g * cos_g);
    let phase_m = 0.32 + pow(max(cos_g, 0.0), 10.0) * 1.15 + pow(max(cos_g, 0.0), 84.0) * 1.75;
    let scatter_w = (beta_r * phase_r + beta_m * phase_m) / max(beta_r + beta_m, vec4<f32>(1.0e-5));

    let vis_rad = solar_toa * t_sun * view_scatter * scatter_w * 0.88;
    let w_lwir = smoothstep(vec4<f32>(4800.0), vec4<f32>(7500.0), lambdas_nm);
    let lwir_horizon = emf_planck_spectral_radiance4(lambdas_nm, 282.0, 295.0) * 0.85;
    let rad = mix(vis_rad, lwir_horizon, w_lwir);
    let ray_i = dot(vis_rad, vec4<f32>(0.25));

    var st: SkyEmfState;
    st.rad4 = rad;
    st.stokes_qu = emf_rayleigh_stokes_qu(rd, sun_dir, ray_i * 0.72) * (1.0 - dot(w_lwir, vec4<f32>(0.25)));
    st.kelvin = 282.0;
    return st;
}

fn evaluate_sky_emf(
    rd: vec3<f32>,
    sun_dir: vec3<f32>,
    lambdas_nm: vec4<f32>,
    t: f32,
    warp_amp: f32,
    fw_sun: f32,
    include_disk: bool
) -> SkyEmfState {
    let solar_toa = emf_planck_spectral_radiance4(lambdas_nm, 5778.0, 5778.0) * 2.45;
    let beta_r = emf_atmosphere_rayleigh_beta4(lambdas_nm) * 0.095;
    let beta_m = emf_atmosphere_mie_beta4(lambdas_nm, 1.18) * 0.026;
    let beta_o3 = emf_atmosphere_ozone_chappuis4(lambdas_nm) * 0.028;
    let beta_ext = beta_r + beta_m + beta_o3;

    let am_sun = 1.0 / max(sun_dir.y + 0.075, 0.052);
    let am_view = 1.0 / max(max(rd.y, 0.0) + 0.068, 0.055);
    let t_sun = emf_beer_lambert_transmittance4(beta_ext, am_sun * 0.92);
    let t_zenith = emf_beer_lambert_transmittance4(beta_ext, min(am_sun * 0.42, 4.2));
    let view_scatter = vec4<f32>(1.0) - emf_beer_lambert_transmittance4(beta_r + beta_m, am_view * 0.95);

    let sun_cos = dot(rd, sun_dir);
    let phase_r = 0.75 * (1.0 + sun_cos * sun_cos);
    let mie_lobe = 0.24 + pow(max(sun_cos, 0.0), 10.0) * 1.10 + pow(max(sun_cos, 0.0), 96.0) * 2.45;
    let sky_path_sun = mix(t_sun, t_zenith, clamp(rd.y * 1.35, 0.0, 0.82));
    let scatter_ratio = (beta_r * phase_r + beta_m * mie_lobe) / max(beta_r + beta_m, vec4<f32>(1.0e-5));
    var sky_rad = solar_toa * sky_path_sun * view_scatter * scatter_ratio * 0.84;

    if (include_disk) {
        let sun_disk = smoothstep(0.99945 - fw_sun, 0.99945 + fw_sun, sun_cos) * smoothstep(-0.04, 0.02, rd.y);
        sky_rad += solar_toa * t_sun * (sun_disk * 11.5);
    }

    var stokes_qu = emf_rayleigh_stokes_qu(rd, sun_dir, dot(sky_rad, vec4<f32>(0.25)));
    var sky_kelvin = mix(276.0, 242.0, clamp(rd.y * 1.4, 0.0, 1.0));

    if (rd.y > 0.005) {
        let cloud_plane_y = max(rd.y, 0.035);
        let cloud_uv = rd.xz / (cloud_plane_y + 0.14) * 0.42;
        let warped = domain_warped_fbm2d(cloud_uv, clamp(warp_amp, 0.4, 2.8), t * 0.35);
        let cloud_mask = smoothstep(0.04, 0.52, warped.x) * smoothstep(0.01, 0.18, rd.y);
        let shadow_tap = fbm2d(cloud_uv * 1.4 + sun_dir.xz * 0.22 + vec2<f32>(t * 0.02), 2u);
        let self_lit = clamp(0.55 + 0.65 * (warped.x - shadow_tap), 0.15, 1.0);

        // Liquid-droplet Mie cloud reflectance: flat across UV/Vis/NIR with 1610nm SWIR liquid-water absorption dip
        let w_swir_cloud = smoothstep(vec4<f32>(1180.0), vec4<f32>(1480.0), lambdas_nm)
                         * (vec4<f32>(1.0) - smoothstep(vec4<f32>(2500.0), vec4<f32>(4000.0), lambdas_nm));
        let droplet_alb = mix(vec4<f32>(0.94), vec4<f32>(0.36), w_swir_cloud);
        let cloud_ambient = sky_rad * 0.52 + solar_toa * t_zenith * beta_r * 1.65;
        let cloud_direct = solar_toa * t_sun * droplet_alb * (0.28 + 1.18 * self_lit);
        let silver = solar_toa * t_sun * pow(max(sun_cos, 0.0), 16.0) * (1.0 - cloud_mask * 0.55) * 1.15;
        let cloud_rad = mix(cloud_ambient * 0.62, cloud_direct, self_lit) + silver;

        sky_rad = mix(sky_rad, cloud_rad, cloud_mask * 0.88);
        // Multiple Mie scattering inside clouds strongly depolarizes background Rayleigh sky light
        stokes_qu *= (1.0 - cloud_mask * 0.84);
        sky_kelvin = mix(sky_kelvin, 274.5, cloud_mask * 0.90);
    }

    let w_lwir = smoothstep(vec4<f32>(4800.0), vec4<f32>(7500.0), lambdas_nm);
    let lwir_sky = emf_planck_spectral_radiance4(lambdas_nm, sky_kelvin, 295.0) * 0.82;
    var out: SkyEmfState;
    out.rad4 = mix(sky_rad, lwir_sky, w_lwir);
    out.stokes_qu = stokes_qu * (1.0 - dot(w_lwir, vec4<f32>(0.25)));
    out.kelvin = sky_kelvin;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let res = max(dbg.resolution_time.xy, vec2<f32>(1.0));
    let t = dbg.resolution_time.z;
    let aspect = res.x / res.y;
    let standpoint = dbg.tonemap_epistemic_flags.y;
    let jitter_gain = clamp(dbg.warp_spring_cutaway_lens.w, 0.0, 1.0);
    let lambdas_nm = emf_stratified_hero_wavelengths4(standpoint, in.pos.xy, t * 60.0, jitter_gain);

    let screen = vec2<f32>((in.uv.x * 2.0 - 1.0) * aspect, 1.0 - in.uv.y * 2.0);
    let yaw = dbg.camera_orbit_zoom.x * 0.45;
    let pitch = clamp(dbg.camera_orbit_zoom.y * 0.25 - 0.04, -0.35, 0.35);
    let ro = vec3<f32>(0.0, 2.65 / max(dbg.camera_orbit_zoom.z, 0.4), -6.0);
    let fwd = safe_normalize3(vec3<f32>(sin(yaw) * cos(pitch), sin(pitch), cos(yaw) * cos(pitch)), vec3<f32>(0.0, 0.0, 1.0));
    let right = branchless_camera_right(fwd);
    let up = cross(right, fwd);
    let rd = safe_normalize3(fwd * 1.45 + right * screen.x + up * screen.y, vec3<f32>(0.0, 0.0, 1.0));

    let sun_elev = clamp(dbg.sun_elev_azim_rough_sss.x, 0.03, 1.15);
    let sun_azim = dbg.sun_elev_azim_rough_sss.y;
    let sun_dir = safe_normalize3(
        vec3<f32>(sin(sun_azim - 0.55) * cos(sun_elev), sin(sun_elev) * 0.55, cos(sun_azim - 0.55) * cos(sun_elev)),
        vec3<f32>(0.0, 0.3, 0.95)
    );
    let warp_amp = dbg.warp_spring_cutaway_lens.x;
    let fw_rd_y = max(fwidth(rd.y) * 1.5, 0.002);
    let fw_sun = max(fwidth(dot(rd, sun_dir)), 1.5e-4);
    let fail_hatch = aa_isoline_rings((in.uv.x + in.uv.y) * 48.0, 1.0, 1.35);
    let horizon_aa = smoothstep(-fw_rd_y, fw_rd_y, rd.y + 0.002);

    var sky_state: SkyEmfState;
    sky_state.rad4 = vec4<f32>(0.0);
    sky_state.stokes_qu = vec2<f32>(0.0);
    sky_state.kelvin = 260.0;
    if (horizon_aa > 0.001) {
        sky_state = evaluate_sky_emf(rd, sun_dir, lambdas_nm, t, warp_amp, fw_sun, true);
    }

    var water_rad4 = sky_state.rad4;
    var water_qu = sky_state.stokes_qu;
    var water_kelvin = sky_state.kelvin;

    if (horizon_aa < 0.999) {
        @if(MOBILE_WEBGL2_PROFILE)
        let ocean_steps: u32 = 36u;
        @else
        let ocean_steps: u32 = 38u;
        var t_prev = max((0.85 - ro.y) / min(rd.y, -1.0e-4), 0.2);
        var t_march = t_prev;
        var prev_diff = (ro.y + rd.y * t_march) - ocean_height_coarse(ro.xz + rd.xz * t_march, t, warp_amp);
        for (var i: u32 = 0u; i < ocean_steps; i = i + 1u) {
            let step_len = max(prev_diff * 0.44, 0.020 * (1.0 + t_march * 0.022));
            t_prev = t_march;
            t_march += step_len;
            let p_test = ro + rd * t_march;
            let h = ocean_height_coarse(p_test.xz, t, warp_amp);
            let diff = p_test.y - h;
            if (diff <= 0.0 || t_march > 155.0) {
                var a_t = t_prev;
                var b_t = t_march;
                for (var b_i: u32 = 0u; b_i < 4u; b_i = b_i + 1u) {
                    let mid_t = 0.5 * (a_t + b_t);
                    let p_mid = ro + rd * mid_t;
                    let d_mid = p_mid.y - ocean_height_coarse(p_mid.xz, t, warp_amp);
                    a_t = select(a_t, mid_t, d_mid > 0.0);
                    b_t = select(b_t, mid_t, d_mid <= 0.0);
                }
                t_march = 0.5 * (a_t + b_t);
                break;
            }
            prev_diff = diff;
        }
        let dist = min(t_march, 160.0);
        let pos = ro + rd * dist;

        let eps = clamp(0.018 + dist * 0.0032, 0.018, 0.38);
        let hc = ocean_height(pos.xz, t, warp_amp);
        let hx = ocean_height(pos.xz + vec2<f32>(eps, 0.0), t, warp_amp);
        let hz = ocean_height(pos.xz + vec2<f32>(0.0, eps), t, warp_amp);
        let rough = clamp(dbg.sun_elev_azim_rough_sss.z, 0.04, 0.85);
        let n_raw = safe_normalize3(vec3<f32>(hc - hx, eps / mix(0.72, 2.1, rough), hc - hz), vec3<f32>(0.0, 1.0, 0.0));
        let n_dist_fade = mix(n_raw, vec3<f32>(0.0, 1.0, 0.0), smoothstep(28.0, 145.0, dist) * 0.76);
        let n = safe_normalize3(n_dist_fade, vec3<f32>(0.0, 1.0, 0.0));

        let v = -rd;
        let n_dot_v = clamp(dot(n, v), 0.002, 1.0);

        // 1. Quan-Fry dispersive seawater IOR n(lambda, T=18.5C, S=35 PSU) & Maxwell TE/TM Brewster Fresnel
        let n_water4 = emf_quan_fry_water_ior4(lambdas_nm, 18.5, 35.0);
        let s_axis = cross(n, v);
        let pol_az = atan2(dot(s_axis, up), dot(s_axis, right) + 1.0e-6);
        let fres = emf_fresnel_dielectric_stokes4(n_dot_v, n_water4, pol_az);
        let disp_sub = emf_refract_dispersive4(rd, n, vec4<f32>(1.0) / n_water4);

        // 2. Reflected sky & direct solar microfacet glint in pure spectral radiance
        let refl_raw = reflect(rd, n);
        let refl_dir = normalize(vec3<f32>(refl_raw.x, max(refl_raw.y, 0.012), refl_raw.z));
        let refl_sky = evaluate_sky_emf(refl_dir, sun_dir, lambdas_nm, t, warp_amp, fw_sun * 2.2, false);

        let beta_ext = emf_atmosphere_rayleigh_beta4(lambdas_nm) * 0.095
                     + emf_atmosphere_mie_beta4(lambdas_nm, 1.18) * 0.026
                     + emf_atmosphere_ozone_chappuis4(lambdas_nm) * 0.028;
        let am_sun = 1.0 / max(sun_dir.y + 0.075, 0.052);
        let solar_surf = emf_planck_spectral_radiance4(lambdas_nm, 5778.0, 5778.0) * 2.45
                       * emf_beer_lambert_transmittance4(beta_ext, am_sun * 0.92);

        let h_vec = safe_normalize3(v + sun_dir, vec3<f32>(0.0, 1.0, 0.0));
        let spec_core = pow(max(dot(n, h_vec), 0.0), mix(900.0, 48.0, rough)) * mix(11.0, 1.1, rough);
        let spec_broad = pow(max(dot(n, h_vec), 0.0), mix(72.0, 14.0, rough)) * 0.38;
        let glint_rad4 = solar_surf * fres.refl4 * (spec_core + spec_broad) * 5.2;

        // 3. Case-2 Beer-Lambert volumetric water shift (red absorbs first -> deep pelagic blue & emerald crest SSS)
        let sigma_w4 = emf_water_case2_absorption4(lambdas_nm, 0.72, 0.14);
        let beta_water_b = emf_atmosphere_rayleigh_beta4(lambdas_nm) * 0.012 + vec4<f32>(0.0045);
        let deep_albedo4 = beta_water_b / max(sigma_w4 + beta_water_b, vec4<f32>(1.0e-4));
        let deep_upwell4 = (solar_surf * max(sun_dir.y, 0.06) + refl_sky.rad4 * 0.35) * deep_albedo4 * disp_sub.cos_theta_t4 * 0.55;

        let sss_amt = clamp(dbg.sun_elev_azim_rough_sss.w, 0.0, 1.2);
        let crest_path_m = clamp(2.8 - hc * 3.4, 0.35, 5.5);
        let crest_trans4 = emf_beer_lambert_transmittance4(sigma_w4 * 2.4, crest_path_m);
        let forward_crest = pow(clamp(dot(v, -normalize(sun_dir + n * 0.36)), 0.0, 1.0), 3.0) * 1.45
                          + clamp((dot(n, sun_dir) + 0.45) / 1.45, 0.0, 1.0) * 0.35;
        let crest_sss4 = solar_surf * crest_trans4 * (sss_amt * forward_crest * smoothstep(-0.18, 0.48, hc) * 0.85);

        // 4. Breaking-crest whitecap lace foam (broadband Mie bubble scattering with 1610nm SWIR water absorption)
        let foam_macro = fbm2d(pos.xz * 2.8 + vec2<f32>(0.0, t * 0.42), 2u);
        let foam_lace = fbm2d(pos.xz * 9.5 - vec2<f32>(t * 0.55, t * 0.30), 2u);
        let break_driver = hc * 0.62 + (1.0 - n.y) * 1.35 + foam_macro * 0.18 + foam_lace * 0.14;
        let foam_fw = clamp(0.035 + dist * 0.0025, 0.035, 0.18);
        let lace_web = smoothstep(-0.22, 0.32, foam_lace);
        let foam_mask = (1.0 - smoothstep(-foam_fw, foam_fw, 0.54 - break_driver))
                      * (0.45 + 0.55 * lace_web)
                      * (1.0 - smoothstep(32.0, 110.0, dist)) * 0.82;
        let w_swir = smoothstep(vec4<f32>(1180.0), vec4<f32>(1480.0), lambdas_nm)
                   * (vec4<f32>(1.0) - smoothstep(vec4<f32>(2500.0), vec4<f32>(4000.0), lambdas_nm));
        let foam_refl4 = mix(vec4<f32>(0.86), vec4<f32>(0.24), w_swir);
        let foam_rad4 = (solar_surf * max(sun_dir.y + 0.25, 0.18) + refl_sky.rad4 * 0.55) * foam_refl4 * 0.72;

        // 5. LWIR 8-14um Kirchhoff ocean surface thermal self-emission (291.2 K SST, emissivity = 1 - R_fresnel)
        let w_lwir = smoothstep(vec4<f32>(4800.0), vec4<f32>(7500.0), lambdas_nm);
        let sst_k = 291.2 + hc * 0.8 - foam_mask * 1.1;
        let lwir_water4 = (vec4<f32>(1.0) - fres.refl4) * emf_planck_spectral_radiance4(lambdas_nm, sst_k, 295.0)
                        + fres.refl4 * refl_sky.rad4;

        let vis_water4 = mix(
            deep_upwell4 * fres.trans4 + crest_sss4 + refl_sky.rad4 * fres.refl4 + glint_rad4,
            foam_rad4,
            foam_mask
        );
        water_rad4 = mix(vis_water4, lwir_water4, w_lwir);

        let refl_i = dot(refl_sky.rad4 * fres.refl4 + glint_rad4, vec4<f32>(0.25));
        let brewster_qu = fres.stokes_qu_ratio * refl_i * clamp(1.0 - 0.55 * rough, 0.25, 1.0);
        water_qu = (brewster_qu + refl_sky.stokes_qu * dot(fres.refl4, vec4<f32>(0.25)) * 0.35) * (1.0 - foam_mask * 0.88);
        water_kelvin = sst_k;

        // 6. Wavelength-dependent Beer-Lambert marine aerosol haze over distance
        let haze_sigma4 = emf_atmosphere_rayleigh_beta4(lambdas_nm) * 0.0055 + emf_atmosphere_mie_beta4(lambdas_nm, 1.1) * 0.0085;
        let haze_trans4 = mix(emf_beer_lambert_transmittance4(haze_sigma4, dist), vec4<f32>(exp(-dist * 0.004)), w_lwir);
        let horiz_emf = evaluate_horizon_emf(normalize(vec3<f32>(rd.x, 0.015, rd.z)), sun_dir, lambdas_nm);
        water_rad4 = water_rad4 * haze_trans4 + horiz_emf.rad4 * (vec4<f32>(1.0) - haze_trans4);
        water_qu = mix(horiz_emf.stokes_qu, water_qu, dot(haze_trans4, vec4<f32>(0.25)));
    }

    var sample: EmfWaveSample;
    sample.radiance4 = mix(water_rad4, sky_state.rad4, horizon_aa);
    sample.stokes_quv = vec3<f32>(mix(water_qu, sky_state.stokes_qu, horizon_aa), 0.0);
    sample.kelvin_hint = mix(water_kelvin, sky_state.kelvin, horizon_aa);
    sample.band_mask = EMF_BAND_ALL_BIOPHYSICAL;
    sample.source_class = EMF_SRC_CONSTITUTIVE_BIOPHYSICAL;

    let scene_linear = emf_project_standpoint_linear_srgb(sample, lambdas_nm, standpoint, fail_hatch);

    let graded = grade_oklab_perceptual(
        scene_linear,
        dbg.exposure_contrast_chroma_grain.x,
        dbg.exposure_contrast_chroma_grain.y,
        dbg.exposure_contrast_chroma_grain.z
    );
    let out_rgb = master_display_output(
        graded,
        dbg.tonemap_epistemic_flags.x,
        in.pos.xy,
        t * 60.0,
        dbg.exposure_contrast_chroma_grain.w,
        true
    );
    return vec4<f32>(out_rgb, 1.0);
}
