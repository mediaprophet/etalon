import etalon::anvil::overrides;
import etalon::std::containers::{ArtisticDebugUniforms};
import etalon::std::math::{
    ETALON_TAU, fullscreen_triangle_ndc, fullscreen_triangle_uv,
    safe_normalize3, branchless_camera_right, critically_damped_spring
};
import etalon::std::noise::{worley2d_f1f2, fbm3d};
import etalon::std::color::{grade_oklab_perceptual, master_display_output};
import etalon::std::pbr::{evaluate_emf_cook_torrance4, evaluate_emf_sss4};
import etalon::std::sdf_aa::{smin_cubic, smax_cubic, sd_torus, sd_capsule, aa_pristine_grid2d, aa_isoline_rings};
import etalon::std::emf_core::{
    EMF_BAND_ALL_BIOPHYSICAL,
    EMF_SRC_CONSTITUTIVE_BIOPHYSICAL,
    emf_stratified_hero_wavelengths4,
    emf_make_dielectric_medium,
    emf_pack_lwir_emissivity_dt,
    emf_eval_multiband_reflectance4
};
import etalon::std::emf_optics::{
    emf_medium_ior4,
    emf_refract_dispersive4,
    emf_fresnel_dielectric_stokes4
};
import etalon::std::emf_shifts::{
    emf_beer_lambert_transmittance4,
    emf_airy_thin_film4,
    emf_planck_spectral_radiance4,
    emf_atmosphere_rayleigh_beta4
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

// Smooth-beveled bipyramidal hexagonal bio-quartz prism (zero 1px hard boolean crease lines)
fn sd_beveled_bio_crystal(p: vec3<f32>, r: f32) -> f32 {
    let q = abs(p);
    let hex_xy = max(q.x * 0.8660254 + q.z * 0.5, q.z) - r * 0.78;
    let crown = (q.x + q.z) * 0.52 + q.y * 0.72 - r * 0.88;
    let prism = smax_cubic(hex_xy, crown, 0.055);
    return smax_cubic(prism, length(p) - r * 1.06, 0.045);
}

fn map_organic_sculpture(p_in: vec3<f32>, t: f32, spring_omega: f32) -> vec2<f32> {
    let floor_d = p_in.y + 1.05;
    let p_center = p_in - vec3<f32>(0.0, 0.15, 0.0);
    let bound_sph = length(p_center) - 1.75;
    if (bound_sph > 0.25) {
        let fast_d = bound_sph + 0.15;
        let hit_id_fast = select(1.0, 2.0, floor_d < fast_d);
        return vec2<f32>(min(fast_d, floor_d), hit_id_fast);
    }

    let pulse_cycle = fract(t * 0.35) * 2.8;
    let spring = critically_damped_spring(0.84, 0.35, 1.0, spring_omega, pulse_cycle);
    let breath = spring.x;

    let c = cos(t * 0.24);
    let s = sin(t * 0.24);
    let p_rot = vec3<f32>(c * p_in.x + s * p_in.z, p_in.y - 0.15, -s * p_in.x + c * p_in.z);

    let twist = p_rot.y * 1.15 + sin(t * 0.5) * 0.35;
    let ct = cos(twist);
    let st = sin(twist);
    let q = vec3<f32>(ct * p_rot.x - st * p_rot.z, p_rot.y, st * p_rot.x + ct * p_rot.z);

    var d_flora = sd_torus(q, vec2<f32>(0.84 * breath, 0.25));
    for (var k: u32 = 0u; k < 6u; k = k + 1u) {
        let ang = f32(k) * (ETALON_TAU / 6.0) + 2.3999632;
        let tip = vec3<f32>(cos(ang) * 1.18, 0.46 + 0.24 * sin(f32(k) * 1.7 + t * 0.8), sin(ang) * 1.18) * breath;
        let petal = sd_capsule(p_rot, vec3<f32>(0.0, -0.14, 0.0), tip, 0.155);
        d_flora = smin_cubic(d_flora, petal, 0.25);
    }

    // Smooth-filleted central calyx socket (smax_cubic eliminates sharp boolean rim stepping!)
    let calyx_void = length(p_rot - vec3<f32>(0.0, 0.12, 0.0)) - 0.52 * breath;
    d_flora = smax_cubic(d_flora, -calyx_void, 0.085);

    var disp = 0.0;
    if (d_flora < 0.22) {
        disp = fbm3d(q * 2.55, 2u) * 0.024 * clamp(dbg.warp_spring_cutaway_lens.x * 0.55, 0.2, 1.4);
    }
    let organic_d = d_flora * 0.72 + disp;

    let p_cryst = vec3<f32>(ct * p_rot.x + st * p_rot.z, p_rot.y - 0.14, -st * p_rot.x + ct * p_rot.z);
    let crystal_d = sd_beveled_bio_crystal(p_cryst, 0.48 * breath) * 0.82;

    var best_d = organic_d;
    var hit_id = 1.0;
    if (crystal_d < best_d) {
        best_d = crystal_d;
        hit_id = 3.0;
    }
    if (floor_d < best_d) {
        best_d = floor_d;
        hit_id = 2.0;
    }
    return vec2<f32>(best_d, hit_id);
}

fn calc_normal(p: vec3<f32>, t: f32, omega: f32) -> vec3<f32> {
    let e = vec2<f32>(0.0020, -0.0020);
    return safe_normalize3(
        e.xyy * map_organic_sculpture(p + e.xyy, t, omega).x +
        e.yyx * map_organic_sculpture(p + e.yyx, t, omega).x +
        e.yxy * map_organic_sculpture(p + e.yxy, t, omega).x +
        e.xxx * map_organic_sculpture(p + e.xxx, t, omega).x,
        vec3<f32>(0.0, 1.0, 0.0)
    );
}

fn calc_soft_shadow(ro: vec3<f32>, rd: vec3<f32>, t: f32, omega: f32) -> f32 {
    var res = 1.0;
    var h_t = 0.05;
    for (var i: u32 = 0u; i < 12u; i = i + 1u) {
        let h = map_organic_sculpture(ro + rd * h_t, t, omega).x;
        res = min(res, 10.0 * max(h, 0.0) / h_t);
        if (res < 0.02 || h_t > 3.2) {
            break;
        }
        h_t += clamp(h, 0.04, 0.30);
    }
    return clamp(res, 0.0, 1.0);
}

fn calc_ao(pos: vec3<f32>, nor: vec3<f32>, t: f32, omega: f32) -> f32 {
    var occ = 0.0;
    var sca = 1.0;
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        let h = 0.03 + 0.12 * f32(i);
        let d = map_organic_sculpture(pos + h * nor, t, omega).x;
        occ += (h - d) * sca;
        sca *= 0.72;
    }
    return clamp(1.0 - 2.2 * occ, 0.12, 1.0);
}

fn eval_studio_env_spectrum4(dir: vec3<f32>, key_l: vec3<f32>, rim_l: vec3<f32>, lambdas_nm: vec4<f32>) -> vec4<f32> {
    let sky_scatter = emf_atmosphere_rayleigh_beta4(lambdas_nm);
    let dome_t = clamp(dir.y * 0.75 + 0.38, 0.0, 1.0);
    let dome = sky_scatter * (0.012 + 0.048 * dome_t);
    let key_softbox = emf_planck_spectral_radiance4(lambdas_nm, 5778.0, 5778.0) * pow(max(dot(dir, key_l), 0.0), 8.0) * 1.95;
    let rim_strip = sky_scatter * pow(max(dot(dir, rim_l), 0.0), 6.0) * 1.15;
    let horizon_band = emf_planck_spectral_radiance4(lambdas_nm, 4600.0, 5778.0) * exp(-abs(dir.y - 0.08) * 10.0) * 0.55;
    let w_lwir = smoothstep(vec4<f32>(4800.0), vec4<f32>(7500.0), lambdas_nm);
    let lwir_chamber = emf_planck_spectral_radiance4(lambdas_nm, 286.0, 305.0) * 0.45;
    return mix(dome + key_softbox + rim_strip + horizon_band, lwir_chamber, w_lwir);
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
    let yaw = dbg.camera_orbit_zoom.x;
    let pitch = clamp(dbg.camera_orbit_zoom.y, -0.25, 0.85);
    let radius = 2.62 / max(dbg.camera_orbit_zoom.z, 0.45);
    let ro = vec3<f32>(sin(yaw) * cos(pitch), sin(pitch) * 0.82 + 0.32, cos(yaw) * cos(pitch)) * radius;
    let aim_point = vec3<f32>(0.0, 0.04, 0.0);
    let fwd = safe_normalize3(aim_point - ro, vec3<f32>(0.0, 0.0, -1.0));
    let right = branchless_camera_right(fwd);
    let up = cross(right, fwd);
    let rd = safe_normalize3(fwd * 1.72 + right * screen.x + up * screen.y, vec3<f32>(0.0, 0.0, -1.0));

    @if(MOBILE_WEBGL2_PROFILE)
    let march_steps: u32 = 48u;
    @else
    let march_steps: u32 = 72u;
    let omega = clamp(dbg.warp_spring_cutaway_lens.y, 1.5, 14.0);
    var t_dist = 0.1;
    var mat_id = 0.0;
    var last_h = vec2<f32>(10.0, 0.0);
    for (var i: u32 = 0u; i < march_steps; i = i + 1u) {
        let h = map_organic_sculpture(ro + rd * t_dist, t, omega);
        last_h = h;
        if (h.x < 0.0018) {
            mat_id = h.y;
            break;
        }
        t_dist += max(h.x * 0.82, 0.0014);
        if (t_dist > 15.0) {
            break;
        }
    }
    if (mat_id < 0.5 && last_h.x < 0.015 && t_dist < 15.0) {
        mat_id = last_h.y;
    }

    let sun_elev = clamp(dbg.sun_elev_azim_rough_sss.x + 0.35, 0.15, 1.35);
    let sun_azim = dbg.sun_elev_azim_rough_sss.y;
    let key_l = safe_normalize3(vec3<f32>(cos(sun_azim) * cos(sun_elev), sin(sun_elev), sin(sun_azim) * cos(sun_elev)), vec3<f32>(0.5, 0.8, 0.3));
    let rim_l = safe_normalize3(vec3<f32>(-key_l.x, 0.38, -key_l.z), vec3<f32>(-0.5, 0.4, -0.6));

    let key_light4 = emf_planck_spectral_radiance4(lambdas_nm, 5778.0, 5778.0) * 3.10;
    let rim_light4 = emf_atmosphere_rayleigh_beta4(lambdas_nm) * 1.45;
    let bg_spec4 = emf_atmosphere_rayleigh_beta4(lambdas_nm) * (0.012 + 0.042 * clamp(rd.y * 0.8 + 0.4, 0.0, 1.0))
                 + rim_light4 * pow(max(dot(rd, rim_l), 0.0), 10.0) * 0.25;
    let w_lwir = smoothstep(vec4<f32>(4800.0), vec4<f32>(7500.0), lambdas_nm);
    let bg_total4 = mix(bg_spec4, emf_planck_spectral_radiance4(lambdas_nm, 286.0, 305.0) * 0.45, w_lwir);

    let hit = (t_dist < 15.0) && (mat_id > 0.5);
    let pos = ro + rd * min(t_dist, 15.0);
    let grid = aa_pristine_grid2d(pos.xz * 1.5, vec2<f32>(0.024));
    let fail_hatch = aa_isoline_rings((in.uv.x + in.uv.y) * 48.0, 1.0, 1.35);

    var rad4 = bg_total4;
    var stokes_quv = vec3<f32>(0.0);
    var kelvin_hint = 286.0;

    if (hit) {
        let v = -rd;
        let rough = clamp(dbg.sun_elev_azim_rough_sss.z, 0.05, 0.85);
        if (mat_id > 2.5) {
            // Mat 3: High-Dispersion Bio-Quartz / Rutile Crystal Nucleus — Snell Dispersion & Wavelength-Selective TIR!
            let n_cryst = calc_normal(pos, t, omega);
            let n_dot_v = clamp(dot(n_cryst, v), 0.002, 1.0);
            // High Cauchy dispersion B = 5.4e4 nm^2 so red (650nm) and violet/UV (350-425nm) angularly separate cleanly!
            let crystal_med = emf_make_dielectric_medium(1.62, 5.4e4, 3.2e9, vec3<f32>(0.0), 1.0, 297.0);
            let n_ior4 = emf_medium_ior4(crystal_med, lambdas_nm);

            let s_axis = cross(n_cryst, v);
            let pol_az = atan2(dot(s_axis, up), dot(s_axis, right) + 1.0e-6);
            let fres_in = emf_fresnel_dielectric_stokes4(n_dot_v, n_ior4, pol_az);
            let disp_in = emf_refract_dispersive4(rd, n_cryst, vec4<f32>(1.0) / n_ior4);

            // Internal chord & exit dispersive refraction + branchless wavelength-selective TIR!
            let chord_m = 0.58;
            let p_exit = pos + disp_in.hero_dir * chord_m;
            let n_exit = safe_normalize3(p_exit - vec3<f32>(0.0, 0.28, 0.0), -n_cryst);
            let disp_out = emf_refract_dispersive4(disp_in.hero_dir, -n_exit, n_ior4);
            let lane1_dir = safe_normalize3(mix(disp_out.hero_dir, disp_out.lane2_dir, 0.52), disp_out.hero_dir);

            let env_l0 = eval_studio_env_spectrum4(disp_out.hero_dir, key_l, rim_l, lambdas_nm);
            let env_l1 = eval_studio_env_spectrum4(lane1_dir, key_l, rim_l, lambdas_nm);
            let env_l2 = eval_studio_env_spectrum4(disp_out.lane2_dir, key_l, rim_l, lambdas_nm);
            let env_l3 = eval_studio_env_spectrum4(disp_out.lane3_dir, key_l, rim_l, lambdas_nm);
            let refr_env4 = vec4<f32>(env_l0.x, env_l1.y, env_l2.z, env_l3.w) * 1.85;

            // Internal trace-tourmaline Beer-Lambert tint + prismatic wavelength-selective TIR fire!
            let sigma_cryst4 = vec4<f32>(0.95, 0.24, 0.16, 0.38)
                             + smoothstep(vec4<f32>(1100.0), vec4<f32>(1550.0), lambdas_nm) * 1.8;
            let internal_trans4 = emf_beer_lambert_transmittance4(sigma_cryst4, chord_m);
            let tir_fire4 = (vec4<f32>(env_l0.x, env_l1.y, env_l2.z, env_l3.w) * 0.8 + vec4<f32>(0.35, 0.55, 0.95, 1.25))
                          * disp_out.tir_mask4 * 0.92;

            let refl_dir = reflect(rd, n_cryst);
            let refl_env4 = eval_studio_env_spectrum4(refl_dir, key_l, rim_l, lambdas_nm) * 1.15;
            let h_key = safe_normalize3(v + key_l, vec3<f32>(0.0, 1.0, 0.0));
            let spec_spark4 = key_light4 * fres_in.refl4 * pow(max(dot(n_cryst, h_key), 0.0), 180.0) * 6.5;

            let vis_cryst4 = fres_in.trans4 * refr_env4 * internal_trans4 + tir_fire4 + fres_in.refl4 * refl_env4 + spec_spark4;
            let lwir_cryst4 = (vec4<f32>(1.0) - fres_in.refl4) * emf_planck_spectral_radiance4(lambdas_nm, 299.0, 305.0);
            rad4 = mix(vis_cryst4, lwir_cryst4, w_lwir);
            stokes_quv = vec3<f32>(fres_in.stokes_qu_ratio * dot(fres_in.refl4 * refl_env4 + spec_spark4 + tir_fire4, vec4<f32>(0.25)), 0.0);
            kelvin_hint = 299.0;
        } else if (mat_id < 1.5) {
            // Mat 1: Living Botanical Fronds & Vascular Sap Veins — Calibrated Chlorophyll-a (532nm peak, 425/660nm wells) + NIR Red-Edge!
            let n_base = calc_normal(pos, t, omega);
            let ao = calc_ao(pos, n_base, t, omega);
            let shadow = calc_soft_shadow(pos + n_base * 0.015, key_l, t, omega);
            let cell_uv = pos.xy * 6.0 + pos.yz * 3.6;
            let cells = worley2d_f1f2(cell_uv, 0.9);
            let cell_edge = cells.y - cells.x;
            let vein_mask = 1.0 - smoothstep(0.02, 0.16, cell_edge);
            let n_org = safe_normalize3(n_base + vec3<f32>(cells.x - 0.35, cell_edge - 0.25, cells.y - 0.5) * 0.14, n_base);
            let sss_amt = clamp(dbg.sun_elev_azim_rough_sss.w, 0.05, 1.25);
            let radial_r = clamp(length(pos.xz) * 0.78, 0.0, 1.0);
            let thickness = clamp(0.88 - radial_r * 0.55 - (1.0 - ao) * 0.25, 0.10, 0.92);

            // True chlorophyll-a Jakob-Hanika parabola f(u)=-38*(u-0.38)^2+0.15 (R_425=6.5%, R_485=33%, R_532=57%, R_650=4.4%)
            let e0_jade = vec4<f32>(-38.0, 28.88, -5.337, 0.45);
            let e0_tip = vec4<f32>(-32.0, 21.80, -3.450, 0.52);
            let e0_vein = vec4<f32>(11.5, -3.20, -1.550, 0.58);
            let e0 = mix(mix(e0_jade, e0_tip, radial_r), e0_vein, vein_mask * 0.68);

            // E1: UV 350nm pollinator nectar guide on petal tips, NIR 850nm mesophyll plateau (0.62), SWIR 1610nm water band (0.14)
            let uv_nectar_guide = mix(0.035, 0.86, smoothstep(0.38, 0.88, radial_r) * (0.42 + 0.58 * cells.x));
            let nir_mesophyll = mix(0.62, 0.44, vein_mask);
            let swir_hydration = mix(0.16, 0.07, vein_mask);
            let leaf_kelvin = mix(294.5, 314.0, vein_mask);
            let packed_lwir = emf_pack_lwir_emissivity_dt(0.97, leaf_kelvin - 305.0);
            let e1 = vec4<f32>(uv_nectar_guide, nir_mesophyll, swir_hydration, packed_lwir);

            let bio_refl4 = emf_eval_multiband_reflectance4(e0, e1, lambdas_nm);

            let cuticle_med = emf_make_dielectric_medium(1.45, 5.2e3, 0.0, vec3<f32>(0.0), 1.0, leaf_kelvin);
            let n_cuticle4 = emf_medium_ior4(cuticle_med, lambdas_nm);
            let n_dot_v = clamp(dot(n_org, v), 0.002, 1.0);
            let s_axis = cross(n_org, v);
            let pol_az = atan2(dot(s_axis, up), dot(s_axis, right) + 1.0e-6);
            let fres_cuticle = emf_fresnel_dielectric_stokes4(n_dot_v, n_cuticle4, pol_az);
            let airy_irid4 = emf_airy_thin_film4(n_dot_v, 410.0 + cells.x * 165.0, n_cuticle4, lambdas_nm);

            let brdf_key = evaluate_emf_cook_torrance4(n_org, v, key_l, bio_refl4, fres_cuticle, key_light4 * shadow, rough * 0.82, 0.04, ao);
            let brdf_rim = evaluate_emf_cook_torrance4(n_org, v, rim_l, bio_refl4, fres_cuticle, rim_light4, rough * 0.65, 0.08, ao);

            // Foliar mesophyll + vascular hemoglobin/anthocyanin translucent transmittance spectrum
            let trans_spec4 = mix(bio_refl4 * 1.25, vec4<f32>(0.78, 0.36, 0.14, 0.06), vein_mask * 0.55 + 0.22);
            let sss4 = evaluate_emf_sss4(n_org, v, key_l, trans_spec4, key_light4, thickness, sss_amt) * 0.92
                     + evaluate_emf_sss4(n_org, v, rim_l, trans_spec4, rim_light4, thickness, sss_amt * 0.9) * 0.88;

            let irid_coat4 = airy_irid4 * fres_cuticle.refl4 * (key_light4 * shadow * 0.75 + rim_light4 * 0.85) * 1.35;
            let vis_flora4 = brdf_key.radiance4 + brdf_rim.radiance4 + sss4 + irid_coat4 + bio_refl4 * ao * 0.14;
            let lwir_flora4 = emf_planck_spectral_radiance4(lambdas_nm, leaf_kelvin, 305.0) * 0.97;

            rad4 = mix(vis_flora4, lwir_flora4, w_lwir);
            stokes_quv = vec3<f32>((brdf_key.stokes_qu + brdf_rim.stokes_qu) * (1.0 - dot(w_lwir, vec4<f32>(0.25))), 0.0);
            kelvin_hint = leaf_kelvin;
        } else {
            // Mat 2: Dark Obsidian Dielectric Studio Grid Stage (289.0 K)
            let shadow = calc_soft_shadow(pos + vec3<f32>(0.0, 0.02, 0.0), key_l, t, omega);
            let floor_fade = exp(-length(pos.xz) * 0.22);
            let grid_line = grid * floor_fade * 0.85;
            let dark_base4 = vec4<f32>(0.014, 0.020, 0.032, 0.036);
            let cyan_grid4 = emf_atmosphere_rayleigh_beta4(lambdas_nm) * 0.26;
            let w_vis_fl = vec4<f32>(1.0) - smoothstep(vec4<f32>(720.0), vec4<f32>(820.0), lambdas_nm);
            let floor_refl4 = mix(vec4<f32>(0.035), mix(dark_base4, cyan_grid4, grid_line), w_vis_fl);

            let n_fl = vec3<f32>(0.0, 1.0, 0.0);
            let fres_fl = emf_fresnel_dielectric_stokes4(clamp(dot(n_fl, v), 0.002, 1.0), vec4<f32>(1.52), 0.0);
            let brdf_fl = evaluate_emf_cook_torrance4(n_fl, v, key_l, floor_refl4, fres_fl, key_light4 * shadow, 0.22, 0.10, 0.92);
            let vis_fl4 = brdf_fl.radiance4 + floor_refl4 * 0.22;
            let lwir_fl4 = emf_planck_spectral_radiance4(lambdas_nm, 289.0, 305.0) * 0.58;
            rad4 = mix(vis_fl4, lwir_fl4, w_lwir);
            stokes_quv = vec3<f32>(brdf_fl.stokes_qu, 0.0);
            kelvin_hint = 289.0;
        }

        let fog_t = 1.0 - exp(-t_dist * 0.042);
        rad4 = mix(rad4, bg_total4, fog_t);
        stokes_quv *= (1.0 - fog_t);
    }

    var sample: EmfWaveSample;
    sample.radiance4 = rad4;
    sample.stokes_quv = stokes_quv;
    sample.kelvin_hint = kelvin_hint;
    sample.band_mask = EMF_BAND_ALL_BIOPHYSICAL;
    sample.source_class = EMF_SRC_CONSTITUTIVE_BIOPHYSICAL;

    let scene_rgb = emf_project_standpoint_linear_srgb(sample, lambdas_nm, standpoint, fail_hatch);

    let graded = grade_oklab_perceptual(
        scene_rgb,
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
