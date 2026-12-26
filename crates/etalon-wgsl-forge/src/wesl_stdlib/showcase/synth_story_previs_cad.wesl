import etalon::anvil::overrides;
import etalon::std::containers::{ArtisticDebugUniforms};
import etalon::std::math::{
    fullscreen_triangle_ndc, fullscreen_triangle_uv,
    safe_normalize3, branchless_camera_right, oct_encode_normal
};
import etalon::std::color::{grade_oklab_perceptual, master_display_output};
import etalon::std::pbr::{evaluate_emf_cook_torrance4};
import etalon::std::sdf_aa::{
    sd_box3, sd_cylinder_y, sd_torus, smax_cubic,
    aa_isoline_rings, aa_pristine_grid2d
};
import etalon::std::emf_core::{
    EMF_BAND_PAR_VISIBLE,
    EMF_BAND_ALL_BIOPHYSICAL,
    EMF_SRC_CALIBRATED_MEASUREMENT,
    EMF_SRC_INFERRED_METAMERIC_VIS_ONLY,
    EMF_STANDPOINT_PHOTOPIC_CIE1931,
    EMF_STANDPOINT_SYNTH_PREVIS_4UP,
    emf_stratified_hero_wavelengths4,
    emf_pack_lwir_emissivity_dt,
    emf_eval_multiband_reflectance4
};
import etalon::std::emf_optics::{
    EmfFresnelStokes4,
    emf_fresnel_dielectric_stokes4,
    emf_fresnel_conductor_spectral4,
    emf_conductor_copper_eta4,
    emf_conductor_copper_kappa4,
    emf_conductor_titanium_eta4,
    emf_conductor_titanium_kappa4
};
import etalon::std::emf_shifts::{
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

// Scene_0x55 AERMP Thermal Recovery Skid CAD Assembly + Live Bijective SDFB Section Cutaway
fn map_cad_assembly(p: vec3<f32>, t: f32, cut_offset: f32) -> vec3<f32> {
    let floor_d = p.y + 1.08;
    let bound_box = sd_box3(p - vec3<f32>(0.0, -0.05, 0.0), vec3<f32>(1.85, 1.15, 1.45));
    if (bound_box > 0.25) {
        let fast_d = bound_box + 0.12;
        let take_fl = floor_d < fast_d;
        return vec3<f32>(select(fast_d, floor_d, take_fl), select(1.0, 5.0, take_fl), 0.0);
    }

    let px = p.yxz;
    let outer_cyl = sd_cylinder_y(px, 1.18, 0.84);
    let inner_bore = sd_cylinder_y(px, 1.28, 0.64);
    let fin_groove = smoothstep(-0.2, 0.6, sin(p.x * 28.0)) * 0.045 * step(abs(p.x), 0.98);
    let end_flange = min(
        sd_cylinder_y(px - vec3<f32>(0.0, 1.12, 0.0), 0.07, 0.94),
        sd_cylinder_y(px + vec3<f32>(0.0, 1.12, 0.0), 0.07, 0.94)
    );
    let housing_raw = max(min(outer_cyl - fin_groove, end_flange), -inner_bore);

    let d_cut = (p.z * 0.78 + p.y * 0.62) - (cut_offset * 0.75 + 0.04);
    let housing = smax_cubic(housing_raw, d_cut, 0.010);
    let is_cut_wall = select(0.0, 1.0, abs(housing - d_cut) < 0.026 && housing_raw < 0.02);

    let cell_x = clamp(round(p.x * 3.0) / 3.0, -0.6667, 0.6667);
    let coil_local = vec3<f32>(p.y, p.x - cell_x, p.z);
    let coils_bound = sd_torus(coil_local, vec2<f32>(0.48, 0.078));

    let ang = t * 1.65;
    let ca = cos(ang);
    let sa = sin(ang);
    let pr = vec3<f32>(p.x, ca * p.y - sa * p.z, sa * p.y + ca * p.z);
    let shaft = sd_cylinder_y(pr.yxz, 1.44, 0.19);
    let blade_a = sd_box3(pr, vec3<f32>(0.86, 0.032, 0.36));
    let blade_b = sd_box3(pr, vec3<f32>(0.86, 0.36, 0.032));
    let rotor = min(shaft, min(blade_a, blade_b));

    let cradle_l = sd_box3(p - vec3<f32>(-0.88, -0.68, 0.0), vec3<f32>(0.14, 0.34, 0.68));
    let cradle_r = sd_box3(p - vec3<f32>(0.88, -0.68, 0.0), vec3<f32>(0.14, 0.34, 0.68));
    let base_pad = sd_box3(p - vec3<f32>(0.0, -0.96, 0.0), vec3<f32>(1.58, 0.10, 1.12)) - 0.025;
    let pad = max(min(base_pad, min(cradle_l, cradle_r)), -inner_bore);

    var d = housing;
    var pid = 1.0;
    var cut_flag = is_cut_wall;

    let take_coil = coils_bound < d;
    d = select(d, coils_bound, take_coil);
    pid = select(pid, 2.0, take_coil);
    cut_flag = select(cut_flag, 0.0, take_coil);

    let take_rotor = rotor < d;
    d = select(d, rotor, take_rotor);
    pid = select(pid, 3.0, take_rotor);
    cut_flag = select(cut_flag, 0.0, take_rotor);

    let take_pad = pad < d;
    d = select(d, pad, take_pad);
    pid = select(pid, 4.0, take_pad);
    cut_flag = select(cut_flag, 0.0, take_pad);

    let take_floor = floor_d < d;
    d = select(d, floor_d, take_floor);
    pid = select(pid, 5.0, take_floor);
    cut_flag = select(cut_flag, 0.0, take_floor);

    return vec3<f32>(d, pid, cut_flag);
}

fn calc_cad_normal(p: vec3<f32>, t: f32, cut_offset: f32) -> vec3<f32> {
    let e = vec2<f32>(0.0015, -0.0015);
    return safe_normalize3(
        e.xyy * map_cad_assembly(p + e.xyy, t, cut_offset).x +
        e.yyx * map_cad_assembly(p + e.yyx, t, cut_offset).x +
        e.yxy * map_cad_assembly(p + e.yxy, t, cut_offset).x +
        e.xxx * map_cad_assembly(p + e.xxx, t, cut_offset).x,
        vec3<f32>(0.0, 1.0, 0.0)
    );
}

fn cryptomatte_id_palette(pid: f32) -> vec3<f32> {
    var col = vec3<f32>(0.10, 0.14, 0.22);
    col = select(col, vec3<f32>(0.16, 0.74, 0.98), abs(pid - 1.0) < 0.25);
    col = select(col, vec3<f32>(0.98, 0.44, 0.14), abs(pid - 2.0) < 0.25);
    col = select(col, vec3<f32>(0.26, 0.94, 0.48), abs(pid - 3.0) < 0.25);
    col = select(col, vec3<f32>(0.82, 0.32, 0.96), abs(pid - 4.0) < 0.25);
    return col;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let res = max(dbg.resolution_time.xy, vec2<f32>(1.0));
    let t = dbg.resolution_time.z;
    let aspect = res.x / res.y;
    let standpoint = dbg.tonemap_epistemic_flags.y;
    let is_previs_4up = standpoint == EMF_STANDPOINT_SYNTH_PREVIS_4UP;
    let sim_standpoint = select(standpoint, EMF_STANDPOINT_PHOTOPIC_CIE1931, is_previs_4up);
    let jitter_gain = clamp(dbg.warp_spring_cutaway_lens.w, 0.0, 1.0);
    let lambdas_nm = emf_stratified_hero_wavelengths4(sim_standpoint, in.pos.xy, t * 60.0, jitter_gain);

    let view_uv = select(in.uv, fract(in.uv * 2.0), is_previs_4up);
    let screen = vec2<f32>((view_uv.x * 2.0 - 1.0) * aspect, 1.0 - view_uv.y * 2.0);

    let yaw = dbg.camera_orbit_zoom.x + 0.18;
    let pitch = clamp(dbg.camera_orbit_zoom.y + 0.24, -0.2, 0.85);
    let cam_dist = 3.15 / max(dbg.camera_orbit_zoom.z, 0.45);
    let ro = vec3<f32>(sin(yaw) * cos(pitch), sin(pitch) * 0.88 + 0.20, cos(yaw) * cos(pitch)) * cam_dist;
    let fwd = safe_normalize3(vec3<f32>(0.0, -0.10, 0.0) - ro, vec3<f32>(0.0, 0.0, -1.0));
    let right = branchless_camera_right(fwd);
    let up = cross(right, fwd);
    let rd = safe_normalize3(fwd * 1.75 + right * screen.x + up * screen.y, vec3<f32>(0.0, 0.0, -1.0));

    let cut_offset = dbg.warp_spring_cutaway_lens.z;

    @if(MOBILE_WEBGL2_PROFILE)
    let cad_steps: u32 = 46u;
    @else
    let cad_steps: u32 = 64u;
    var dist = 0.1;
    var part_id = 0.0;
    var cut_wall = 0.0;
    for (var i: u32 = 0u; i < cad_steps; i = i + 1u) {
        let m = map_cad_assembly(ro + rd * dist, t, cut_offset);
        let hit_now = m.x < 0.0020;
        part_id = select(part_id, m.y, hit_now);
        cut_wall = select(cut_wall, m.z, hit_now);
        if (hit_now || dist > 15.0) {
            break;
        }
        dist += max(m.x * 0.84, 0.0016);
    }

    let hit = (dist < 15.0) && (part_id > 0.5);
    let pos = ro + rd * min(dist, 15.0);
    let grid = aa_pristine_grid2d(pos.xz * 1.6, vec2<f32>(0.024));
    let hatch = aa_isoline_rings((pos.x - pos.y) * 20.0, 1.0, 1.4);
    let fail_hatch = aa_isoline_rings((view_uv.x + view_uv.y) * 44.0, 1.0, 1.35);

    let key_l = safe_normalize3(vec3<f32>(0.58, 0.82, 0.62), vec3<f32>(0.5, 0.8, 0.3));
    let fill_l = safe_normalize3(vec3<f32>(-0.72, 0.42, 0.35), vec3<f32>(-0.6, 0.4, 0.3));

    let key_light4 = emf_planck_spectral_radiance4(lambdas_nm, 5750.0, 5800.0) * 3.15;
    let fill_light4 = emf_planck_spectral_radiance4(lambdas_nm, 7800.0, 5800.0) * emf_atmosphere_rayleigh_beta4(lambdas_nm) * 1.45;
    let w_lwir = smoothstep(vec4<f32>(4800.0), vec4<f32>(7500.0), lambdas_nm);
    let bg_vis4 = emf_atmosphere_rayleigh_beta4(lambdas_nm) * (0.018 + 0.048 * view_uv.y);
    let bg_lwir4 = emf_planck_spectral_radiance4(lambdas_nm, 286.0, 305.0) * 0.48;
    let bg_spec4 = mix(bg_vis4, bg_lwir4, w_lwir);

    var n = vec3<f32>(0.0, 1.0, 0.0);
    var rad4 = bg_spec4;
    var stokes_quv = vec3<f32>(0.0);
    var kelvin_hint = 286.0;
    var band_mask = EMF_BAND_ALL_BIOPHYSICAL;
    var source_class = EMF_SRC_CALIBRATED_MEASUREMENT;

    if (hit) {
        let is_housing = abs(part_id - 1.0) < 0.25;
        let is_coil = abs(part_id - 2.0) < 0.25;
        let is_rotor = abs(part_id - 3.0) < 0.25;
        let is_pad = abs(part_id - 4.0) < 0.25;
        let is_floor = part_id > 4.5;

        n = select(calc_cad_normal(pos, t, cut_offset), vec3<f32>(0.0, 1.0, 0.0), is_floor);
        let v = -rd;
        let n_dot_v = clamp(dot(n, v), 0.002, 1.0);
        let s_axis = cross(n, v);
        let pol_az = atan2(dot(s_axis, up), dot(s_axis, right) + 1.0e-6);
        let base_rough = clamp(dbg.sun_elev_azim_rough_sss.z, 0.08, 0.65);

        // Complex-IOR Maxwell conductor Fresnel (Titanium housing/rotor, Copper 580nm plasma-edge coils) vs Dielectric pad/floor
        let ti_fres = emf_fresnel_conductor_spectral4(
            n_dot_v,
            emf_conductor_titanium_eta4(lambdas_nm),
            emf_conductor_titanium_kappa4(lambdas_nm),
            pol_az
        );
        let cu_fres = emf_fresnel_conductor_spectral4(
            n_dot_v,
            emf_conductor_copper_eta4(lambdas_nm),
            emf_conductor_copper_kappa4(lambdas_nm),
            pol_az
        );
        let diel_fres = emf_fresnel_dielectric_stokes4(n_dot_v, vec4<f32>(1.54), pol_az);

        var fres: EmfFresnelStokes4 = ti_fres;
        if (is_coil) {
            fres = cu_fres;
        } else if (is_pad || is_floor) {
            fres = diel_fres;
        }

        // Diffuse / micro-scattered substrate spectrum (for brushed metal valleys, pad, and studio grid floor)
        var diff_refl4 = ti_fres.refl4 * 0.75;
        var metallic = 0.86;
        var rough = base_rough;
        var lwir_emissivity = 0.62;

        let thermal_load = clamp(dbg.sun_elev_azim_rough_sss.w, 0.0, 1.1);
        let axial_heat = clamp(0.82 - abs(pos.x) * 0.42 + 0.12 * sin(t * 2.0), 0.0, 1.0);
        var surf_kelvin = 304.0 + 16.0 * axial_heat * thermal_load;

        if (is_coil) {
            diff_refl4 = cu_fres.refl4 * 0.88;
            metallic = 0.94;
            rough = base_rough * 0.58;
            lwir_emissivity = 0.78;
            surf_kelvin = 336.0 + 34.0 * axial_heat * (0.45 + 0.65 * thermal_load);
        } else if (is_rotor) {
            diff_refl4 = clamp(ti_fres.refl4 * 1.15, vec4<f32>(0.0), vec4<f32>(0.96));
            metallic = 0.90;
            rough = base_rough * 0.72;
            lwir_emissivity = 0.54;
            surf_kelvin = 312.0 + 8.0 * thermal_load;
        } else if (is_pad) {
            // Part 4 intentionally carries legacy visible-only inferred metameric metadata -> fails closed in UV/NDVI/LWIR/Stokes!
            let e0_pad = vec4<f32>(-0.2, -0.15, -1.35, 0.0);
            let e1_pad = vec4<f32>(0.10, 0.10, 0.10, emf_pack_lwir_emissivity_dt(0.90, -4.0));
            diff_refl4 = emf_eval_multiband_reflectance4(e0_pad, e1_pad, lambdas_nm);
            metallic = 0.18;
            rough = 0.38;
            lwir_emissivity = 0.90;
            surf_kelvin = 294.0;
            band_mask = EMF_BAND_PAR_VISIBLE;
            source_class = EMF_SRC_INFERRED_METAMERIC_VIS_ONLY;
        } else if (is_floor) {
            let grid_line = grid * exp(-length(pos.xz) * 0.22);
            let e0_fl = mix(vec4<f32>(-0.4, -0.3, -1.80, 0.0), vec4<f32>(-2.6, -1.2, 0.42, 0.0), grid_line);
            let e1_fl = vec4<f32>(mix(0.04, 0.38, grid_line), mix(0.05, 0.24, grid_line), mix(0.05, 0.20, grid_line), emf_pack_lwir_emissivity_dt(0.94, -8.0));
            diff_refl4 = emf_eval_multiband_reflectance4(e0_fl, e1_fl, lambdas_nm);
            metallic = 0.10;
            rough = 0.28;
            lwir_emissivity = 0.94;
            surf_kelvin = 290.0;
        }

        let brdf_key = evaluate_emf_cook_torrance4(n, v, key_l, diff_refl4, fres, key_light4, rough, metallic, 1.0);
        let brdf_fill = evaluate_emf_cook_torrance4(n, v, fill_l, diff_refl4, fres, fill_light4, rough, metallic, 1.0);

        // Studio specular environment reflection so complex-IOR Titanium & 580nm plasma-edge Copper gleam realistically!
        let refl_dir = reflect(rd, n);
        let env_sky_t = clamp(refl_dir.y * 0.65 + 0.45, 0.0, 1.0);
        let env_dome4 = emf_planck_spectral_radiance4(lambdas_nm, 6200.0, 5800.0) * (0.14 + 0.42 * env_sky_t)
                      + key_light4 * pow(max(dot(refl_dir, key_l), 0.0), 10.0) * 0.48
                      + fill_light4 * pow(max(dot(refl_dir, fill_l), 0.0), 6.0) * 0.42;
        let cavity_ao = clamp(0.55 + 0.45 * length(pos.yz) + select(0.0, 0.2, is_floor), 0.45, 1.0);
        var vis_lit4 = (brdf_key.radiance4 + brdf_fill.radiance4 + env_dome4 * fres.refl4 * metallic * (1.0 - rough * 0.55) + diff_refl4 * 0.10) * cavity_ao;

        // SDFB Section Cutaway Wall: cross-section laser hatch + conducted heat-flux visual indicator
        if (is_housing && cut_wall > 0.5) {
            surf_kelvin = 332.0 + 28.0 * axial_heat * (0.4 + 0.6 * thermal_load);
            lwir_emissivity = 0.92;
            let cut_glow4 = emf_planck_spectral_radiance4(lambdas_nm, 2400.0 + 1600.0 * axial_heat, 4800.0);
            vis_lit4 = mix(vis_lit4 * 0.35, cut_glow4 * 1.45, 0.40 + 0.58 * hatch);
        }

        // Physical Kirchhoff 8-14um LWIR thermal self-emission across 286K (cold floor) -> 318K (fins) -> 368K (copper coils)
        let coil_bounce_lwir4 = select(
            emf_planck_spectral_radiance4(lambdas_nm, 358.0, 305.0) * (1.0 - lwir_emissivity) * 0.48,
            vec4<f32>(0.0),
            is_floor
        );
        let floor_cool_scale = select(1.0, 0.62, is_floor);
        let lwir_lit4 = emf_planck_spectral_radiance4(lambdas_nm, surf_kelvin, 305.0) * lwir_emissivity * floor_cool_scale + coil_bounce_lwir4;

        let fog_t = 1.0 - exp(-dist * 0.04);
        rad4 = mix(mix(vis_lit4, lwir_lit4, w_lwir), bg_spec4, fog_t);
        stokes_quv = vec3<f32>((brdf_key.stokes_qu + brdf_fill.stokes_qu + fres.stokes_qu_ratio * dot(env_dome4 * fres.refl4, vec4<f32>(0.25)) * metallic * 0.55) * (1.0 - fog_t), 0.0);
        kelvin_hint = surf_kelvin;
    }

    var sample: EmfWaveSample;
    sample.radiance4 = rad4;
    sample.stokes_quv = stokes_quv;
    sample.kelvin_hint = kelvin_hint;
    sample.band_mask = band_mask;
    sample.source_class = source_class;

    var beauty_rgb = emf_project_standpoint_linear_srgb(sample, lambdas_nm, sim_standpoint, fail_hatch);

    // Standpoint 6: Synth Storytelling Full-Frame 4-Quadrant Previs Conditioning Sheet (TL: EMF Beauty | TR: Depth | BL: Normal | BR: Cryptomatte)
    if (is_previs_4up) {
        let qx = in.uv.x > 0.5;
        let qy = in.uv.y > 0.5;
        let is_assembly = hit && (part_id < 4.5);
        let depth_norm = clamp(1.0 - (dist - 1.6) / 3.4, 0.04, 1.0);
        let depth_vis = select(vec3<f32>(0.02, 0.03, 0.05), vec3<f32>(depth_norm), hit);
        let oct_n = oct_encode_normal(n);
        let norm_vis = select(vec3<f32>(0.04, 0.05, 0.08), n * 0.5 + vec3<f32>(0.5) + vec3<f32>(oct_n, 0.0) * 0.001, hit);
        let crypto_vis = select(vec3<f32>(0.03, 0.04, 0.06), cryptomatte_id_palette(part_id), is_assembly);
        var quad_rgb = beauty_rgb;
        quad_rgb = select(quad_rgb, depth_vis, qx && !qy);
        quad_rgb = select(quad_rgb, norm_vis, !qx && qy);
        quad_rgb = select(quad_rgb, crypto_vis, qx && qy);
        let border = smoothstep(0.0035, 0.0012, abs(in.uv.x - 0.5)) + smoothstep(0.005, 0.0018, abs(in.uv.y - 0.5));
        beauty_rgb = mix(quad_rgb, vec3<f32>(0.28, 0.78, 0.98), clamp(border, 0.0, 1.0));
    }

    let graded = grade_oklab_perceptual(
        beauty_rgb,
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
