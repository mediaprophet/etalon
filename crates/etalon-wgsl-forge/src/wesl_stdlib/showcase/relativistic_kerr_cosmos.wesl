import etalon::anvil::overrides;
import etalon::std::containers::{ArtisticDebugUniforms};
import etalon::std::math::{
    fullscreen_triangle_ndc, fullscreen_triangle_uv,
    safe_normalize3, branchless_camera_right
};
import etalon::std::noise::{fbm2d, hash22_unit};
import etalon::std::color::{grade_oklab_perceptual, master_display_output};
import etalon::std::sdf_aa::{aa_isoline_rings};
import etalon::std::emf_core::{
    EMF_BAND_ALL_BIOPHYSICAL,
    EMF_SRC_CONSTITUTIVE_BIOPHYSICAL,
    emf_stratified_hero_wavelengths4
};
import etalon::std::emf_shifts::{
    emf_planck_spectral_radiance4,
    emf_doppler_shift_wavelengths4,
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

// Rest-frame Planck emission evaluated at relativistic Doppler-shifted wavelengths lambda_emit = lambda_obs / D
fn doppler_planck_emf4(lambdas_obs_nm: vec4<f32>, temp_k: f32, d_factor: f32) -> vec4<f32> {
    let d_clamped = clamp(d_factor, 0.28, 4.5);
    let wl_obs_um = max(lambdas_obs_nm * 1.0e-3, vec4<f32>(0.08));
    let wl_emit_um = emf_doppler_shift_wavelengths4(wl_obs_um, d_clamped);
    let hc_k_um = 14387.77;
    let x_emit = clamp(vec4<f32>(hc_k_um) / (wl_emit_um * max(temp_k, 50.0)), vec4<f32>(0.08), vec4<f32>(58.0));
    let x_ref = clamp(vec4<f32>(hc_k_um) / (wl_obs_um * 5800.0), vec4<f32>(0.08), vec4<f32>(58.0));
    let planck_ratio = (exp(x_ref) - vec4<f32>(1.0)) / max(exp(x_emit) - vec4<f32>(1.0), vec4<f32>(1.0e-5));
    return planck_ratio * pow(d_clamped, 3.05);
}

fn starfield_background_emf4(dir: vec3<f32>, lambdas_nm: vec4<f32>) -> vec4<f32> {
    let sph = vec2<f32>(atan2(dir.z, dir.x), asin(clamp(dir.y, -0.999, 0.999)));
    let grid = sph * 46.0;
    let cell = floor(grid);
    let f = fract(grid) - vec2<f32>(0.5);
    let h = hash22_unit(cell);
    let offset = (h - vec2<f32>(0.5)) * 0.65;
    let d = length(f - offset);
    let star_lum = exp(-d * d * 210.0) * smoothstep(0.74, 0.99, h.x);
    let star_temp = mix(3800.0, 11500.0, h.y);
    let star_rad4 = emf_planck_spectral_radiance4(lambdas_nm, star_temp, 5800.0) * star_lum * 2.1;

    let nebula = fbm2d(sph * 2.6, 3u);
    let blue_scatter4 = emf_atmosphere_rayleigh_beta4(lambdas_nm) * 0.032 * smoothstep(-0.2, 0.55, nebula);
    let warm_dust4 = emf_planck_spectral_radiance4(lambdas_nm, 2900.0, 5800.0) * 0.048 * smoothstep(0.15, 0.72, -nebula);
    return blue_scatter4 + warm_dust4 + star_rad4;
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
    let pitch = clamp(dbg.camera_orbit_zoom.y * 0.35 + 0.115, -0.60, 0.60);
    let dist_cam = 13.8 / max(dbg.camera_orbit_zoom.z, 0.45);
    let ro = vec3<f32>(sin(yaw) * cos(pitch), sin(pitch), cos(yaw) * cos(pitch)) * dist_cam;
    let fwd = safe_normalize3(-ro, vec3<f32>(0.0, 0.0, -1.0));
    let right = branchless_camera_right(fwd);
    let up = cross(right, fwd);
    var dir = safe_normalize3(fwd * 1.72 + right * screen.x + up * screen.y, vec3<f32>(0.0, 0.0, -1.0));
    let fail_hatch = aa_isoline_rings((in.uv.x + in.uv.y) * 48.0, 1.0, 1.35);

    let spin_a = clamp(dbg.sun_elev_azim_rough_sss.w * 0.92, 0.0, 0.96);
    let r_g = 1.0;
    let r_horizon = r_g * (1.0 + sqrt(max(1.0 - spin_a * spin_a, 0.0)));
    let r_isco = mix(4.6, 2.05, spin_a);
    let r_outer = 11.8;

    @if(MOBILE_WEBGL2_PROFILE)
    let kerr_steps: u32 = 56u;
    @else
    let kerr_steps: u32 = 88u;
    @if(MOBILE_WEBGL2_PROFILE)
    let step_scale: f32 = 0.225;
    @else
    let step_scale: f32 = 0.155;

    var pos = ro;
    var accum_rad4 = vec4<f32>(0.0);
    var accum_quv = vec3<f32>(0.0);
    var peak_temp_k = 2.725;
    var trans = 1.0;
    var min_r = 99.0;

    for (var step_i: u32 = 0u; step_i < kerr_steps; step_i = step_i + 1u) {
        let r = length(pos);
        min_r = min(min_r, r);
        let captured = r <= r_horizon * 1.015;
        let escaped = (r > 26.0) && (step_i > 8u);
        trans = select(trans, 0.0, captured);
        if (captured || escaped || trans < 0.008) {
            break;
        }

        let ds = clamp((r - r_horizon) * step_scale, 0.035, 1.05);
        let prev_pos = pos;
        let h_ang = cross(pos, dir);
        let h2 = dot(h_ang, h_ang);
        let r_safe = max(r, 0.65);
        let r2 = r_safe * r_safe;
        let r4 = r2 * r2;
        let accel_gr = -1.5 * h2 * r_g * pos / (r4 * r_safe);
        let spin_vec = vec3<f32>(0.0, spin_a * r_g * r_g, 0.0);
        let accel_drag = 1.85 * cross(dir, cross(spin_vec, pos)) / r4;

        dir = safe_normalize3(dir + (accel_gr + accel_drag) * ds, dir);
        let next_pos = pos + dir * ds;

        if ((prev_pos.y * next_pos.y) <= 0.0) {
            let frac = abs(prev_pos.y) / max(abs(prev_pos.y) + abs(next_pos.y), 1.0e-5);
            let hit_p = mix(prev_pos, next_pos, frac);
            let r_disk = length(hit_p.xz);
            if (r_disk >= r_isco && r_disk <= r_outer) {
                let phi = atan2(hit_p.z, hit_p.x);
                let omega_k = 1.0 / (pow(max(r_disk, 1.2), 1.5) + spin_a);
                let spiral_uv = vec2<f32>(log(max(r_disk, 1.0)) * 6.5, phi * 2.0 - t * omega_k * 8.5 - 4.2 / max(r_disk * 0.38, 0.5));
                let ring_streaks = 0.72 + 0.28 * sin(r_disk * 4.8 + fbm2d(spiral_uv, 2u) * 3.2);
                let turb = (0.55 + 0.45 * fbm2d(spiral_uv * clamp(dbg.warp_spring_cutaway_lens.x, 0.6, 2.4), 3u)) * ring_streaks;
                let radial_env = smoothstep(r_isco, r_isco + 0.65, r_disk) * (1.0 - smoothstep(r_outer - 4.2, r_outer, r_disk));

                let v_orb = clamp(0.68 / sqrt(max(r_disk - 0.8, 0.55)), 0.0, 0.76);
                let tangent = safe_normalize3(vec3<f32>(-hit_p.z, 0.0, hit_p.x), vec3<f32>(1.0, 0.0, 0.0));
                let radial_out = safe_normalize3(vec3<f32>(hit_p.x, 0.0, hit_p.z), vec3<f32>(0.0, 0.0, 1.0));
                let gamma_orb = inverseSqrt(max(1.0 - v_orb * v_orb, 0.12));
                let grav_shift = sqrt(clamp(1.0 - 1.45 / max(r_disk, 1.7), 0.28, 1.0));
                let d_tot = grav_shift / max(gamma_orb * (1.0 + v_orb * dot(tangent, dir)), 0.28);

                let f_nt = pow(max(1.0 - sqrt(r_isco / max(r_disk + 0.35, r_isco + 0.05)), 0.05), 0.25);
                let temp_k = 9800.0 * pow(r_isco / max(r_disk, r_isco), 0.48) * f_nt * (0.86 + 0.28 * turb);
                peak_temp_k = max(peak_temp_k, temp_k * d_tot);

                // Include cool outer dust-torus thermal tail so 8-14um LWIR standpoint sees the warm outer disk too
                let w_lwir = smoothstep(vec4<f32>(4800.0), vec4<f32>(7500.0), lambdas_nm);
                let dust_torus_k = mix(1150.0, 315.0, clamp((r_disk - r_isco) / max(r_outer - r_isco, 1.0), 0.0, 1.0));
                let plasma_emf4 = doppler_planck_emf4(lambdas_nm, temp_k, d_tot);
                let lwir_dust4 = emf_planck_spectral_radiance4(lambdas_nm, dust_torus_k * clamp(d_tot, 0.6, 1.6), 340.0) * 1.45;
                let emit4 = mix(plasma_emf4, lwir_dust4, w_lwir) * radial_env * turb * 2.15;
                let step_alpha = clamp(radial_env * (0.55 + 0.45 * turb) * 0.88, 0.0, 0.94);

                // Toroidal + pitch-spiral magnetic field synchrotron linear Stokes polarization (EHT M87* spiral!)
                let b_field = safe_normalize3(tangent * 0.88 - radial_out * 0.47, tangent);
                let e_pol = cross(b_field, dir);
                let pol_ang = atan2(dot(e_pol, up), dot(e_pol, right) + 1.0e-6) + (0.65 * spin_a) / max(r_disk * 0.5, 1.0);
                let emit_i = dot(emit4, vec4<f32>(0.25));
                let sync_dolp = 0.66 * radial_env;
                let step_quv = vec3<f32>(
                    cos(2.0 * pol_ang) * sync_dolp * emit_i,
                    sin(2.0 * pol_ang) * sync_dolp * emit_i,
                    0.12 * spin_a * emit_i / max(r_disk * 0.45, 1.0)
                );

                accum_rad4 += trans * emit4;
                accum_quv += trans * step_quv;
                trans *= (1.0 - step_alpha);
            }
        }
        pos = next_pos;
    }

    let photon_ring_r = r_horizon * 1.48;
    let ring_glow = exp(-abs(min_r - photon_ring_r) * 16.0) * smoothstep(r_horizon * 1.01, photon_ring_r, min_r);
    let ring_emf4 = emf_planck_spectral_radiance4(lambdas_nm, 6400.0, 5800.0) * ring_glow * 1.55;
    let ring_az = atan2(screen.y, screen.x + 1.0e-6) + 1.05;
    let ring_i = dot(ring_emf4, vec4<f32>(0.25));
    accum_rad4 += ring_emf4;
    accum_quv += vec3<f32>(cos(2.0 * ring_az), sin(2.0 * ring_az), 0.18) * (ring_i * 0.74);
    accum_rad4 += trans * starfield_background_emf4(dir, lambdas_nm);

    var sample: EmfWaveSample;
    sample.radiance4 = accum_rad4;
    sample.stokes_quv = accum_quv;
    sample.kelvin_hint = peak_temp_k;
    sample.band_mask = EMF_BAND_ALL_BIOPHYSICAL;
    sample.source_class = EMF_SRC_CONSTITUTIVE_BIOPHYSICAL;

    let accum_rgb = emf_project_standpoint_linear_srgb(sample, lambdas_nm, standpoint, fail_hatch);

    let graded = grade_oklab_perceptual(
        accum_rgb,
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
