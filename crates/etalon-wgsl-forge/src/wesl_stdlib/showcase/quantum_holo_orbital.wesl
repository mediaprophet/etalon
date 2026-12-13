import etalon::anvil::overrides;
import etalon::std::containers::{ArtisticDebugUniforms};
import etalon::std::math::{
    fullscreen_triangle_ndc, fullscreen_triangle_uv,
    safe_normalize3, branchless_camera_right
};
import etalon::std::color::{grade_oklab_perceptual, master_display_output};
import etalon::std::sdf_aa::{aa_isoline_rings, aa_pristine_grid2d};
import etalon::std::emf_core::{
    EMF_BAND_ALL_BIOPHYSICAL,
    EMF_SRC_CONSTITUTIVE_BIOPHYSICAL,
    emf_stratified_hero_wavelengths4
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

fn eval_hybrid_orbital_psi(p: vec3<f32>, t: f32, mix_f: f32) -> f32 {
    let r2 = dot(p, p);
    let r = sqrt(max(r2, 1.0e-5));
    let d = p / r;

    // 3d_{z^2} real spherical harmonic + radial Slater/GTO envelope
    let y_3dz2 = 0.31539157 * (3.0 * d.y * d.y - 1.0);
    let rad_3d = r2 * exp(-r * 1.12);
    let psi_3d = y_3dz2 * rad_3d * 1.35;

    // 4f_{xyz} real spherical harmonic rotated smoothly by quantum beat frequency
    let c = cos(t * 0.45);
    let s = sin(t * 0.45);
    let dr = vec3<f32>(c * d.x + s * d.z, d.y, -s * d.x + c * d.z);
    let y_4fxyz = 2.8906114 * dr.x * dr.y * dr.z;
    let rad_4f = r2 * r * exp(-r * 1.24);
    let psi_4f = y_4fxyz * rad_4f * 0.88;

    let alpha = mix_f * 1.15 + 0.35 * sin(t * 0.6);
    return cos(alpha) * psi_3d + sin(alpha) * psi_4f;
}

fn eval_atomic_line_spectrum4(lambdas_nm: vec4<f32>, positive_phase: bool) -> vec4<f32> {
    // Positive phase (psi >= 0): Balmer-beta 486.1nm + H-gamma 434nm + Balmer UV 364nm + Ca-II NIR 854nm + 9.4um ro-vib
    let pos_vis = exp(-0.5 * pow((lambdas_nm - vec4<f32>(486.1)) / vec4<f32>(32.0), vec4<f32>(2.0))) * 1.25
                + exp(-0.5 * pow((lambdas_nm - vec4<f32>(434.0)) / vec4<f32>(28.0), vec4<f32>(2.0))) * 0.85;
    let pos_ext = exp(-0.5 * pow((lambdas_nm - vec4<f32>(364.6)) / vec4<f32>(26.0), vec4<f32>(2.0))) * 1.15
                + exp(-0.5 * pow((lambdas_nm - vec4<f32>(854.2)) / vec4<f32>(45.0), vec4<f32>(2.0))) * 1.10
                + exp(-0.5 * pow((lambdas_nm - vec4<f32>(9400.0)) / vec4<f32>(1400.0), vec4<f32>(2.0))) * 1.35;

    // Negative phase (psi < 0): Balmer-alpha 656.3nm + Na-D 589.3nm + SWIR Brackett 1580nm + 11.6um ro-vib
    let neg_vis = exp(-0.5 * pow((lambdas_nm - vec4<f32>(656.3)) / vec4<f32>(34.0), vec4<f32>(2.0))) * 1.35
                + exp(-0.5 * pow((lambdas_nm - vec4<f32>(589.3)) / vec4<f32>(30.0), vec4<f32>(2.0))) * 0.80;
    let neg_ext = exp(-0.5 * pow((lambdas_nm - vec4<f32>(1580.0)) / vec4<f32>(120.0), vec4<f32>(2.0))) * 1.25
                + exp(-0.5 * pow((lambdas_nm - vec4<f32>(382.0)) / vec4<f32>(22.0), vec4<f32>(2.0))) * 0.35
                + exp(-0.5 * pow((lambdas_nm - vec4<f32>(11600.0)) / vec4<f32>(1500.0), vec4<f32>(2.0))) * 0.85;

    return select(neg_vis + neg_ext, pos_vis + pos_ext, positive_phase);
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
    let yaw = dbg.camera_orbit_zoom.x + t * 0.12;
    let pitch = clamp(dbg.camera_orbit_zoom.y + 0.18, -0.80, 0.80);
    let cam_r = 9.4 / max(dbg.camera_orbit_zoom.z, 0.45);
    let ro = vec3<f32>(sin(yaw) * cos(pitch), sin(pitch), cos(yaw) * cos(pitch)) * cam_r;
    let aim = vec3<f32>(0.0, -0.35, 0.0);
    let fwd = safe_normalize3(aim - ro, vec3<f32>(0.0, 0.0, -1.0));
    let right = branchless_camera_right(fwd);
    let up = cross(right, fwd);
    let rd = safe_normalize3(fwd * 1.75 + right * screen.x + up * screen.y, vec3<f32>(0.0, 0.0, -1.0));
    let fail_hatch = aa_isoline_rings((in.uv.x + in.uv.y) * 48.0, 1.0, 1.35);

    let bg_grad = clamp(rd.y * 0.6 + 0.5, 0.0, 1.0);
    let bg_rad4 = emf_atmosphere_rayleigh_beta4(lambdas_nm) * (0.012 + 0.032 * bg_grad)
                + emf_planck_spectral_radiance4(lambdas_nm, 278.0, 300.0) * smoothstep(vec4<f32>(4800.0), vec4<f32>(7500.0), lambdas_nm) * 0.25;

    var accum_rad4 = vec4<f32>(0.0);
    var accum_quv = vec3<f32>(0.0);
    var accum_a = 0.0;

    let b_proj = dot(ro, rd);
    let c_sph = dot(ro, ro) - 23.04;
    let disc = b_proj * b_proj - c_sph;
    let hit_bound = disc > 0.0;
    let sq = sqrt(max(disc, 0.0));
    let t_enter = max(-b_proj - sq, 0.25);
    let t_exit = max(-b_proj + sq, t_enter + 0.05);

    @if(MOBILE_WEBGL2_PROFILE)
    let vol_steps: u32 = 32u;
    @else
    let vol_steps: u32 = 52u;
    let mix_param = clamp(dbg.warp_spring_cutaway_lens.x * 0.55, 0.0, 1.5);
    let iso_outer = clamp(0.16 + dbg.sun_elev_azim_rough_sss.z * 0.18, 0.10, 0.34);
    let iso_inner = iso_outer * 1.85;
    let dt = (t_exit - t_enter) / f32(vol_steps);
    let continuum4 = emf_planck_spectral_radiance4(lambdas_nm, 7400.0, 5800.0);

    if (hit_bound) {
        for (var s: u32 = 0u; s < vol_steps; s = s + 1u) {
            if (accum_a >= 0.96) {
                break;
            }
            let t_cur = t_enter + (f32(s) + 0.5) * dt;
            let p = ro + rd * t_cur;
            let psi = eval_hybrid_orbital_psi(p, t, mix_param);
            let mag = abs(psi);
            let pos_sign = psi >= 0.0;

            let line_spec4 = eval_atomic_line_spectrum4(lambdas_nm, pos_sign);
            let shell_out = exp(-pow((mag - iso_outer) * 26.0, 2.0));
            let shell_in = exp(-pow((mag - iso_inner) * 22.0, 2.0));
            let core_glow = smoothstep(iso_outer * 0.75, iso_inner * 1.35, mag) * 0.35;

            let step_opac = clamp((shell_out * 0.95 + shell_in * 1.55 + core_glow) * dt * 0.52, 0.0, 0.28);
            let step_emit4 = line_spec4 * (shell_out * 1.85 + shell_in * 3.40 + core_glow * 2.2)
                           + continuum4 * shell_in * 1.05;

            // Zeeman sigma+/sigma- circular & pi linear dipole Stokes polarization along quantisation axis +Y
            let emit_i = dot(step_emit4, vec4<f32>(0.25));
            let dipole_proj = cross(vec3<f32>(0.0, 1.0, 0.0), safe_normalize3(p, vec3<f32>(1.0, 0.0, 0.0)));
            let pol_az = atan2(dot(dipole_proj, up), dot(dipole_proj, right) + 1.0e-6);
            let zeeman_sign = select(-1.0, 1.0, pos_sign);
            let cos_b = clamp(dot(rd, vec3<f32>(0.0, 1.0, 0.0)), -1.0, 1.0);
            let lin_frac = 0.58 * (1.0 - cos_b * cos_b);
            let circ_frac = 0.52 * zeeman_sign * abs(cos_b);
            let step_quv = vec3<f32>(cos(2.0 * pol_az) * lin_frac, sin(2.0 * pol_az) * lin_frac, circ_frac) * emit_i;

            let weight = (1.0 - accum_a) * step_opac;
            accum_rad4 += weight * step_emit4;
            accum_quv += weight * step_quv;
            accum_a += weight;
        }
    }

    // Equatorial Wigner phase-space quasi-probability reference plane (y = -3.15)
    let t_floor = (-3.15 - ro.y) / select(rd.y, -1.0e-4, abs(rd.y) < 1.0e-4);
    let floor_hit = (rd.y < -0.001) && (t_floor > 0.2) && (t_floor < 28.0);
    let fp = ro + rd * clamp(t_floor, 0.2, 28.0);
    let radial_fade = exp(-dot(fp.xz, fp.xz) * 0.045);
    let wigner_val = eval_hybrid_orbital_psi(vec3<f32>(fp.x * 0.82, 0.55, fp.z * 0.82), t, mix_param);
    let rings = aa_isoline_rings(wigner_val * 14.0, 0.45, 1.45);
    let grid = aa_pristine_grid2d(fp.xz * 0.75, vec2<f32>(0.022));
    let wigner_line4 = eval_atomic_line_spectrum4(lambdas_nm, wigner_val >= 0.0);
    let grid_spec4 = emf_atmosphere_rayleigh_beta4(lambdas_nm) * 0.36;
    let plane_rad4 = (wigner_line4 * rings * 1.65 + grid_spec4 * grid * 0.62) * radial_fade;

    let nuclear_dist = length(cross(ro, rd));
    let nuclear_core4 = (exp(-nuclear_dist * 8.5) * 1.45 + exp(-nuclear_dist * 2.6) * 0.22)
                      * emf_planck_spectral_radiance4(lambdas_nm, 5200.0, 5800.0);
    let total_rad4 = accum_rad4 + (1.0 - accum_a) * (bg_rad4 + select(vec4<f32>(0.0), plane_rad4, floor_hit)) + nuclear_core4 * (1.0 - accum_a * 0.35);

    var sample: EmfWaveSample;
    sample.radiance4 = total_rad4;
    sample.stokes_quv = accum_quv;
    sample.kelvin_hint = 7400.0;
    sample.band_mask = EMF_BAND_ALL_BIOPHYSICAL;
    sample.source_class = EMF_SRC_CONSTITUTIVE_BIOPHYSICAL;

    let composed = emf_project_standpoint_linear_srgb(sample, lambdas_nm, standpoint, fail_hatch);

    let graded = grade_oklab_perceptual(
        composed,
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
