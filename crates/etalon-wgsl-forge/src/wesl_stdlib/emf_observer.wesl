import etalon::std::containers::{EmfEcologicalFlux16};
import etalon::std::color::{oklab_mix_linear};
import etalon::std::emf_core::{
    EMF_BAND_ALL_BIOPHYSICAL,
    EMF_SRC_INFERRED_METAMERIC_VIS_ONLY,
    EMF_STANDPOINT_MESOPIC_PURKINJE,
    EMF_STANDPOINT_POLLINATOR_UV_BG,
    EMF_STANDPOINT_NDVI_SWIR_HYDRATION,
    EMF_STANDPOINT_LWIR_THERMAL_PLANCK,
    EMF_STANDPOINT_STOKES_POLARIMETRIC,
    EMF_STANDPOINT_SCHEMA134_AUDIT,
    emf_standpoint_required_bands,
    emf_schema134_admits,
    emf_enforce_stokes_passivity
};

struct EmfWaveSample {
    radiance4: vec4<f32>,
    stokes_quv: vec3<f32>,
    kelvin_hint: f32,
    band_mask: u32,
    source_class: u32,
}

fn emf_wyman_cmf_x4(lambdas_nm: vec4<f32>) -> vec4<f32> {
    let dx1 = (lambdas_nm - vec4<f32>(599.8)) / vec4<f32>(43.2);
    let dx2 = (lambdas_nm - vec4<f32>(442.0)) / vec4<f32>(32.0);
    let dx3 = (lambdas_nm - vec4<f32>(501.1)) / vec4<f32>(20.4);
    let x1 = 1.056 * exp(-0.5 * (dx1 * dx1));
    let x2 = 0.362 * exp(-0.5 * (dx2 * dx2));
    let x3 = -0.065 * exp(-0.5 * (dx3 * dx3));
    return max(x1 + x2 + x3, vec4<f32>(0.0));
}

fn emf_wyman_cmf_y4(lambdas_nm: vec4<f32>) -> vec4<f32> {
    let dy1 = (lambdas_nm - vec4<f32>(568.8)) / vec4<f32>(46.9);
    let dy2 = (lambdas_nm - vec4<f32>(530.9)) / vec4<f32>(16.3);
    let y1 = 0.821 * exp(-0.5 * (dy1 * dy1));
    let y2 = 0.286 * exp(-0.5 * (dy2 * dy2));
    return max(y1 + y2, vec4<f32>(0.0));
}

fn emf_wyman_cmf_z4(lambdas_nm: vec4<f32>) -> vec4<f32> {
    let dz1 = (lambdas_nm - vec4<f32>(437.0)) / vec4<f32>(11.8);
    let dz2 = (lambdas_nm - vec4<f32>(459.0)) / vec4<f32>(26.0);
    let z1 = 1.217 * exp(-0.5 * (dz1 * dz1));
    let z2 = 0.681 * exp(-0.5 * (dz2 * dz2));
    return max(z1 + z2, vec4<f32>(0.0));
}

fn emf_integrate_cie1931_xyz(radiance4: vec4<f32>, lambdas_nm: vec4<f32>, inv_pdf4: vec4<f32>) -> vec3<f32> {
    let weighted = max(radiance4, vec4<f32>(0.0)) * inv_pdf4;
    let wx = emf_wyman_cmf_x4(lambdas_nm);
    let wy = emf_wyman_cmf_y4(lambdas_nm);
    let wz = emf_wyman_cmf_z4(lambdas_nm);
    let norm_x = max(dot(inv_pdf4, wx), 1.0e-4);
    let norm_y = max(dot(inv_pdf4, wy), 1.0e-4);
    let norm_z = max(dot(inv_pdf4, wz), 1.0e-4);
    return vec3<f32>(
        0.95047 * dot(weighted, wx) / norm_x,
        1.00000 * dot(weighted, wy) / norm_y,
        1.08883 * dot(weighted, wz) / norm_z
    );
}

fn emf_xyz_to_linear_srgb(xyz: vec3<f32>) -> vec3<f32> {
    let r =  3.2404542 * xyz.x - 1.5371385 * xyz.y - 0.4985314 * xyz.z;
    let g = -0.9692660 * xyz.x + 1.8760108 * xyz.y + 0.0415560 * xyz.z;
    let b =  0.0556434 * xyz.x - 0.2040259 * xyz.y + 1.0572252 * xyz.z;
    return max(vec3<f32>(r, g, b), vec3<f32>(0.0));
}

fn emf_xyz_to_display_p3(xyz: vec3<f32>) -> vec3<f32> {
    let r =  2.4934969 * xyz.x - 0.9313836 * xyz.y - 0.4027108 * xyz.z;
    let g = -0.8294890 * xyz.x + 1.7626641 * xyz.y + 0.0236247 * xyz.z;
    let b =  0.0358458 * xyz.x - 0.0761724 * xyz.y + 0.9568845 * xyz.z;
    return max(vec3<f32>(r, g, b), vec3<f32>(0.0));
}

fn emf_xyz_to_rec2020(xyz: vec3<f32>) -> vec3<f32> {
    let r =  1.7166512 * xyz.x - 0.3556708 * xyz.y - 0.2533663 * xyz.z;
    let g = -0.6666844 * xyz.x + 1.6164812 * xyz.y + 0.0157685 * xyz.z;
    let b =  0.0176399 * xyz.x - 0.0427706 * xyz.y + 0.9421031 * xyz.z;
    return max(vec3<f32>(r, g, b), vec3<f32>(0.0));
}

fn emf_radiance4_to_photopic_srgb(radiance4: vec4<f32>, lambdas_nm: vec4<f32>) -> vec3<f32> {
    let xyz = emf_integrate_cie1931_xyz(radiance4, lambdas_nm, vec4<f32>(1.0));
    @if(OBSERVER_GAMUT_REC2020)
    return emf_xyz_to_rec2020(xyz);
    @elif(OBSERVER_GAMUT_DISPLAY_P3)
    return emf_xyz_to_display_p3(xyz);
    @else
    return emf_xyz_to_linear_srgb(xyz);
}

// Sink 0 (Display / Cinema Rgba16Float Boundary Collapse): Collapses 4-lane HWSS packet in registers to 3-channel tristimulus before VRAM write
fn emf_collapse_tristimulus_rgba16f(radiance4: vec4<f32>, lambdas_nm: vec4<f32>, inv_pdf4: vec4<f32>) -> vec4<f32> {
    let xyz = emf_integrate_cie1931_xyz(radiance4, lambdas_nm, inv_pdf4);
    @if(OBSERVER_GAMUT_CIE_XYZ)
    return vec4<f32>(xyz, 1.0);
    @elif(OBSERVER_GAMUT_REC2020)
    return vec4<f32>(emf_xyz_to_rec2020(xyz), 1.0);
    @elif(OBSERVER_GAMUT_DISPLAY_P3)
    return vec4<f32>(emf_xyz_to_display_p3(xyz), 1.0);
    @else
    return vec4<f32>(emf_xyz_to_linear_srgb(xyz), 1.0);
}

// Sink 1 (Biosphere / Physics Compute Agent Boundary Collapse): Integrates scalar irradiances [UV, PAR, NIR, Thermal_LWIR] in W/m^2 with zero image VRAM
fn emf_collapse_ecological_band_flux16(radiance4: vec4<f32>, lambdas_nm: vec4<f32>, solid_angle_sr: f32) -> EmfEcologicalFlux16 {
    let rad = max(radiance4, vec4<f32>(0.0)) * max(solid_angle_sr, 0.0);
    let w_uv = step(vec4<f32>(280.0), lambdas_nm) * (vec4<f32>(1.0) - step(vec4<f32>(400.0), lambdas_nm)) * 100.0;
    let w_par = step(vec4<f32>(400.0), lambdas_nm) * (vec4<f32>(1.0) - step(vec4<f32>(700.0), lambdas_nm)) * 300.0;
    let w_nir = step(vec4<f32>(700.0), lambdas_nm) * (vec4<f32>(1.0) - step(vec4<f32>(1400.0), lambdas_nm)) * 700.0;
    let w_lwir = step(vec4<f32>(7500.0), lambdas_nm) * (vec4<f32>(1.0) - step(vec4<f32>(14500.0), lambdas_nm)) * 6000.0;
    var out: EmfEcologicalFlux16;
    out.uv_par_nir_lwir_wm2 = vec4<f32>(
        dot(rad, w_uv),
        dot(rad, w_par),
        dot(rad, w_nir),
        dot(rad, w_lwir)
    );
    return out;
}

// Mobile WebGL2 Sink 0 Fallback (when EXT_color_buffer_half_float is unavailable): packs linear [0..16] HDR tristimulus into RGBA8 RGBM
fn emf_pack_hdr_rgbm8(linear_tristimulus: vec3<f32>) -> vec4<f32> {
    let scaled = clamp(max(linear_tristimulus, vec3<f32>(0.0)) * (1.0 / 16.0), vec3<f32>(0.0), vec3<f32>(1.0));
    let m = clamp(ceil(max(max(scaled.x, scaled.y), max(scaled.z, 1.0e-5)) * 255.0) / 255.0, 1.0 / 255.0, 1.0);
    return vec4<f32>(scaled / m, m);
}

fn emf_unpack_hdr_rgbm8(rgbm: vec4<f32>) -> vec3<f32> {
    return rgbm.xyz * (rgbm.w * 16.0);
}

// Mobile WebGL2 Sink 1 Fragment-FBO Fallback (when @compute and EXT_color_buffer_float are unavailable): packs [1e-3..4096] W/m^2 log2 into RGBA8
fn emf_pack_ecological_flux_rgba8(flux: EmfEcologicalFlux16) -> vec4<f32> {
    let clamped = clamp(flux.uv_par_nir_lwir_wm2, vec4<f32>(0.0009765625), vec4<f32>(4096.0));
    return clamp((log2(clamped) + vec4<f32>(10.0)) * (1.0 / 22.0), vec4<f32>(0.0), vec4<f32>(1.0));
}

fn emf_unpack_ecological_flux_rgba8(encoded_rgba8: vec4<f32>) -> EmfEcologicalFlux16 {
    var out: EmfEcologicalFlux16;
    out.uv_par_nir_lwir_wm2 = exp2(clamp(encoded_rgba8, vec4<f32>(0.0), vec4<f32>(1.0)) * 22.0 - vec4<f32>(10.0));
    return out;
}

fn emf_thermal_ironbow_linear(t_norm: f32) -> vec3<f32> {
    let s = clamp(t_norm, 0.0, 1.0);
    let c0 = oklab_mix_linear(vec3<f32>(0.008, 0.006, 0.048), vec3<f32>(0.380, 0.018, 0.460), clamp(s * 2.4, 0.0, 1.0));
    let c1 = oklab_mix_linear(c0, vec3<f32>(1.020, 0.240, 0.015), clamp((s - 0.34) * 2.35, 0.0, 1.0));
    return oklab_mix_linear(c1, vec3<f32>(1.550, 1.460, 0.980), clamp((s - 0.72) * 3.5, 0.0, 1.0));
}

fn emf_project_standpoint_linear_srgb(
    sample: EmfWaveSample,
    lambdas_nm: vec4<f32>,
    standpoint_in: u32,
    fail_hatch: f32
) -> vec3<f32> {
    var standpoint = standpoint_in;
    @if(OBSERVER_FORCE_AVIAN_UV)
    standpoint = EMF_STANDPOINT_POLLINATOR_UV_BG;
    @elif(OBSERVER_FORCE_THERMAL_BOLOMETER)
    standpoint = EMF_STANDPOINT_LWIR_THERMAL_PLANCK;

    let rad = max(sample.radiance4, vec4<f32>(0.0));
    let i_mean = max(dot(rad, vec4<f32>(0.25)), 1.0e-6);
    let quv = emf_enforce_stokes_passivity(i_mean, sample.stokes_quv);

    if (standpoint == EMF_STANDPOINT_SCHEMA134_AUDIT) {
        let full_bio = (sample.band_mask & EMF_BAND_ALL_BIOPHYSICAL) == EMF_BAND_ALL_BIOPHYSICAL
                    && (sample.source_class != EMF_SRC_INFERRED_METAMERIC_VIS_ONLY);
        let phot = emf_radiance4_to_photopic_srgb(rad, lambdas_nm);
        let luma = dot(phot, vec3<f32>(0.2126, 0.7152, 0.0722));
        let badge = select(vec3<f32>(0.92, 0.14, 0.42), vec3<f32>(0.10, 0.86, 0.48), full_bio);
        return badge * (0.22 + 0.88 * luma);
    }

    let req_mask = emf_standpoint_required_bands(standpoint);
    let admitted = emf_schema134_admits(sample.source_class, sample.band_mask, req_mask);
    if (!admitted) {
        return mix(vec3<f32>(0.025, 0.008, 0.028), vec3<f32>(0.78, 0.06, 0.36), fail_hatch * 0.82);
    }

    if (standpoint == EMF_STANDPOINT_MESOPIC_PURKINJE) {
        let phot = emf_radiance4_to_photopic_srgb(rad, lambdas_nm);
        let rod_w = exp(-0.5 * pow((lambdas_nm - vec4<f32>(507.0)) / vec4<f32>(46.0), vec4<f32>(2.0)));
        let scot = dot(rad, rod_w) / max(dot(vec4<f32>(1.0), rod_w), 1.0e-5);
        let scot_rgb = vec3<f32>(0.48, 0.76, 1.22) * scot;
        return mix(phot, scot_rgb, 0.72);
    }

    if (standpoint == EMF_STANDPOINT_POLLINATOR_UV_BG) {
        return vec3<f32>(rad.x * 0.86, rad.y * 1.04, (rad.z * 0.82 + rad.w * 0.18) * 1.42);
    }

    if (standpoint == EMF_STANDPOINT_NDVI_SWIR_HYDRATION) {
        let l_red = rad.x;
        let l_nir = rad.y;
        let l_swir = rad.z;
        let total_e = l_red + l_nir + l_swir;
        let signal_gate = smoothstep(0.06, 0.32, total_e);
        let ndvi = (l_nir - l_red) / max(l_nir + l_red, 1.0e-3);
        let ndwi = (l_nir - l_swir) / max(l_nir + l_swir, 1.0e-3);
        let veg_t = smoothstep(0.08, 0.78, ndvi);
        let hyd_t = smoothstep(0.05, 0.72, ndwi);
        let mineral_c = vec3<f32>(0.24, 0.16, 0.14);
        let veg_c = oklab_mix_linear(mineral_c, vec3<f32>(0.06, 0.96, 0.24), veg_t);
        let water_c = oklab_mix_linear(veg_c, vec3<f32>(0.03, 0.56, 1.05), clamp(hyd_t * (1.0 - veg_t * 0.45), 0.0, 1.0));
        let dark_bg = vec3<f32>(0.012, 0.018, 0.028);
        return mix(dark_bg, water_c * clamp(0.28 + 0.52 * total_e, 0.12, 2.2), signal_gate);
    }

    if (standpoint == EMF_STANDPOINT_LWIR_THERMAL_PLANCK) {
        let lwir_band = dot(rad, vec4<f32>(0.25));
        let therm_t = clamp((lwir_band - 0.50) / 1.65, 0.0, 1.0);
        return emf_thermal_ironbow_linear(therm_t);
    }

    if (standpoint == EMF_STANDPOINT_STOKES_POLARIMETRIC) {
        let dolp = clamp(length(quv.xy) / i_mean, 0.0, 1.0);
        let docp = clamp(abs(quv.z) / i_mean, 0.0, 1.0);
        let aolp = 0.5 * atan2(quv.y, quv.x + 1.0e-7);
        let hue_p = vec3<f32>(
            0.5 + 0.5 * cos(2.0 * aolp),
            0.5 + 0.5 * cos(2.0 * aolp - 2.094395),
            0.5 + 0.5 * cos(2.0 * aolp + 2.094395)
        );
        let unpol_bg = vec3<f32>(0.035, 0.055, 0.095) * clamp(i_mean, 0.08, 1.5);
        let lin_vis = hue_p * dolp * clamp(0.45 + 0.95 * i_mean, 0.25, 2.4) * 1.55;
        let circ_vis = vec3<f32>(0.98, 0.88, 0.22) * docp * 1.35;
        return unpol_bg + lin_vis + circ_vis;
    }

    return emf_radiance4_to_photopic_srgb(rad, lambdas_nm);
}
