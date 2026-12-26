import etalon::std::containers::{SpectralPacket, EmfMediumProfile};

const EMF_BAND_NONE: u32 = 0u;
const EMF_BAND_UV_A: u32 = 1u;
const EMF_BAND_PAR_VISIBLE: u32 = 2u;
const EMF_BAND_NIR_RED_EDGE: u32 = 4u;
const EMF_BAND_SWIR_HYDRATION: u32 = 8u;
const EMF_BAND_LWIR_THERMAL: u32 = 16u;
const EMF_BAND_STOKES_POLARIMETRIC: u32 = 32u;
const EMF_BAND_RF_ATTENUATION: u32 = 64u;
const EMF_BAND_ALL_BIOPHYSICAL: u32 = 127u;

const EMF_SRC_CALIBRATED_MEASUREMENT: u32 = 0u;
const EMF_SRC_CONSTITUTIVE_BIOPHYSICAL: u32 = 1u;
const EMF_SRC_INFERRED_METAMERIC_VIS_ONLY: u32 = 2u;

const EMF_STANDPOINT_PHOTOPIC_CIE1931: u32 = 0u;
const EMF_STANDPOINT_MESOPIC_PURKINJE: u32 = 1u;
const EMF_STANDPOINT_POLLINATOR_UV_BG: u32 = 2u;
const EMF_STANDPOINT_NDVI_SWIR_HYDRATION: u32 = 3u;
const EMF_STANDPOINT_LWIR_THERMAL_PLANCK: u32 = 4u;
const EMF_STANDPOINT_STOKES_POLARIMETRIC: u32 = 5u;
const EMF_STANDPOINT_SYNTH_PREVIS_4UP: u32 = 6u;
const EMF_STANDPOINT_SCHEMA134_AUDIT: u32 = 7u;

const EMF_SINK_TRISTIMULUS_DISPLAY_HDR: u32 = 0u;
const EMF_SINK_ECOLOGICAL_BAND_INTEGRALS: u32 = 1u;
const EMF_SINK_OFFLINE_HYPERSPECTRAL_DUMP: u32 = 2u;

fn emf_ecological_agent_wavelengths4(pixel_xy: vec2<f32>, frame_index: f32, jitter_gain: f32) -> vec4<f32> {
    let j = (emf_r2_low_discrepancy(pixel_xy, frame_index) - 0.5) * clamp(jitter_gain, 0.0, 1.0);
    return vec4<f32>(
        350.0 + j * 80.0,
        550.0 + j * 240.0,
        920.0 + j * 420.0,
        10800.0 + j * 4400.0
    );
}

fn emf_r2_low_discrepancy(pixel_xy: vec2<f32>, frame_index: f32) -> f32 {
    let spatial = fract(0.5 + pixel_xy.x * 0.754877666 + pixel_xy.y * 0.569840291);
    return fract(spatial + frame_index * 0.618033989);
}

fn emf_stratified_hero_wavelengths4(standpoint: u32, pixel_xy: vec2<f32>, frame_index: f32, jitter_gain: f32) -> vec4<f32> {
    let u0 = mix(0.125, emf_r2_low_discrepancy(pixel_xy, frame_index), clamp(jitter_gain, 0.0, 1.0));
    let strata = fract(vec4<f32>(u0) + vec4<f32>(0.75, 0.50, 0.25, 0.0));
    let vis_hwss = vec4<f32>(385.0) + strata * 340.0;

    let centered_vis = vec4<f32>(650.0, 555.0, 485.0, 425.0);
    var wl = mix(centered_vis, vis_hwss, clamp(jitter_gain, 0.0, 1.0));
    wl = select(wl, vec4<f32>(540.0, 440.0, 350.0, 380.0), standpoint == EMF_STANDPOINT_POLLINATOR_UV_BG);
    wl = select(wl, vec4<f32>(660.0, 850.0, 1610.0, 555.0), standpoint == EMF_STANDPOINT_NDVI_SWIR_HYDRATION);
    wl = select(wl, vec4<f32>(8600.0, 10000.0, 11400.0, 12800.0), standpoint == EMF_STANDPOINT_LWIR_THERMAL_PLANCK);
    @if(EMF_SINK_ECOLOGICAL_AGENTS)
    wl = emf_ecological_agent_wavelengths4(pixel_xy, frame_index, jitter_gain);
    return wl;
}

fn emf_standpoint_wavelengths_nm(standpoint: u32) -> vec4<f32> {
    return emf_stratified_hero_wavelengths4(standpoint, vec2<f32>(0.0), 0.0, 0.0);
}

fn emf_make_packet(wavelengths_nm: vec4<f32>, radiance: vec4<f32>, stokes_quv: vec3<f32>, inv_pdf: f32) -> SpectralPacket {
    var pkt: SpectralPacket;
    pkt.wavelengths_nm = wavelengths_nm;
    pkt.radiance = max(radiance, vec4<f32>(0.0));
    pkt.phase_rad = vec4<f32>(0.0);
    pkt.polarization = vec4<f32>(stokes_quv, max(inv_pdf, 1.0e-4));
    return pkt;
}

fn emf_make_dielectric_medium(
    cauchy_a: f32,
    cauchy_b_nm2: f32,
    cauchy_c_nm4: f32,
    absorption_jh: vec3<f32>,
    sigma_scale: f32,
    temp_kelvin: f32
) -> EmfMediumProfile {
    var m: EmfMediumProfile;
    m.cauchy_sellmeier = vec4<f32>(cauchy_a, cauchy_b_nm2, cauchy_c_nm4, 0.0);
    m.absorption_basis = vec4<f32>(absorption_jh, sigma_scale);
    m.dispersion_mods = vec4<f32>(0.0, temp_kelvin, 0.0, 0.0);
    return m;
}

fn emf_standpoint_required_bands(standpoint: u32) -> u32 {
    var req = EMF_BAND_PAR_VISIBLE;
    req = select(req, EMF_BAND_UV_A | EMF_BAND_PAR_VISIBLE, standpoint == EMF_STANDPOINT_POLLINATOR_UV_BG);
    req = select(req, EMF_BAND_PAR_VISIBLE | EMF_BAND_NIR_RED_EDGE | EMF_BAND_SWIR_HYDRATION, standpoint == EMF_STANDPOINT_NDVI_SWIR_HYDRATION);
    req = select(req, EMF_BAND_LWIR_THERMAL, standpoint == EMF_STANDPOINT_LWIR_THERMAL_PLANCK);
    req = select(req, EMF_BAND_STOKES_POLARIMETRIC, standpoint == EMF_STANDPOINT_STOKES_POLARIMETRIC);
    return req;
}

fn emf_schema134_admits(source_class: u32, band_mask: u32, required_bands: u32) -> bool {
    let clean_mask = band_mask & EMF_BAND_ALL_BIOPHYSICAL;
    let clean_req = required_bands & EMF_BAND_ALL_BIOPHYSICAL;
    let non_vis_req = (clean_req & (~EMF_BAND_PAR_VISIBLE)) != 0u;
    let inferred_blocked = (source_class == EMF_SRC_INFERRED_METAMERIC_VIS_ONLY) && non_vis_req;
    let has_all = (clean_mask & clean_req) == clean_req;
    return (!inferred_blocked) && has_all;
}

fn emf_jakob_hanika_reflectance4(coeffs: vec3<f32>, lambdas_nm: vec4<f32>) -> vec4<f32> {
    let u = clamp((lambdas_nm - vec4<f32>(380.0)) * 0.0025, vec4<f32>(0.0), vec4<f32>(1.0));
    let f = fma(u, fma(vec4<f32>(coeffs.x), u, vec4<f32>(coeffs.y)), vec4<f32>(coeffs.z));
    return fma(f * inverseSqrt(fma(f, f, vec4<f32>(1.0))), vec4<f32>(0.5), vec4<f32>(0.5));
}

fn emf_pack_lwir_emissivity_dt(emissivity: f32, dt_k: f32) -> f32 {
    let q_eps = u32(round(clamp(emissivity, 0.0, 1.0) * 2047.0));
    let q_dt = u32(clamp(round((dt_k + 32.0) / 0.03125), 0.0, 4095.0));
    let code = 8388608u | ((q_eps & 2047u) << 12u) | (q_dt & 4095u);
    return f32(code);
}

fn emf_unpack_lwir_emissivity_dt(packed: f32) -> vec2<f32> {
    let is_packed = (packed >= 8388608.0) && (packed <= 16777215.0);
    let code = u32(select(0.0, packed, is_packed));
    let eps_p = f32((code >> 12u) & 2047u) / 2047.0;
    let dt_p = -32.0 + f32(code & 4095u) * 0.03125;
    let eps_raw = select(0.96, packed, packed > 0.0 && packed <= 1.0);
    return vec2<f32>(select(eps_raw, eps_p, is_packed), select(0.0, dt_p, is_packed));
}

fn emf_eval_multiband_reflectance4(e0: vec4<f32>, e1: vec4<f32>, lambdas_nm: vec4<f32>) -> vec4<f32> {
    let r_vis = emf_jakob_hanika_reflectance4(e0.xyz, lambdas_nm);
    let lwir_unp = emf_unpack_lwir_emissivity_dt(e1.w);
    let r_lwir = clamp(1.0 - lwir_unp.x, 0.01, 0.99);

    let w_uv = vec4<f32>(1.0) - smoothstep(vec4<f32>(360.0), vec4<f32>(405.0), lambdas_nm);
    let w_nir = smoothstep(vec4<f32>(710.0), vec4<f32>(790.0), lambdas_nm)
              * (vec4<f32>(1.0) - smoothstep(vec4<f32>(1100.0), vec4<f32>(1380.0), lambdas_nm));
    let w_swir = smoothstep(vec4<f32>(1180.0), vec4<f32>(1450.0), lambdas_nm)
               * (vec4<f32>(1.0) - smoothstep(vec4<f32>(2600.0), vec4<f32>(4200.0), lambdas_nm));
    let w_lwir = smoothstep(vec4<f32>(5000.0), vec4<f32>(7500.0), lambdas_nm);

    var r = mix(r_vis, vec4<f32>(e1.x), w_uv);
    r = mix(r, vec4<f32>(e1.y), w_nir);
    r = mix(r, vec4<f32>(e1.z), w_swir);
    r = mix(r, vec4<f32>(r_lwir), w_lwir);
    return clamp(r, vec4<f32>(0.002), vec4<f32>(0.998));
}

fn emf_enforce_stokes_passivity(i_total: f32, quv: vec3<f32>) -> vec3<f32> {
    let i_pos = max(i_total, 0.0);
    let mag = length(quv);
    let scale = select(1.0, i_pos / max(mag, 1.0e-6), mag > i_pos);
    return quv * scale;
}
