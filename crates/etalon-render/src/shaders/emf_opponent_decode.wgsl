// EMF / Bayer RGB -> CMYK-safe Opponent (L*, b*) unprojection and specular isolation.

struct EmfCellRecord64 {
    // (Ex, Ey, Ez, Bx)
    lane0: vec4<f32>,
    // (By, Bz, poynting_flux, wavelength_nm)
    lane1: vec4<f32>,
    // (refractive_n, extinction_k, coherence_phase, stokes_q)
    lane2: vec4<f32>,
    // (stokes_u, stokes_v, spectral_sigma, confidence_alpha)
    lane3: vec4<f32>,
};

struct OpponentDecodeParams {
    width: u32,
    height: u32,
    // 0=DirectEmf, 1=RGGB, 2=BGGR, 3=GRBG, 4=GBRG
    bayer_pattern: u32,
    // 0=SpectralOrEmf, 1=LinearRgbInEField
    input_mode: u32,
    specular_dolp_thresh: f32,
    specular_luma_thresh: f32,
    cmyk_chroma_limit: f32,
    min_confidence: f32,
    white_point_xyz: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: OpponentDecodeParams;
@group(0) @binding(1) var<storage, read> emf_in: array<EmfCellRecord64>;
@group(0) @binding(2) var<storage, read> bayer_raw: array<f32>;
@group(0) @binding(3) var<storage, read_write> emf_out: array<EmfCellRecord64>;
@group(0) @binding(4) var<storage, read_write> opponent_out: array<vec4<f32>>;

const INV_IMPEDANCE_FREE_SPACE: f32 = 0.0026544187;
const LAB_DELTA_CUBED: f32 = 0.00885645168;
const LAB_SLOPE: f32 = 7.78703704;
const LAB_OFFSET: f32 = 0.13793103;

fn is_finite_f32(x: f32) -> bool {
    return (x == x) && (abs(x) < 1.0e30);
}

fn clamp_coord(v: i32, limit: u32) -> u32 {
    return u32(clamp(v, 0, i32(limit) - 1));
}

fn load_bayer(ix: i32, iy: i32) -> f32 {
    let cx = clamp_coord(ix, params.width);
    let cy = clamp_coord(iy, params.height);
    let s = bayer_raw[cy * params.width + cx];
    return select(0.0, max(s, 0.0), is_finite_f32(s));
}

// Color index for pixel parity: 0=R, 1=G, 2=B.
fn bayer_channel(x: u32, y: u32, pattern: u32) -> u32 {
    let px = x & 1u;
    let py = y & 1u;
    if (pattern == 1u) {
        // RGGB
        return select(select(1u, 2u, px == 1u), select(0u, 1u, px == 1u), py == 0u);
    } else if (pattern == 2u) {
        // BGGR
        return select(select(1u, 0u, px == 1u), select(2u, 1u, px == 1u), py == 0u);
    } else if (pattern == 3u) {
        // GRBG
        return select(select(2u, 1u, px == 1u), select(1u, 0u, px == 1u), py == 0u);
    }
    // GBRG
    return select(select(0u, 1u, px == 1u), select(1u, 2u, px == 1u), py == 0u);
}

fn demosaic_bayer_rgb(x: u32, y: u32, pattern: u32) -> vec3<f32> {
    let ix = i32(x);
    let iy = i32(y);
    let c = load_bayer(ix, iy);
    let ch = bayer_channel(x, y, pattern);

    let n = load_bayer(ix, iy - 1);
    let s = load_bayer(ix, iy + 1);
    let w = load_bayer(ix - 1, iy);
    let e = load_bayer(ix + 1, iy);
    let nw = load_bayer(ix - 1, iy - 1);
    let ne = load_bayer(ix + 1, iy - 1);
    let sw = load_bayer(ix - 1, iy + 1);
    let se = load_bayer(ix + 1, iy + 1);

    if (ch == 0u) {
        let g = 0.25 * (n + s + w + e);
        let b = 0.25 * (nw + ne + sw + se);
        return vec3<f32>(c, g, b);
    } else if (ch == 2u) {
        let r = 0.25 * (nw + ne + sw + se);
        let g = 0.25 * (n + s + w + e);
        return vec3<f32>(r, g, c);
    }

    let row_ch = bayer_channel(x ^ 1u, y, pattern);
    let horiz = 0.5 * (w + e);
    let vert = 0.5 * (n + s);
    if (row_ch == 0u) {
        return vec3<f32>(horiz, c, vert);
    }
    return vec3<f32>(vert, c, horiz);
}

fn wavelength_to_cie_xyz(lambda_nm: f32) -> vec3<f32> {
    let l = clamp(lambda_nm, 380.0, 750.0);
    let x1 = 1.056 * exp(-0.5 * pow((l - 599.8) / 43.2, 2.0));
    let x2 = 0.362 * exp(-0.5 * pow((l - 442.0) / 32.0, 2.0));
    let x3 = -0.065 * exp(-0.5 * pow((l - 501.1) / 20.4, 2.0));
    let y1 = 0.821 * exp(-0.5 * pow((l - 568.8) / 46.9, 2.0));
    let y2 = 0.286 * exp(-0.5 * pow((l - 530.9) / 16.3, 2.0));
    let z1 = 1.217 * exp(-0.5 * pow((l - 437.0) / 11.8, 2.0));
    let z2 = 0.681 * exp(-0.5 * pow((l - 459.0) / 26.0, 2.0));
    return max(vec3<f32>(x1 + x2 + x3, y1 + y2, z1 + z2), vec3<f32>(0.0));
}

fn linear_srgb_to_xyz(rgb: vec3<f32>) -> vec3<f32> {
    let x = 0.4124564 * rgb.x + 0.3575761 * rgb.y + 0.1804375 * rgb.z;
    let y = 0.2126729 * rgb.x + 0.7151522 * rgb.y + 0.0721750 * rgb.z;
    let z = 0.0193339 * rgb.x + 0.1191920 * rgb.y + 0.9503041 * rgb.z;
    return max(vec3<f32>(x, y, z), vec3<f32>(0.0));
}

fn lab_f(t: f32) -> f32 {
    let c = max(t, 0.0);
    if (c > LAB_DELTA_CUBED) {
        return pow(c, 1.0 / 3.0);
    }
    return LAB_SLOPE * c + LAB_OFFSET;
}

@compute @workgroup_size(8, 8, 1)
fn cs_emf_opponent_decode(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    let idx = gid.y * params.width + gid.x;
    var cell = emf_in[idx];
    let alpha = cell.lane3.w;

    if (!is_finite_f32(alpha) || alpha <= 0.0 || alpha <= params.min_confidence) {
        emf_out[idx] = EmfCellRecord64(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(1.0, 0.0, 0.0, 0.0), vec4<f32>(0.0));
        opponent_out[idx] = vec4<f32>(0.0);
        return;
    }

    var xyz = vec3<f32>(0.0);
    var irradiance = max(cell.lane1.z, 0.0);
    if (!is_finite_f32(irradiance)) {
        irradiance = 0.0;
    }

    if (params.bayer_pattern != 0u) {
        let rgb = demosaic_bayer_rgb(gid.x, gid.y, params.bayer_pattern);
        xyz = linear_srgb_to_xyz(rgb);
        irradiance = max(irradiance, xyz.y);
        cell.lane0 = vec4<f32>(rgb, cell.lane0.w);
        cell.lane1.z = irradiance;
    } else {
        let e = cell.lane0.xyz;
        let e_sq = dot(e, e);
        let flux = max(irradiance, select(0.0, e_sq * INV_IMPEDANCE_FREE_SPACE, is_finite_f32(e_sq)));
        let wavelength = cell.lane1.w;
        if (params.input_mode == 1u || (wavelength <= 1.0 && e_sq > 0.0)) {
            xyz = linear_srgb_to_xyz(max(e, vec3<f32>(0.0)));
        } else {
            let lambda = select(
                380.0 + clamp(fract(cell.lane3.z), 0.0, 1.0) * 370.0,
                wavelength,
                is_finite_f32(wavelength) && wavelength > 1.0
            );
            xyz = wavelength_to_cie_xyz(lambda) * flux;
        }
        irradiance = max(flux, xyz.y);
    }

    let wp = max(params.white_point_xyz.xyz, vec3<f32>(1.0e-5));
    let fx = lab_f(xyz.x / wp.x);
    let fy = lab_f(xyz.y / wp.y);
    let fz = lab_f(xyz.z / wp.z);

    let l_star = 116.0 * fy - 16.0;
    let a_star = 500.0 * (fx - fy);
    let b_star = 200.0 * (fy - fz);

    let l_norm = clamp(l_star / 100.0, 0.0, 1.0);
    let b_norm = clamp(b_star / 128.0, -1.0, 1.0);
    let a_norm = clamp(a_star / 128.0, -1.0, 1.0);

    // CMYK-safe gamut weight attenuates red-green a* excursions outside ink gamut.
    let cmyk_chroma = sqrt(a_norm * a_norm + b_norm * b_norm);
    let cmyk_excess = max(0.0, abs(a_norm) - params.cmyk_chroma_limit);
    let cmyk_safe_gain = clamp(1.0 - cmyk_excess * 1.5, 0.2, 1.0);

    // Stokes polarization + dielectric Fresnel + luminance highlight isolation.
    let sq = select(0.0, cell.lane2.w, is_finite_f32(cell.lane2.w));
    let su = select(0.0, cell.lane3.x, is_finite_f32(cell.lane3.x));
    let sv = select(0.0, cell.lane3.y, is_finite_f32(cell.lane3.y));
    let pol_lin = sqrt(sq * sq + su * su);
    let pol_tot = sqrt(sq * sq + su * su + sv * sv);
    let dolp = clamp(pol_lin / (irradiance + 1.0e-5), 0.0, 1.0);
    let dop = clamp(pol_tot / (irradiance + 1.0e-5), 0.0, 1.0);

    let n_ref = max(cell.lane2.x, 1.0);
    let k_ext = max(cell.lane2.y, 0.0);
    let dielectric_fresnel = (n_ref > 1.15) && (k_ext < 0.1);
    let pol_specular = smoothstep(params.specular_dolp_thresh, min(params.specular_dolp_thresh + 0.35, 1.0), max(dolp, dop * 0.9));
    let luma_specular = smoothstep(params.specular_luma_thresh, 1.0, l_norm) * clamp(1.0 - cmyk_chroma * 3.0, 0.0, 1.0);
    let fresnel_boost = select(0.7, 1.0, dielectric_fresnel);
    let specular_mask = clamp(max(pol_specular * fresnel_boost, luma_specular), 0.0, 1.0);

    let eff_confidence = clamp(alpha * cmyk_safe_gain * (1.0 - 0.9 * specular_mask), 0.0, 1.0);
    let b_cmyk_safe = b_norm * cmyk_safe_gain;

    cell.lane1.z = irradiance;
    cell.lane3.z = b_cmyk_safe;
    cell.lane3.w = eff_confidence;

    emf_out[idx] = cell;
    opponent_out[idx] = vec4<f32>(l_norm, b_cmyk_safe, specular_mask, eff_confidence);
}
