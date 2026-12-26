// Thin-Plate-Spline (TPS) dewarping + unified 16-chip 0xF9AD (0x19AB balanced coset) D_4 8-state correlation.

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

struct TpsControlPoint {
    // (target_x, target_y, weight_alpha, reserved)
    target_xy: vec4<f32>,
    // (tps_wx, tps_wy, 0, 0)
    weights: vec4<f32>,
};

struct TpsDewarpParams {
    width: u32,
    height: u32,
    control_count: u32,
    // 0=Coset4x4Balanced (0x19AB), 1=Hilbert4x4 (0xEE6D), 2=Ring16 (0xF9AD)
    sync_topology: u32,
    // (a0, ax, ay, 0)
    affine_x: vec4<f32>,
    // (b0, bx, by, 0)
    affine_y: vec4<f32>,
    // (origin_x, origin_y, step_x, step_y)
    pilot_origin_step: vec4<f32>,
    min_sync_margin: f32,
    pad0: f32,
    pad1: f32,
    pad2: f32,
};

@group(0) @binding(0) var<uniform> params: TpsDewarpParams;
@group(0) @binding(1) var<storage, read> control_points: array<TpsControlPoint>;
@group(0) @binding(2) var<storage, read> emf_in: array<EmfCellRecord64>;
@group(0) @binding(3) var<storage, read_write> emf_warped: array<EmfCellRecord64>;
@group(0) @binding(4) var<storage, read> pilot_samples: array<f32>;
@group(0) @binding(5) var<storage, read_write> d4_scores_out: array<vec4<f32>>;

const SYNC_ROOT_16: u32 = 0xF9ADu;
const SYNC_COSET_4X4_MASK: u32 = 0xE006u;
const SYNC_COSET_4X4_BALANCED: u32 = 0x19ABu;
const SYNC_HILBERT_4X4: u32 = 0xEE6Du;

var<workgroup> wg_scores: array<f32, 8>;

fn is_finite_f32(x: f32) -> bool {
    return (x == x) && (abs(x) < 1.0e30);
}

fn tps_rbf(r2: f32) -> f32 {
    if (r2 <= 1.0e-12) {
        return 0.0;
    }
    return r2 * log(r2);
}

fn load_cell_clamped(ix: i32, iy: i32) -> EmfCellRecord64 {
    let cx = u32(clamp(ix, 0, i32(params.width) - 1));
    let cy = u32(clamp(iy, 0, i32(params.height) - 1));
    return emf_in[cy * params.width + cx];
}

fn mix_cell(a: EmfCellRecord64, b: EmfCellRecord64, t: f32) -> EmfCellRecord64 {
    return EmfCellRecord64(
        mix(a.lane0, b.lane0, t),
        mix(a.lane1, b.lane1, t),
        mix(a.lane2, b.lane2, t),
        mix(a.lane3, b.lane3, t)
    );
}

@compute @workgroup_size(8, 8, 1)
fn cs_tps_dewarp(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    let u = f32(gid.x);
    let v = f32(gid.y);
    var sx = params.affine_x.x + params.affine_x.y * u + params.affine_x.z * v;
    var sy = params.affine_y.x + params.affine_y.y * u + params.affine_y.z * v;

    for (var k = 0u; k < params.control_count; k = k + 1u) {
        let cp = control_points[k];
        let dx = u - cp.target_xy.x;
        let dy = v - cp.target_xy.y;
        let phi = tps_rbf(dx * dx + dy * dy);
        sx = sx + cp.weights.x * phi;
        sy = sy + cp.weights.y * phi;
    }

    let out_idx = gid.y * params.width + gid.x;
    let w_max = f32(params.width - 1u);
    let h_max = f32(params.height - 1u);
    if (!is_finite_f32(sx) || !is_finite_f32(sy) || sx < -0.5 || sy < -0.5 || sx > w_max + 0.5 || sy > h_max + 0.5) {
        emf_warped[out_idx] = EmfCellRecord64(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(1.0, 0.0, 0.0, 0.0), vec4<f32>(0.0));
        return;
    }

    let csx = clamp(sx, 0.0, w_max);
    let csy = clamp(sy, 0.0, h_max);
    let x0 = i32(floor(csx));
    let y0 = i32(floor(csy));
    let x1 = min(x0 + 1, i32(params.width) - 1);
    let y1 = min(y0 + 1, i32(params.height) - 1);
    let tx = csx - f32(x0);
    let ty = csy - f32(y0);

    let c00 = load_cell_clamped(x0, y0);
    let c10 = load_cell_clamped(x1, y0);
    let c01 = load_cell_clamped(x0, y1);
    let c11 = load_cell_clamped(x1, y1);

    let top = mix_cell(c00, c10, tx);
    let bot = mix_cell(c01, c11, tx);
    emf_warped[out_idx] = mix_cell(top, bot, ty);
}

fn d4_forward_4x4(r: u32, c: u32, state_idx: u32) -> vec2<u32> {
    let mirrored = (state_idx & 4u) != 0u;
    let rot = state_idx & 3u;
    let mc = select(c, 3u - c, mirrored);
    if (rot == 0u) {
        return vec2<u32>(r, mc);
    } else if (rot == 1u) {
        return vec2<u32>(mc, 3u - r);
    } else if (rot == 2u) {
        return vec2<u32>(3u - r, 3u - mc);
    }
    return vec2<u32>(3u - mc, r);
}

fn pilot_pattern_bipolar(chip_idx: u32, state_idx: u32, topology: u32) -> f32 {
    if (topology == 2u) {
        // Ring16: 0xF9AD rotated by quarter_turns * 4 and optionally mirrored.
        let shift = (state_idx & 3u) * 4u;
        let mir_idx = (chip_idx + 16u - shift) & 15u;
        let mirrored = (state_idx & 4u) != 0u;
        let src_idx = select(mir_idx, 15u - mir_idx, mirrored);
        let bit = (SYNC_ROOT_16 >> (15u - src_idx)) & 1u;
        return select(-1.0, 1.0, bit != 0u);
    }

    let base_pattern = select(SYNC_COSET_4X4_BALANCED, SYNC_HILBERT_4X4, topology == 1u);
    // Find which canonical source bit lands at target chip_idx under forward D_4 map.
    for (var sr = 0u; sr < 4u; sr = sr + 1u) {
        for (var sc = 0u; sc < 4u; sc = sc + 1u) {
            let dst = d4_forward_4x4(sr, sc, state_idx);
            if (dst.x * 4u + dst.y == chip_idx) {
                let bit_pos = sr * 4u + sc;
                let bit = (base_pattern >> (15u - bit_pos)) & 1u;
                return select(-1.0, 1.0, bit != 0u);
            }
        }
    }
    return 0.0;
}

var<workgroup> wg_chip_partials: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn cs_d4_sync_correlate(@builtin(local_invocation_id) lid: vec3<u32>) {
    let lane = lid.x;
    let state_idx = lane >> 3u;
    let pair_idx = lane & 7u;

    let c0 = pair_idx * 2u;
    let c1 = c0 + 1u;
    let raw0 = pilot_samples[c0];
    let raw1 = pilot_samples[c1];
    let s0_val = select(0.0, raw0, is_finite_f32(raw0));
    let s1_val = select(0.0, raw1, is_finite_f32(raw1));
    let p0 = pilot_pattern_bipolar(c0, state_idx, params.sync_topology);
    let p1 = pilot_pattern_bipolar(c1, state_idx, params.sync_topology);

    wg_chip_partials[lane] = fma(s0_val, p0, s1_val * p1);
    workgroupBarrier();

    if (pair_idx == 0u) {
        let base = state_idx * 8u;
        var sum_state = 0.0;
        for (var k = 0u; k < 8u; k = k + 1u) {
            sum_state += wg_chip_partials[base + k];
        }
        wg_scores[state_idx] = sum_state;
    }
    workgroupBarrier();

    if (lane == 0u) {
        let s0 = wg_scores[0];
        let s1 = wg_scores[1];
        let s2 = wg_scores[2];
        let s3 = wg_scores[3];
        let s4 = wg_scores[4];
        let s5 = wg_scores[5];
        let s6 = wg_scores[6];
        let s7 = wg_scores[7];

        d4_scores_out[0] = vec4<f32>(s0, s1, s2, s3);
        d4_scores_out[1] = vec4<f32>(s4, s5, s6, s7);

        var best_idx = 0u;
        var best_score = s0;
        var second_best = -1.0e30;
        for (var i = 1u; i < 8u; i = i + 1u) {
            let sc = wg_scores[i];
            if (sc > best_score) {
                second_best = best_score;
                best_score = sc;
                best_idx = i;
            } else if (sc > second_best) {
                second_best = sc;
            }
        }
        let margin = best_score - second_best;
        let locked = select(0.0, 1.0, best_score > 0.0 && margin > params.min_sync_margin);
        d4_scores_out[2] = vec4<f32>(f32(best_idx), best_score, margin, locked);
    }
}
