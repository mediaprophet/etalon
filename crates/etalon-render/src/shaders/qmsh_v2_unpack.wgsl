// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0
// QMSH v2 (b"QMS2") parallel meshlet compute unpack shader.
// One workgroup of 16 invocations unpacks one meshlet independently:
// - Lanes 0..15 run a 4-step Hillis-Steele shared-memory prefix sum/xor.
// - Lane 0 decodes the FIFO/watermark triangle opcode stream (0x00..=0xF7).
// - Reserved opcodes 0xF8..=0xFF abort without writing invalid indices.

struct QmshV2UnpackParams {
    vertex_stride: u32,
    delta_mode: u32,
    index_mode: u32,
    meshlet_count: u32,
    vertex_count: u32,
    triangle_count: u32,
    compressed_vertices_len: u32,
    compressed_indices_len: u32,
    aabb_min: vec4<f32>,
    aabb_extent: vec4<f32>,
    codec_flags: u32,
};

@group(0) @binding(0) var<uniform> params: QmshV2UnpackParams;
@group(0) @binding(1) var<storage, read> packed_words: array<u32>;
@group(0) @binding(2) var<storage, read_write> unpacked_vert_words: array<u32>;
@group(0) @binding(3) var<storage, read_write> unpacked_tri_indices: array<u32>;

var<workgroup> wg_scan: array<u32, 64>;
var<workgroup> wg_prev: array<u32, 64>;
var<workgroup> wg_out_bytes: array<u32, 64>;
var<workgroup> wg_adv: array<u32, 4>;
var<workgroup> wg_seeds: array<u32, 32>;
var<workgroup> wg_hdr_codes: array<u32, 32>;
var<workgroup> wg_vcur: u32;
var<workgroup> wg_m_ioff: u32;

fn qmsh_unpack_pos(pos_q: vec3<u32>, box_min: vec3<f32>, box_extent: vec3<f32>) -> vec3<f32> {
    return fma(vec3<f32>(pos_q), box_extent * 1.52590219e-5, box_min);
}

fn qmsh_unpack_oct_normal(enc: vec2<f32>) -> vec3<f32> {
    var n = vec3<f32>(enc.x, enc.y, 1.0 - abs(enc.x) - abs(enc.y));
    let t = max(-n.z, 0.0);
    n.x += select(t, -t, n.x >= 0.0);
    n.y += select(t, -t, n.y >= 0.0);
    return normalize(n);
}

fn read_packed_byte(byte_off: u32) -> u32 {
    let w_idx = byte_off >> 2u;
    if (w_idx >= arrayLength(&packed_words)) {
        return 0u;
    }
    let word = packed_words[w_idx];
    return (word >> ((byte_off & 3u) * 8u)) & 0xFFu;
}

fn read_packed_u32(byte_off: u32) -> u32 {
    let b0 = read_packed_byte(byte_off);
    let b1 = read_packed_byte(byte_off + 1u);
    let b2 = read_packed_byte(byte_off + 2u);
    let b3 = read_packed_byte(byte_off + 3u);
    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
}

fn zigzag_decode_u8(u: u32) -> u32 {
    let mask = 0u - (u & 1u);
    return ((u >> 1u) ^ mask) & 0xFFu;
}

fn store_unpacked_byte(byte_off: u32, byte_val: u32) {
    let w_idx = byte_off >> 2u;
    if (w_idx >= arrayLength(&unpacked_vert_words)) {
        return;
    }
    let sub = byte_off & 3u;
    if (sub == 0u) {
        unpacked_vert_words[w_idx] = byte_val & 0xFFu;
        return;
    }
    let lane_shift = sub * 8u;
    let clear_mask = ~(0xFFu << lane_shift);
    unpacked_vert_words[w_idx] = (unpacked_vert_words[w_idx] & clear_mask) | ((byte_val & 0xFFu) << lane_shift);
}

fn read_unpacked_byte(byte_off: u32) -> u32 {
    let w_idx = byte_off >> 2u;
    if (w_idx >= arrayLength(&unpacked_vert_words)) {
        return 0u;
    }
    return (unpacked_vert_words[w_idx] >> ((byte_off & 3u) * 8u)) & 0xFFu;
}

fn patch_unpacked_byte(byte_off: u32, byte_val: u32) {
    let w_idx = byte_off >> 2u;
    if (w_idx >= arrayLength(&unpacked_vert_words)) {
        return;
    }
    let lane_shift = (byte_off & 3u) * 8u;
    let clear_mask = ~(0xFFu << lane_shift);
    unpacked_vert_words[w_idx] = (unpacked_vert_words[w_idx] & clear_mask) | ((byte_val & 0xFFu) << lane_shift);
}

fn invert_vertex_post_filters(v_off: u32, stride: u32, cflags: u32) {
    let pf_oct = (cflags & 4u) != 0u;
    let pf_quat = (cflags & 8u) != 0u;
    let pf_exp = (cflags & 16u) != 0u;
    if (pf_oct) {
        if (stride == 16u) {
            let ox = read_unpacked_byte(v_off + 6u);
            let oy = read_unpacked_byte(v_off + 7u);
            patch_unpacked_byte(v_off + 7u, (oy + ox) & 0xFFu);
        } else {
            let x16 = read_unpacked_byte(v_off + 8u) | (read_unpacked_byte(v_off + 9u) << 8u);
            let y16 = read_unpacked_byte(v_off + 10u) | (read_unpacked_byte(v_off + 11u) << 8u);
            let ny16 = (y16 + x16) & 0xFFFFu;
            patch_unpacked_byte(v_off + 10u, ny16 & 0xFFu);
            patch_unpacked_byte(v_off + 11u, (ny16 >> 8u) & 0xFFu);
        }
    }
    if (pf_quat) {
        let q_off = select(6u, 12u, stride == 16u);
        let q0 = read_unpacked_byte(v_off + q_off);
        let q1 = read_unpacked_byte(v_off + q_off + 1u);
        patch_unpacked_byte(v_off + q_off, (q0 + q1) & 0xFFu);
    }
    if (pf_exp) {
        if (stride >= 24u) {
            let r = read_unpacked_byte(v_off + 20u);
            let g = read_unpacked_byte(v_off + 21u);
            let b = read_unpacked_byte(v_off + 22u);
            patch_unpacked_byte(v_off + 20u, (r + g) & 0xFFu);
            patch_unpacked_byte(v_off + 22u, (b + g) & 0xFFu);
        } else if (stride == 16u) {
            let ea = read_unpacked_byte(v_off + 14u);
            let eb = read_unpacked_byte(v_off + 15u);
            patch_unpacked_byte(v_off + 15u, (eb + ea) & 0xFFu);
        }
    }
}

fn read_uvarint_3(base_off: u32, cur_ptr: ptr<function, u32>, ok_flag: ptr<function, bool>) -> u32 {
    var acc = 0u;
    for (var i = 0u; i < 3u; i = i + 1u) {
        let off = *cur_ptr;
        if (off >= base_off + params.compressed_indices_len) {
            *ok_flag = false;
            return 0u;
        }
        let b = read_packed_byte(off);
        *cur_ptr = off + 1u;
        acc = acc | ((b & 0x7Fu) << (i * 7u));
        if ((b & 0x80u) == 0u) {
            return acc;
        }
    }
    *ok_flag = false;
    return 0u;
}

fn decode_watermark_zz(next_ptr: ptr<function, u32>, u: u32, vlimit: u32, ok_flag: ptr<function, bool>) -> u32 {
    let odd = i32(u & 1u);
    let delta = i32(u >> 1u) ^ (0 - odd);
    if (delta == 0) {
        let idx = *next_ptr;
        if (idx >= vlimit) {
            *ok_flag = false;
            return 0u;
        }
        *next_ptr = idx + 1u;
        return idx;
    }
    let idx_i = i32(*next_ptr) - delta;
    if (idx_i < 0 || u32(idx_i) >= vlimit) {
        *ok_flag = false;
        return 0u;
    }
    return u32(idx_i);
}

fn write_tri(tri_slot: u32, a: u32, b: u32, c: u32) {
    let dst = tri_slot * 3u;
    if (dst + 2u >= arrayLength(&unpacked_tri_indices)) {
        return;
    }
    unpacked_tri_indices[dst] = a;
    unpacked_tri_indices[dst + 1u] = b;
    unpacked_tri_indices[dst + 2u] = c;
}

fn hillis_steele_16_sub(lane: u32, sub_lane: u32, raw_val: u32, seed: u32, is_xor: bool) -> u32 {
    wg_scan[lane] = raw_val & 0xFFu;
    workgroupBarrier();

    var step_d = 1u;
    for (var s = 0u; s < 4u; s = s + 1u) {
        let cur = wg_scan[lane];
        var add_val = 0u;
        if (sub_lane >= step_d) {
            add_val = wg_scan[lane - step_d];
        }
        wg_prev[lane] = select((cur + add_val) & 0xFFu, (cur ^ add_val) & 0xFFu, is_xor);
        workgroupBarrier();
        wg_scan[lane] = wg_prev[lane];
        workgroupBarrier();
        step_d = step_d << 1u;
    }

    let res = wg_scan[lane];
    return select((res + seed) & 0xFFu, (res ^ seed) & 0xFFu, is_xor);
}

@compute @workgroup_size(64, 1, 1)
fn cs_qmsh_v2_unpack(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let m_idx = wid.x;
    let lane = lid.x;
    let sub = lane >> 4u;
    let sub_lane = lane & 15u;
    if (m_idx >= params.meshlet_count) {
        return;
    }

    let stride = params.vertex_stride;
    if (stride != 16u && stride != 24u && stride != 32u) {
        return;
    }

    let hdr_bytes = stride >> 2u;
    let table_len = params.meshlet_count * 8u;
    let is_xor = params.delta_mode != 0u;
    let v_per_m = (params.vertex_count + params.meshlet_count - 1u) / params.meshlet_count;
    let t_per_m = (params.triangle_count + params.meshlet_count - 1u) / params.meshlet_count;
    let m_vbase = m_idx * v_per_m;
    let m_vcount = select(0u, min(v_per_m, params.vertex_count - m_vbase), m_vbase < params.vertex_count);
    let m_tbase = m_idx * t_per_m;
    let m_tcount = select(0u, min(t_per_m, params.triangle_count - m_tbase), m_tbase < params.triangle_count);
    let group_count = (m_vcount + 15u) >> 4u;

    if (lane == 0u) {
        let vo = read_packed_u32(m_idx * 4u);
        let io = read_packed_u32(params.meshlet_count * 4u + m_idx * 4u);
        wg_vcur = table_len + vo;
        wg_m_ioff = table_len + params.compressed_vertices_len + io;
    }
    if (lane < 32u) {
        wg_seeds[lane] = 0u;
    }
    workgroupBarrier();

    for (var g = 0u; g < group_count; g = g + 1u) {
        let base_v = m_vbase + (g << 4u);
        let lanes_valid = min(16u, m_vcount - (g << 4u));
        if (lane == 0u) {
            let h_off = wg_vcur;
            for (var k = 0u; k < stride; k = k + 1u) {
                let hb = read_packed_byte(h_off + (k >> 2u));
                wg_hdr_codes[k] = (hb >> ((k & 3u) * 2u)) & 3u;
            }
            wg_vcur = h_off + hdr_bytes;
        }
        workgroupBarrier();

        for (var k_base = 0u; k_base < stride; k_base = k_base + 4u) {
            let k = k_base + sub;
            let code = wg_hdr_codes[k];
            let advance = select(select(0u, 4u, code == 1u), select(8u, 16u, code == 3u), code >= 2u);
            if (sub_lane == 0u) {
                wg_adv[sub] = advance;
            }
            workgroupBarrier();

            let base_p_off = wg_vcur;
            var rel_off = 0u;
            for (var s = 0u; s < sub; s = s + 1u) {
                rel_off = rel_off + wg_adv[s];
            }
            let p_off = base_p_off + rel_off;
            var raw = 0u;
            if (code == 1u) {
                let b = read_packed_byte(p_off + (sub_lane >> 2u));
                raw = (b >> ((sub_lane & 3u) * 2u)) & 3u;
            } else if (code == 2u) {
                let b = read_packed_byte(p_off + (sub_lane >> 1u));
                raw = (b >> ((sub_lane & 1u) * 4u)) & 0xFu;
            } else if (code == 3u) {
                raw = read_packed_byte(p_off + sub_lane);
            }

            let delta_val = select(zigzag_decode_u8(raw), raw, is_xor);
            let seed_val = wg_seeds[k];
            let out_byte = hillis_steele_16_sub(lane, sub_lane, delta_val, seed_val, is_xor);
            wg_out_bytes[lane] = out_byte;

            if (sub_lane == 15u) {
                wg_seeds[k] = out_byte;
            }
            workgroupBarrier();

            if (sub == 0u && sub_lane < lanes_valid) {
                let v_byte_off = (base_v + sub_lane) * stride + k_base;
                let w_idx = v_byte_off >> 2u;
                if (w_idx < arrayLength(&unpacked_vert_words)) {
                    let b0 = wg_out_bytes[sub_lane];
                    let b1 = wg_out_bytes[16u + sub_lane];
                    let b2 = wg_out_bytes[32u + sub_lane];
                    let b3 = wg_out_bytes[48u + sub_lane];
                    unpacked_vert_words[w_idx] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
                }
            }
            if (lane == 0u) {
                wg_vcur = base_p_off + wg_adv[0] + wg_adv[1] + wg_adv[2] + wg_adv[3];
            }
            storageBarrier();
            workgroupBarrier();
        }
    }

    if ((params.codec_flags & 28u) != 0u) {
        var v_idx = lane;
        while (v_idx < m_vcount) {
            invert_vertex_post_filters((m_vbase + v_idx) * stride, stride, params.codec_flags);
            v_idx = v_idx + 64u;
        }
    }

    if (lane == 0u) {
        var edge_a: array<u32, 16>;
        var edge_b: array<u32, 16>;
        var vfifo: array<u32, 16>;
        for (var z = 0u; z < 16u; z = z + 1u) {
            edge_a[z] = 0u;
            edge_b[z] = 0u;
            vfifo[z] = 0u;
        }
        var next_v = 0u;
        var last_a = 0u;
        var last_b = 0u;
        var last_c = 0u;
        let idx_base = table_len + params.compressed_vertices_len;
        let idx_end = idx_base + params.compressed_indices_len;
        var cur = wg_m_ioff;
        let vlimit = select(min(params.vertex_count, 128u), params.vertex_count, params.index_mode != 0u);
        var ok = true;
        var emitted = 0u;
        let t_target = m_tcount;
        let t_base = m_tbase;

        while (emitted < t_target && ok) {
            if (cur >= idx_end) {
                ok = false;
                break;
            }
            let op = read_packed_byte(cur);
            cur = cur + 1u;

            if (op <= 0xEFu) {
                let hi = op >> 4u;
                let lo = op & 0xFu;
                let a = edge_a[hi];
                let b = edge_b[hi];
                var c = 0u;
                if (lo == 0u) {
                    if (next_v >= vlimit) {
                        ok = false;
                        break;
                    }
                    c = next_v;
                    next_v = next_v + 1u;
                } else {
                    c = vfifo[lo - 1u];
                }
                write_tri(t_base + emitted, a, b, c);
                emitted = emitted + 1u;
                for (var s = 15u; s > 1u; s = s - 1u) {
                    edge_a[s] = edge_a[s - 2u];
                    edge_b[s] = edge_b[s - 2u];
                }
                edge_a[1] = c;
                edge_b[1] = b;
                edge_a[0] = a;
                edge_b[0] = c;
                for (var s = 15u; s > 0u; s = s - 1u) {
                    vfifo[s] = vfifo[s - 1u];
                }
                vfifo[0] = c;
                last_a = a;
                last_b = b;
                last_c = c;
            } else if (op == 0xF0u) {
                let a = next_v;
                if (a >= vlimit || (vlimit - a) < 3u) {
                    ok = false;
                    break;
                }
                let b = a + 1u;
                let c = a + 2u;
                next_v = a + 3u;
                write_tri(t_base + emitted, a, b, c);
                emitted = emitted + 1u;
                for (var s = 15u; s > 2u; s = s - 1u) {
                    edge_a[s] = edge_a[s - 3u];
                    edge_b[s] = edge_b[s - 3u];
                    vfifo[s] = vfifo[s - 3u];
                }
                edge_a[2] = b; edge_b[2] = a;
                edge_a[1] = c; edge_b[1] = b;
                edge_a[0] = a; edge_b[0] = c;
                vfifo[2] = a; vfifo[1] = b; vfifo[0] = c;
                last_a = a; last_b = b; last_c = c;
            } else if (op == 0xF1u) {
                if (cur >= idx_end) { ok = false; break; }
                let e = read_packed_byte(cur); cur = cur + 1u;
                if ((e & 0xF0u) != 0u) { ok = false; break; }
                let u = read_uvarint_3(idx_base, &cur, &ok);
                let a = edge_a[e];
                let b = edge_b[e];
                let c = decode_watermark_zz(&next_v, u, vlimit, &ok);
                if (!ok) { break; }
                write_tri(t_base + emitted, a, b, c);
                emitted = emitted + 1u;
                for (var s = 15u; s > 1u; s = s - 1u) {
                    edge_a[s] = edge_a[s - 2u];
                    edge_b[s] = edge_b[s - 2u];
                }
                edge_a[1] = c; edge_b[1] = b;
                edge_a[0] = a; edge_b[0] = c;
                for (var s = 15u; s > 0u; s = s - 1u) { vfifo[s] = vfifo[s - 1u]; }
                vfifo[0] = c;
                last_a = a; last_b = b; last_c = c;
            } else if (op == 0xF2u || op == 0xF3u || op == 0xF4u || op == 0xF5u) {
                var a = 0u;
                var b = 0u;
                var c = 0u;
                if (op == 0xF2u) {
                    if (cur >= idx_end) { ok = false; break; }
                    let v0 = read_packed_byte(cur); cur = cur + 1u;
                    if ((v0 & 0xF0u) != 0u) { ok = false; break; }
                    a = vfifo[v0];
                    let ub = read_uvarint_3(idx_base, &cur, &ok);
                    let uc = read_uvarint_3(idx_base, &cur, &ok);
                    b = decode_watermark_zz(&next_v, ub, vlimit, &ok);
                    c = decode_watermark_zz(&next_v, uc, vlimit, &ok);
                } else if (op == 0xF3u) {
                    if (cur >= idx_end) { ok = false; break; }
                    let b1 = read_packed_byte(cur); cur = cur + 1u;
                    a = vfifo[b1 & 0xFu];
                    b = vfifo[b1 >> 4u];
                    let uc = read_uvarint_3(idx_base, &cur, &ok);
                    c = decode_watermark_zz(&next_v, uc, vlimit, &ok);
                } else if (op == 0xF4u) {
                    if (cur >= idx_end || (idx_end - cur) < 2u) { ok = false; break; }
                    let b1 = read_packed_byte(cur); cur = cur + 1u;
                    let b2 = read_packed_byte(cur); cur = cur + 1u;
                    if ((b2 & 0xF0u) != 0u) { ok = false; break; }
                    a = vfifo[b1 & 0xFu];
                    b = vfifo[b1 >> 4u];
                    c = vfifo[b2];
                } else {
                    let ua = read_uvarint_3(idx_base, &cur, &ok);
                    let ub = read_uvarint_3(idx_base, &cur, &ok);
                    let uc = read_uvarint_3(idx_base, &cur, &ok);
                    a = decode_watermark_zz(&next_v, ua, vlimit, &ok);
                    b = decode_watermark_zz(&next_v, ub, vlimit, &ok);
                    c = decode_watermark_zz(&next_v, uc, vlimit, &ok);
                }
                if (!ok) { break; }
                write_tri(t_base + emitted, a, b, c);
                emitted = emitted + 1u;
                for (var s = 15u; s > 2u; s = s - 1u) {
                    edge_a[s] = edge_a[s - 3u];
                    edge_b[s] = edge_b[s - 3u];
                    vfifo[s] = vfifo[s - 3u];
                }
                edge_a[2] = b; edge_b[2] = a;
                edge_a[1] = c; edge_b[1] = b;
                edge_a[0] = a; edge_b[0] = c;
                vfifo[2] = a; vfifo[1] = b; vfifo[0] = c;
                last_a = a; last_b = b; last_c = c;
            } else if (op == 0xF6u) {
                next_v = 0u;
                last_a = 0u;
                last_b = 0u;
                last_c = 0u;
                for (var z = 0u; z < 16u; z = z + 1u) {
                    edge_a[z] = 0u;
                    edge_b[z] = 0u;
                    vfifo[z] = 0u;
                }
            } else if (op == 0xF7u) {
                if (cur >= idx_end) { ok = false; break; }
                let run_n = read_packed_byte(cur); cur = cur + 1u;
                if (run_n == 0u || run_n > 64u || run_n > (t_target - emitted)) {
                    ok = false;
                    break;
                }
                let mask_bytes = (run_n + 7u) >> 3u;
                if (cur > idx_end || (idx_end - cur) < mask_bytes) {
                    ok = false;
                    break;
                }
                let mask_off = cur;
                cur = cur + mask_bytes;
                let rem_bits = run_n & 7u;
                if (rem_bits != 0u) {
                    let last_mb = read_packed_byte(mask_off + mask_bytes - 1u);
                    if ((last_mb >> rem_bits) != 0u) {
                        ok = false;
                        break;
                    }
                }
                for (var k = 0u; k < run_n; k = k + 1u) {
                    let mb = read_packed_byte(mask_off + (k >> 3u));
                    let flip = (mb >> (k & 7u)) & 1u;
                    let a = select(last_a, last_c, flip != 0u);
                    let b = select(last_c, last_b, flip != 0u);
                    let uc = read_uvarint_3(idx_base, &cur, &ok);
                    let c = decode_watermark_zz(&next_v, uc, vlimit, &ok);
                    if (!ok) { break; }
                    write_tri(t_base + emitted, a, b, c);
                    emitted = emitted + 1u;
                    for (var s = 15u; s > 1u; s = s - 1u) {
                        edge_a[s] = edge_a[s - 2u];
                        edge_b[s] = edge_b[s - 2u];
                    }
                    edge_a[1] = c; edge_b[1] = b;
                    edge_a[0] = a; edge_b[0] = c;
                    for (var s = 15u; s > 0u; s = s - 1u) { vfifo[s] = vfifo[s - 1u]; }
                    vfifo[0] = c;
                    last_a = a; last_b = b; last_c = c;
                }
            } else {
                ok = false;
                break;
            }
        }
        if (!ok) {
            for (var clr = 0u; clr < emitted; clr = clr + 1u) {
                write_tri(t_base + clr, 0u, 0u, 0u);
            }
            return;
        }
    }
}
