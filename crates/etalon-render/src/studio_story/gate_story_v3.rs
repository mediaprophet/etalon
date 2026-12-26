#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BroadcastQcConfig {
    pub fps: f32,
    pub max_harding_flash_hz: f32,
    pub target_lufs: f32,
    pub lufs_tolerance_lu: f32,
    pub max_true_peak_dbtp: f32,
}

impl Default for BroadcastQcConfig {
    fn default() -> Self {
        Self {
            fps: 24.0,
            max_harding_flash_hz: 3.0,
            target_lufs: -23.0,
            lufs_tolerance_lu: 1.0,
            max_true_peak_dbtp: -1.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HardingFlashReport {
    pub frame_count: usize,
    pub max_flash_hz: f32,
    pub opposing_transition_count: u32,
    pub nan_or_inf_pixels: u64,
    pub out_of_rec2020_gamut_pixels: u64,
    pub harding_safe: bool,
    pub finite_clean: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudioLoudnessReport {
    pub integrated_lufs: f32,
    pub true_peak_dbtp: f32,
    pub loudness_compliant: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BroadcastQcReceipt {
    pub harding: HardingFlashReport,
    pub audio: AudioLoudnessReport,
    pub all_gates_passed: bool,
}

fn frame_mean_itur_relative_luminance(frame: &[[f32; 4]]) -> (f32, u64, u64) {
    if frame.is_empty() {
        return (0.0, 0, 0);
    }
    let mut sum_y = 0.0f64;
    let mut nan_inf = 0u64;
    let mut out_gamut = 0u64;
    let mut valid = 0u64;

    for px in frame {
        if !px[0].is_finite() || !px[1].is_finite() || !px[2].is_finite() || !px[3].is_finite() {
            nan_inf += 1;
            continue;
        }
        if px[0] < -1.0e-4 || px[1] < -1.0e-4 || px[2] < -1.0e-4 {
            out_gamut += 1;
        }
        let r = px[0].max(0.0);
        let g = px[1].max(0.0);
        let b = px[2].max(0.0);
        let y_lin = 0.2627002 * r + 0.6779981 * g + 0.0593017 * b;
        // ITU-R BT.1702 perceptual video relative luminance curve in [0, 1]
        let y_rel = (y_lin / (1.0 + y_lin)).powf(1.0 / 2.2);
        sum_y += y_rel as f64;
        valid += 1;
    }

    let mean_y = if valid > 0 {
        (sum_y / (valid as f64)) as f32
    } else {
        0.0
    };
    (mean_y, nan_inf, out_gamut)
}

pub fn evaluate_harding_itur_bt1702_sequence(
    frames_rgba: &[Vec<[f32; 4]>],
    fps: f32,
    max_allowed_flash_hz: f32,
) -> HardingFlashReport {
    let safe_fps = fps.max(1.0);
    let mut lumas = Vec::with_capacity(frames_rgba.len());
    let mut total_nan_inf = 0u64;
    let mut total_out_gamut = 0u64;

    for frame in frames_rgba {
        let (y, nan_c, gamut_c) = frame_mean_itur_relative_luminance(frame);
        lumas.push(y);
        total_nan_inf += nan_c;
        total_out_gamut += gamut_c;
    }

    // Track opposing significant transitions (|dY| >= 0.10 with darker state < 0.80 per ITU-R BT.1702)
    let mut transition_frames: Vec<(usize, i8)> = Vec::new();
    let mut anchor_y = lumas.first().copied().unwrap_or(0.0);
    let mut last_dir: i8 = 0;

    for (idx, &y) in lumas.iter().enumerate().skip(1) {
        let dy = y - anchor_y;
        let darker = y.min(anchor_y);
        if dy.abs() >= 0.10 && darker < 0.80 {
            let dir: i8 = if dy > 0.0 { 1 } else { -1 };
            if dir != last_dir {
                transition_frames.push((idx, dir));
                last_dir = dir;
            }
            anchor_y = y;
        }
    }

    let window_frames = safe_fps.ceil() as usize;
    let mut max_opposing_in_1s = 0usize;
    for i in 0..transition_frames.len() {
        let start_f = transition_frames[i].0;
        let mut count = 1usize;
        for item in transition_frames.iter().skip(i + 1) {
            if item.0 <= start_f + window_frames {
                count += 1;
            } else {
                break;
            }
        }
        max_opposing_in_1s = max_opposing_in_1s.max(count);
    }

    // One full flash = pair of opposing transitions (2 opposing transitions = 1.0 Hz)
    let window_sec = (frames_rgba.len() as f32 / safe_fps).clamp(1.0 / safe_fps, 1.0);
    let max_flash_hz = if max_opposing_in_1s >= 2 {
        ((max_opposing_in_1s as f32) * 0.5) / window_sec
    } else {
        0.0
    };

    let finite_clean = total_nan_inf == 0;
    let harding_safe = finite_clean && max_flash_hz < max_allowed_flash_hz;

    HardingFlashReport {
        frame_count: frames_rgba.len(),
        max_flash_hz,
        opposing_transition_count: transition_frames.len() as u32,
        nan_or_inf_pixels: total_nan_inf,
        out_of_rec2020_gamut_pixels: total_out_gamut,
        harding_safe,
        finite_clean,
    }
}

pub fn clamp_sequence_for_harding_safety(
    frames_rgba: &mut [Vec<[f32; 4]>],
    fps: f32,
    max_flash_hz: f32,
) {
    if frames_rgba.len() < 2 {
        return;
    }
    let dt = 1.0 / fps.max(1.0);
    let safe_hz = max_flash_hz.clamp(0.5, 2.90);
    let max_step = (0.095 * (dt * safe_hz * 4.0)).clamp(0.015, 0.085);

    let (mut prev_y, _, _) = frame_mean_itur_relative_luminance(&frames_rgba[0]);
    for frame in frames_rgba.iter_mut().skip(1) {
        for px in frame.iter_mut() {
            for c in px.iter_mut() {
                if !c.is_finite() {
                    *c = 0.0;
                }
            }
            px[0] = px[0].max(0.0);
            px[1] = px[1].max(0.0);
            px[2] = px[2].max(0.0);
        }
        let (curr_y, _, _) = frame_mean_itur_relative_luminance(frame);
        let dy = curr_y - prev_y;
        if dy.abs() > max_step && curr_y > 1.0e-5 {
            let target_y = (prev_y + dy.signum() * max_step).clamp(1.0e-4, 0.99);
            let target_lin = {
                let p = target_y.powf(2.2);
                p / (1.0 - p).max(1.0e-4)
            };
            let curr_lin = {
                let p = curr_y.powf(2.2);
                p / (1.0 - p).max(1.0e-4)
            };
            let scale = (target_lin / curr_lin.max(1.0e-5)).clamp(0.05, 20.0);
            for px in frame.iter_mut() {
                px[0] *= scale;
                px[1] *= scale;
                px[2] *= scale;
            }
            prev_y = target_y;
        } else {
            prev_y = curr_y;
        }
    }
}

#[derive(Clone, Copy, Default)]
struct BiquadState {
    z1: f64,
    z2: f64,
}

impl BiquadState {
    fn step(&mut self, x: f64, b: [f64; 3], a: [f64; 2]) -> f64 {
        let y = b[0] * x + self.z1;
        self.z1 = b[1] * x - a[0] * y + self.z2;
        self.z2 = b[2] * x - a[1] * y;
        y
    }
}

pub fn evaluate_itur_bs1770_loudness(
    interleaved_pcm: &[f32],
    channels: usize,
    sample_rate_hz: u32,
    target_lufs: f32,
    tolerance_lu: f32,
    max_true_peak_dbtp: f32,
) -> AudioLoudnessReport {
    let ch = channels.max(1);
    let frames = interleaved_pcm.len() / ch;
    if frames == 0 || sample_rate_hz == 0 {
        return AudioLoudnessReport {
            integrated_lufs: -70.0,
            true_peak_dbtp: -120.0,
            loudness_compliant: false,
        };
    }

    // ITU-R BS.1770-4 Stage 1 (pre-filter high shelf) + Stage 2 (RLB high-pass) at 48 kHz
    let b_shelf = [1.53512485958697, -2.69169618940638, 1.19839281085285];
    let a_shelf = [-1.69065929318241, 0.73248077421585];
    let b_hp = [1.0, -2.0, 1.0];
    let a_hp = [-1.99004745483398, 0.99007225036621];

    let mut shelf_states = vec![BiquadState::default(); ch];
    let mut hp_states = vec![BiquadState::default(); ch];
    let mut prev_samples = vec![0.0f32; ch];

    let mut max_tp_linear = 1.0e-12f32;
    let block_frames = ((sample_rate_hz as usize) * 4 / 10).max(1); // 400 ms gating block
    let hop_frames = (block_frames / 4).max(1); // 75% overlap (100 ms hop)
    let mut weighted_energy_per_frame = Vec::with_capacity(frames);

    for f in 0..frames {
        let mut frame_power = 0.0f64;
        for c in 0..ch {
            let s = interleaved_pcm[f * ch + c];
            let s_clean = if s.is_finite() { s } else { 0.0 };
            let prev = prev_samples[c];
            // 4x linear/cubic midpoint true-peak estimate
            for sub in 0..=4 {
                let t = (sub as f32) * 0.25;
                let interp = prev + (s_clean - prev) * t;
                max_tp_linear = max_tp_linear.max(interp.abs());
            }
            prev_samples[c] = s_clean;

            let y1 = shelf_states[c].step(s_clean as f64, b_shelf, a_shelf);
            let y2 = hp_states[c].step(y1, b_hp, a_hp);
            let ch_weight = if c == 3 {
                0.0
            } else if c >= 4 {
                1.41
            } else {
                1.0
            };
            frame_power += ch_weight * y2 * y2;
        }
        weighted_energy_per_frame.push(frame_power);
    }

    let mut block_powers = Vec::new();
    if frames <= block_frames {
        let mean_z = weighted_energy_per_frame.iter().sum::<f64>() / (frames as f64);
        block_powers.push(mean_z);
    } else {
        let mut start = 0usize;
        while start + block_frames <= frames {
            let mean_z = weighted_energy_per_frame[start..start + block_frames]
                .iter()
                .sum::<f64>()
                / (block_frames as f64);
            block_powers.push(mean_z);
            start += hop_frames;
        }
    }

    let z_to_lufs = |z: f64| -> f64 { -0.691 + 10.0 * z.max(1.0e-12).log10() };
    let abs_gated: Vec<f64> = block_powers
        .into_iter()
        .filter(|&z| z_to_lufs(z) > -70.0)
        .collect();

    let integrated_lufs = if abs_gated.is_empty() {
        -70.0
    } else {
        let mean_abs = abs_gated.iter().sum::<f64>() / (abs_gated.len() as f64);
        let rel_gate_lufs = z_to_lufs(mean_abs) - 10.0;
        let rel_gated: Vec<f64> = abs_gated
            .into_iter()
            .filter(|&z| z_to_lufs(z) > rel_gate_lufs)
            .collect();
        if rel_gated.is_empty() {
            z_to_lufs(mean_abs) as f32
        } else {
            let mean_rel = rel_gated.iter().sum::<f64>() / (rel_gated.len() as f64);
            z_to_lufs(mean_rel) as f32
        }
    };

    let true_peak_dbtp = 20.0 * max_tp_linear.max(1.0e-6).log10();
    let loudness_compliant = (integrated_lufs - target_lufs).abs() <= tolerance_lu.max(0.1)
        && true_peak_dbtp <= max_true_peak_dbtp;

    AudioLoudnessReport {
        integrated_lufs,
        true_peak_dbtp,
        loudness_compliant,
    }
}

pub fn verify_gate_story_v3(
    frames_rgba: &[Vec<[f32; 4]>],
    interleaved_pcm: &[f32],
    channels: usize,
    sample_rate_hz: u32,
    cfg: &BroadcastQcConfig,
) -> BroadcastQcReceipt {
    let harding =
        evaluate_harding_itur_bt1702_sequence(frames_rgba, cfg.fps, cfg.max_harding_flash_hz);
    let audio = evaluate_itur_bs1770_loudness(
        interleaved_pcm,
        channels,
        sample_rate_hz,
        cfg.target_lufs,
        cfg.lufs_tolerance_lu,
        cfg.max_true_peak_dbtp,
    );
    let all_gates_passed = harding.harding_safe && harding.finite_clean && audio.loudness_compliant;
    BroadcastQcReceipt {
        harding,
        audio,
        all_gates_passed,
    }
}

pub fn embed_haar_dwt_anchor92_watermark(
    width: usize,
    height: usize,
    frame_rgba: &mut [[f32; 4]],
    payload_digest_64: u64,
    strength: f32,
) -> Result<(), String> {
    if width < 16 || height < 16 || frame_rgba.len() != width * height {
        return Err("Watermark frame must be at least 16x16 with matching pixel count".to_string());
    }
    let blocks_x = width / 2;
    let blocks_y = height / 2;
    let total_blocks = blocks_x * blocks_y;
    if total_blocks < 64 {
        return Err("Insufficient 2x2 Haar DWT blocks for 64-bit Anchor92 payload".to_string());
    }

    let eps = strength.clamp(0.0005, 0.02);
    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            let b_idx = by * blocks_x + bx;
            let bit_idx = b_idx & 63;
            let bit = ((payload_digest_64 >> bit_idx) & 1) == 1;
            let chip = if ((b_idx.wrapping_mul(0x9E37_79B9)) & 4) != 0 {
                -1.0f32
            } else {
                1.0f32
            };
            let sign = (if bit { 1.0f32 } else { -1.0f32 }) * chip;
            let delta = sign * eps;

            let i00 = (2 * by) * width + (2 * bx);
            let i10 = (2 * by) * width + (2 * bx + 1);
            let i01 = (2 * by + 1) * width + (2 * bx);
            let i11 = (2 * by + 1) * width + (2 * bx + 1);

            // Modulate Haar LH detail subband ((p00 + p10) - (p01 + p11)) preserving block DC mean
            for c in 0..3 {
                frame_rgba[i00][c] = (frame_rgba[i00][c] + delta).max(0.0);
                frame_rgba[i10][c] = (frame_rgba[i10][c] + delta).max(0.0);
                frame_rgba[i01][c] = (frame_rgba[i01][c] - delta).max(0.0);
                frame_rgba[i11][c] = (frame_rgba[i11][c] - delta).max(0.0);
            }
        }
    }
    Ok(())
}

pub fn extract_haar_dwt_anchor92_watermark(
    width: usize,
    height: usize,
    frame_rgba: &[[f32; 4]],
) -> Result<u64, String> {
    if width < 16 || height < 16 || frame_rgba.len() != width * height {
        return Err("Watermark frame must be at least 16x16 with matching pixel count".to_string());
    }
    let blocks_x = width / 2;
    let blocks_y = height / 2;
    let mut accum = [0.0f64; 64];

    let luma = |px: [f32; 4]| -> f32 { 0.2627 * px[0] + 0.6780 * px[1] + 0.0593 * px[2] };

    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            let b_idx = by * blocks_x + bx;
            let bit_idx = b_idx & 63;
            let chip = if ((b_idx.wrapping_mul(0x9E37_79B9)) & 4) != 0 {
                -1.0f64
            } else {
                1.0f64
            };
            let i00 = (2 * by) * width + (2 * bx);
            let i10 = (2 * by) * width + (2 * bx + 1);
            let i01 = (2 * by + 1) * width + (2 * bx);
            let i11 = (2 * by + 1) * width + (2 * bx + 1);

            let lh = (luma(frame_rgba[i00]) + luma(frame_rgba[i10]))
                - (luma(frame_rgba[i01]) + luma(frame_rgba[i11]));
            accum[bit_idx] += (lh as f64) * chip;
        }
    }

    let mut out = 0u64;
    for (bit_idx, &corr) in accum.iter().enumerate() {
        if corr >= 0.0 {
            out |= 1u64 << bit_idx;
        }
    }
    Ok(out)
}
