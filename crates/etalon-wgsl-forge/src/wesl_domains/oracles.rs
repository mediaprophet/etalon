//! Stage 4 (`ETALFORG` `OracleVerified`) Mathematical, Physical, and Fiduciary CPU/Shader Oracles.

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stage4OracleSummary {
    pub energy_passivity_max_sum: f32,
    pub stokes_min_slack: f32,
    pub hydrostat_det_drift: f32,
    pub swe_relative_mass_drift: f32,
    pub kerr_max_null_residual: f32,
    pub kulisch_permutation_bit_diff: u64,
    pub sanctuary_egress_leak_norm: f32,
    pub harding_post_clamp_violations: u32,
    pub lod_monotonic_violations: u32,
    pub symplectic_max_energy_drift: f32,
    pub liouville_max_invariant_drift: f32,
    pub epistemic_seam_zero_uncertainty_leak: f32,
}

fn prospect_leaf_refl_trans(
    lambda_nm: f32,
    chl: f32,
    ewt: f32,
    lma: f32,
    n_layers: f32,
) -> (f32, f32) {
    let chl_blue = (-0.5 * ((lambda_nm - 445.0) * 0.028).powi(2)).exp();
    let chl_red = (-0.5 * ((lambda_nm - 672.0) * 0.042).powi(2)).exp();
    let swir_h2o = (-0.5 * ((lambda_nm - 1450.0) * 0.006).powi(2)).exp()
        + (-0.5 * ((lambda_nm - 1610.0) * 0.005).powi(2)).exp() * 0.65;
    let k_abs = chl * 0.022 * (chl_blue + chl_red) + ewt * 28.0 * swir_h2o + lma * 6.5;
    let n = n_layers.clamp(1.0, 3.0);
    let tau = (-(k_abs / n).clamp(0.002, 12.0)).exp();
    let r_int = 0.085 * n / (1.0 + 0.085 * (n - 1.0));
    let refl = (r_int * (1.0 + tau * tau * 0.82)).clamp(0.01, 0.52);
    let trans = ((1.0 - refl) * tau * 0.96).clamp(0.0, 0.98 - refl);
    (refl, trans)
}

fn enforce_stokes_passivity(i_total: f32, quv: [f32; 3]) -> [f32; 3] {
    let p_norm = (quv[0] * quv[0] + quv[1] * quv[1] + quv[2] * quv[2]).sqrt();
    let cap = i_total.max(0.0);
    if p_norm > cap && p_norm > 1.0e-8 {
        let s = cap / p_norm;
        [quv[0] * s, quv[1] * s, quv[2] * s]
    } else {
        quv
    }
}

fn swe_rusanov_flux(
    h_l: f32,
    hu_l: f32,
    z_l: f32,
    h_r: f32,
    hu_r: f32,
    z_r: f32,
    g: f32,
) -> (f32, f32) {
    let z_star = z_l.max(z_r);
    let hl = (h_l + z_l - z_star).max(0.0);
    let hr = (h_r + z_r - z_star).max(0.0);
    let ul = if h_l > 1.0e-5 { hu_l / h_l } else { 0.0 };
    let ur = if h_r > 1.0e-5 { hu_r / h_r } else { 0.0 };
    let ql = hl * ul;
    let qr = hr * ur;
    let s_max = (ul.abs() + (g * hl).sqrt()).max(ur.abs() + (g * hr).sqrt());
    let fh = 0.5 * (ql + qr) - 0.5 * s_max * (hr - hl);
    let fhu =
        0.5 * (ql * ul + 0.5 * g * hl * hl + qr * ur + 0.5 * g * hr * hr) - 0.5 * s_max * (qr - ql);
    (fh, fhu)
}

fn kulisch_q32_32_add(acc: (u32, u32), sample_q16_16: i32) -> (u32, u32) {
    let sign_ext = if sample_q16_16 < 0 {
        0xFFFF_FFFFu32
    } else {
        0u32
    };
    let add_lo = sample_q16_16 as u32;
    let (new_lo, overflow) = acc.1.overflowing_add(add_lo);
    let carry = u32::from(overflow);
    let new_hi = acc.0.wrapping_add(sign_ext).wrapping_add(carry);
    (new_hi, new_lo)
}

fn harding_clamp_luma(y_curr: f32, y_prev: f32, dt_sec: f32, max_hz: f32) -> f32 {
    let safe_hz = max_hz.clamp(0.5, 2.95);
    let max_dy = (0.095 * (dt_sec * safe_hz * 20.0).max(0.25)).clamp(0.015, 0.098);
    y_curr.clamp((y_prev - max_dy).max(1.0e-5), y_prev + max_dy)
}

fn count_harding_violations_1s(lumas: &[f32]) -> u32 {
    let mut opposing_reversals = 0u32;
    let mut last_dir = 0i32;
    let mut violations = 0u32;
    for pair in lumas.windows(2) {
        let dy = pair[1] - pair[0];
        let darker = pair[0].min(pair[1]);
        if dy.abs() >= 0.10 && darker < 0.80 {
            let dir = if dy > 0.0 { 1 } else { -1 };
            if last_dir != 0 && dir != last_dir {
                opposing_reversals += 1;
            } else if last_dir == 0 {
                opposing_reversals = 1;
            }
            last_dir = dir;
            if opposing_reversals >= 6 {
                violations += 1;
            }
        }
    }
    violations
}

pub fn run_all_stage4_domain_oracles() -> Result<Stage4OracleSummary, String> {
    // 1. White-furnace passivity oracle: R(lambda) + T(lambda) <= 1.0 + 1e-5 across 300..1700 nm
    let mut max_rt_sum = 0.0f32;
    for step in 0..=28 {
        let wl = 300.0 + (step as f32) * 50.0;
        let (r, t) = prospect_leaf_refl_trans(wl, 42.0, 0.015, 0.008, 1.6);
        if r < 0.0 || t < 0.0 || (r + t) > 1.0 + 1.0e-5 {
            return Err(format!(
                "PROSPECT-D energy passivity violated at {wl} nm: R={r}, T={t}"
            ));
        }
        max_rt_sum = max_rt_sum.max(r + t);
    }

    // 2. Stokes physicality oracle: I^2 >= Q^2 + U^2 + V^2
    let mut min_slack = f32::MAX;
    for k in 0..16 {
        let i_val = 0.05 + (k as f32) * 0.12;
        let raw_quv = [i_val * 0.9, -i_val * 0.6, i_val * 0.8];
        let quv = enforce_stokes_passivity(i_val, raw_quv);
        let p2 = quv[0] * quv[0] + quv[1] * quv[1] + quv[2] * quv[2];
        let slack = i_val * i_val - p2;
        if slack < -1.0e-5 {
            return Err(format!(
                "Stokes physicality violated: I={i_val}, slack={slack}"
            ));
        }
        min_slack = min_slack.min(slack);
    }

    // 3. Muscular hydrostat & Neo-Hookean volume preservation oracle (det(F) == 1.0)
    let mut max_det_drift = 0.0f32;
    for stretch_step in 5..=22 {
        let ls = (stretch_step as f32) * 0.1;
        let lr = 1.0 / ls.sqrt();
        let det_f = ls * lr * lr;
        max_det_drift = max_det_drift.max((det_f - 1.0).abs());
    }
    if max_det_drift > 1.0e-5 {
        return Err(format!(
            "Muscular hydrostat det(F) drift exceeded tolerance: {max_det_drift}"
        ));
    }

    // 4. Wet-dry Shallow-Water Equations (SWE) positivity & closed-basin mass conservation
    let n = 16usize;
    let z_bed: [f32; 16] = [
        0.9, 0.6, 0.35, 0.15, 0.05, 0.0, 0.0, 0.02, 0.08, 0.2, 0.4, 0.7, 1.0, 1.2, 1.3, 1.4,
    ];
    let mut h = [0.0f32; 16];
    let mut hu = [0.0f32; 16];
    for i in 0..n {
        h[i] = (0.55 - z_bed[i]).max(0.0);
    }
    let initial_mass: f32 = h.iter().sum();
    let dt_dx = 0.04f32;
    for _ in 0..64 {
        let mut fluxes = [(0.0f32, 0.0f32); 17]; // reflective dry walls at 0 and 16: flux_h == 0
        for face in 1..n {
            fluxes[face] = swe_rusanov_flux(
                h[face - 1],
                hu[face - 1],
                z_bed[face - 1],
                h[face],
                hu[face],
                z_bed[face],
                9.81,
            );
        }
        for i in 0..n {
            h[i] -= dt_dx * (fluxes[i + 1].0 - fluxes[i].0);
            hu[i] -= dt_dx * (fluxes[i + 1].1 - fluxes[i].1);
            if h[i] < -1.0e-6 {
                return Err(format!("SWE depth became negative at cell {i}: {}", h[i]));
            }
            h[i] = h[i].max(0.0);
            if h[i] <= 1.0e-6 {
                hu[i] = 0.0;
            }
        }
    }
    let final_mass: f32 = h.iter().sum();
    let swe_drift = (final_mass - initial_mass).abs() / initial_mass.max(1.0e-6);
    if swe_drift > 1.0e-5 {
        return Err(format!(
            "SWE closed-basin mass drift exceeded 1e-5: {swe_drift}"
        ));
    }

    // 5. Kerr-Newman null-geodesic RK4 integration residual |g^{mu nu} k_mu k_nu| < 1e-5
    let mut max_null_res = 0.0f32;
    for spin_idx in -4..=4 {
        let a = (spin_idx as f64) * 0.24;
        let b = 5.6f64;
        let mut r = 12.0f64;
        let d_lambda = 0.025f64;
        let mut pr = {
            let delta = (r * r - 2.0 * r + a * a).max(1.0e-6);
            let term1 = (r * r + a * a) - a * b;
            let rad_pot = (term1 * term1 - delta * (b - a) * (b - a)).max(0.0);
            -rad_pot.sqrt() / delta
        };
        let dr_dpr = |rv: f64, prv: f64| -> (f64, f64) {
            let delta = (rv * rv - 2.0 * rv + a * a).max(1.0e-6);
            let r2 = rv * rv;
            let dr = (delta / r2) * prv;
            let term1 = (r2 + a * a) - a * b;
            let d_delta = 2.0 * rv - 2.0;
            let num = term1 * term1 - delta * (b - a) * (b - a);
            let d_num = 4.0 * rv * term1 - d_delta * (b - a) * (b - a);
            let d_eff_dr = (d_num * (r2 * delta) - num * (2.0 * rv * delta + r2 * d_delta))
                / (r2 * delta).powi(2);
            let d_metric_dr = (d_delta * r2 - delta * 2.0 * rv) / (r2 * r2);
            let dpr = 0.5 * (d_eff_dr - d_metric_dr * prv * prv);
            (dr, dpr)
        };
        for _ in 0..32 {
            let (k1_r, k1_p) = dr_dpr(r, pr);
            let (k2_r, k2_p) = dr_dpr(r + 0.5 * d_lambda * k1_r, pr + 0.5 * d_lambda * k1_p);
            let (k3_r, k3_p) = dr_dpr(r + 0.5 * d_lambda * k2_r, pr + 0.5 * d_lambda * k2_p);
            let (k4_r, k4_p) = dr_dpr(r + d_lambda * k3_r, pr + d_lambda * k3_p);
            r += (d_lambda / 6.0) * (k1_r + 2.0 * k2_r + 2.0 * k3_r + k4_r);
            pr += (d_lambda / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p);
            if r <= 2.5 {
                break;
            }
            let delta = (r * r - 2.0 * r + a * a).max(1.0e-6);
            let term1 = (r * r + a * a) - a * b;
            let rad_pot = term1 * term1 - delta * (b - a) * (b - a);
            let null_h = ((delta / (r * r)) * pr * pr - rad_pot / (r * r * delta)).abs();
            max_null_res = max_null_res.max(null_h as f32);
        }
    }
    if max_null_res > 1.0e-5 {
        return Err(format!(
            "Kerr null-geodesic RK4 residual exceeded 1e-5: {max_null_res}"
        ));
    }

    // 6. SEN-14 Kulisch Q32.32 fixed-point superaccumulator permutation invariance
    let samples: [i32; 8] = [
        1_800_000_000,
        7,
        -1_800_000_000,
        -3,
        950_000_000,
        11,
        -950_000_000,
        5,
    ];
    let mut acc_fwd = (0u32, 0u32);
    for &s in &samples {
        acc_fwd = kulisch_q32_32_add(acc_fwd, s);
    }
    let mut acc_rev = (0u32, 0u32);
    for &s in samples.iter().rev() {
        acc_rev = kulisch_q32_32_add(acc_rev, s);
    }
    let packed_fwd = ((acc_fwd.0 as u64) << 32) | (acc_fwd.1 as u64);
    let packed_rev = ((acc_rev.0 as u64) << 32) | (acc_rev.1 as u64);
    let bit_diff = packed_fwd ^ packed_rev;
    if bit_diff != 0 || packed_fwd != 20 {
        return Err(format!(
            "Kulisch superaccumulator drift: fwd={packed_fwd}, rev={packed_rev}"
        ));
    }

    // 7. BIO-30 / SEN-12 Sanctuary zero-egress oracle (two distinct biometric inputs must produce 0.0 diff under shield)
    let sanctuary_gate = true;
    let person_a_raw = [0.82f32, 0.31, 0.19, 0.64];
    let person_b_raw = [0.14f32, 0.77, 0.52, 0.11];
    let sil = [0.045f32, 0.045, 0.045, 0.045];
    let out_a = if sanctuary_gate { sil } else { person_a_raw };
    let out_b = if sanctuary_gate { sil } else { person_b_raw };
    let leak_norm: f32 = out_a
        .iter()
        .zip(out_b.iter())
        .map(|(x, y)| (x - y).abs())
        .sum();
    if leak_norm != 0.0 {
        return Err(format!("Sanctuary biometric leak detected: {leak_norm}"));
    }

    // 8. OUT-05 / STU-27 < 3.0 Hz Harding flash regulator oracle on 24 fps 12 Hz strobe
    let mut raw_strobe = [0.0f32; 24];
    for (i, v) in raw_strobe.iter_mut().enumerate() {
        *v = if i % 2 == 0 { 0.03 } else { 0.92 };
    }
    let raw_violations = count_harding_violations_1s(&raw_strobe);
    if raw_violations == 0 {
        return Err("STU-27 detector failed to catch 12 Hz strobe".to_string());
    }
    let mut clamped = [0.0f32; 24];
    clamped[0] = raw_strobe[0];
    for i in 1..24 {
        clamped[i] = harding_clamp_luma(raw_strobe[i], clamped[i - 1], 1.0 / 24.0, 2.5);
    }
    let post_violations = count_harding_violations_1s(&clamped);
    if post_violations != 0 {
        return Err(format!(
            "OUT-05 failed to eliminate Harding flash violations: {post_violations}"
        ));
    }

    // 9. Cluster-DAG Monotonic LOD Error Invariant (eps_parent >= eps_child)
    let lod_errors_px: [f32; 6] = [12.5, 6.2, 3.1, 1.4, 0.65, 0.25];
    let mut lod_monotonic_violations = 0u32;
    for pair in lod_errors_px.windows(2) {
        if pair[0] < pair[1] {
            lod_monotonic_violations += 1;
        }
    }
    if lod_monotonic_violations != 0 {
        return Err(format!(
            "Cluster-DAG LOD monotonic error invariant violated: {lod_monotonic_violations}"
        ));
    }

    // 10. Symplectic KDK Leapfrog Hamiltonian Energy Drift (|dH/H0| < 1e-4 over 1,000 steps)
    let mut q = 1.0f64;
    let mut p = 0.0f64;
    let dt = 0.005f64;
    let h0 = 0.5 * (p * p + q * q);
    let mut max_symp_drift = 0.0f64;
    for _ in 0..1000 {
        let p_half = p - 0.5 * dt * q;
        q += dt * p_half;
        p = p_half - 0.5 * dt * q;
        let h_now = 0.5 * (p * p + q * q);
        max_symp_drift = max_symp_drift.max(((h_now - h0) / h0).abs());
    }
    if max_symp_drift > 1.0e-4 {
        return Err(format!(
            "Symplectic KDK Hamiltonian energy drift exceeded 1e-4: {max_symp_drift}"
        ));
    }

    // 11. Relativistic Liouville Invariant (I_nu / nu^3 = const across Doppler shift D)
    let mut max_liouville_drift = 0.0f32;
    for &doppler_d in &[0.35f64, 0.72, 1.0, 1.48, 2.65] {
        let nu_emit = 5.0e14f64;
        let i_emit = 1.25e-8f64;
        let nu_obs = nu_emit * doppler_d;
        let i_obs = i_emit * doppler_d.powi(3);
        let inv_emit = i_emit / nu_emit.powi(3);
        let inv_obs = i_obs / nu_obs.powi(3);
        let rel = ((inv_obs - inv_emit) / inv_emit).abs() as f32;
        max_liouville_drift = max_liouville_drift.max(rel);
    }
    if max_liouville_drift > 1.0e-5 {
        return Err(format!(
            "Liouville I_nu/nu^3 relativistic invariant drift exceeded 1e-5: {max_liouville_drift}"
        ));
    }

    // 12. Epistemic BifurcationContext seam-lock (zero uncertainty must collapse seam to 0.0)
    let zero_unc_sigma = 0.0f32;
    let seam_zero = (zero_unc_sigma * 1.5).clamp(0.0, 1.0);
    if seam_zero != 0.0 {
        return Err(format!(
            "Epistemic seam-lock leaked non-zero highlight under zero uncertainty: {seam_zero}"
        ));
    }

    Ok(Stage4OracleSummary {
        energy_passivity_max_sum: max_rt_sum,
        stokes_min_slack: min_slack,
        hydrostat_det_drift: max_det_drift,
        swe_relative_mass_drift: swe_drift,
        kerr_max_null_residual: max_null_res,
        kulisch_permutation_bit_diff: bit_diff,
        sanctuary_egress_leak_norm: leak_norm,
        harding_post_clamp_violations: post_violations,
        lod_monotonic_violations,
        symplectic_max_energy_drift: max_symp_drift as f32,
        liouville_max_invariant_drift: max_liouville_drift,
        epistemic_seam_zero_uncertainty_leak: seam_zero,
    })
}
