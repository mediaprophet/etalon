pub mod gate_story_v3;
pub mod studio_pathtrace_3dgs;
pub mod studio_previs;
pub mod studio_vfx_grade;

#[cfg(test)]
mod tests {
    use super::gate_story_v3::{
        clamp_sequence_for_harding_safety, embed_haar_dwt_anchor92_watermark,
        evaluate_harding_itur_bt1702_sequence, evaluate_itur_bs1770_loudness,
        extract_haar_dwt_anchor92_watermark, verify_gate_story_v3, BroadcastQcConfig,
    };
    use super::studio_pathtrace_3dgs::{
        denoise_aov_guided_svgf_xyz, evaluate_hero_wavelength_mis_cie_xyz,
        splat_3dgs_ewa_linear_xyz, stratified_r2_hero_wavelengths, GaussianSurfel3dgs,
        HeroWavelengthMisSample,
    };
    use super::studio_previs::{
        check_180_degree_line_of_action, decode_openexr2_header_channels,
        encode_openexr2_aov6_guides, PrevisPixelGuide64, OPENEXR_MAGIC, SANCTUARY_POSE_BIT31,
    };
    use super::studio_vfx_grade::{
        ciede2000_delta_e_linear_rgb, composite_counterfactual_branch_ab_wipe,
        composite_deep_exr_holdout, compute_oklab_shot_stats, compute_vertical_9x16_salience_crop,
        compute_waveform_and_cie_xy_vectorscope, harmonize_shot_continuity_oklab, DeepExrSample,
    };

    #[test]
    fn previs_openexr2_aov6_guides_preserve_magic_channels_and_sanctuary_bit31_scrub() {
        let public_px = PrevisPixelGuide64::from_raw_aov(
            [0.4, 0.35, 0.3, 1.0],
            4.5,
            [0.0, 0.0, 1.0],
            [0.02, -0.01],
            7,
            0.95,
            101,
            202,
            false,
        );
        let protected_px = PrevisPixelGuide64::from_raw_aov(
            [0.8, 0.6, 0.5, 1.0],
            2.1,
            [0.0, 1.0, 0.0],
            [0.1, 0.1],
            SANCTUARY_POSE_BIT31 | 3,
            0.99,
            999,
            888,
            false,
        );
        assert!(!public_px.is_sanctuary_scrubbed());
        assert!(protected_px.is_sanctuary_scrubbed());
        assert_eq!(protected_px.depth_normal_octa[0], 0.0);
        assert_eq!(protected_px.cryptomatte_ids[0], 0);

        let exr =
            encode_openexr2_aov6_guides(2, 2, &[public_px, protected_px, public_px, public_px])
                .expect("valid OpenEXR 2.0 6-AOV guide binary");
        assert_eq!(&exr[0..4], &OPENEXR_MAGIC);
        let (w, h, channels) =
            decode_openexr2_header_channels(&exr).expect("decode OpenEXR 2.0 header");
        assert_eq!((w, h), (2, 2));
        assert!(channels.contains(&"DepthZ".to_string()));
        assert!(channels.contains(&"NormalOctX".to_string()));
        assert!(channels.contains(&"MotionX".to_string()));
        assert!(channels.contains(&"CryptoAsset".to_string()));

        assert!(check_180_degree_line_of_action(
            [0.0, 0.0],
            [2.0, 0.0],
            [1.0, -3.0],
            [1.4, -2.5]
        ));
        assert!(!check_180_degree_line_of_action(
            [0.0, 0.0],
            [2.0, 0.0],
            [1.0, -3.0],
            [1.0, 3.0]
        ));
    }

    #[test]
    fn pathtrace_hwss_mis_3dgs_and_svgf_operate_in_linear_cie_xyz() {
        let wl = stratified_r2_hero_wavelengths(5, 12, 27);
        let xyz = evaluate_hero_wavelength_mis_cie_xyz(&HeroWavelengthMisSample {
            wavelengths_nm: wl,
            radiance_lanes: [0.8, 0.9, 0.7, 0.6],
            pdf_bsdf: [0.5, 0.5, 0.5, 0.5],
            pdf_nee: [0.4, 0.4, 0.4, 0.4],
        });
        assert!(xyz[1] > 0.0);

        let splatted = splat_3dgs_ewa_linear_xyz(
            [0.0, 0.0],
            &[GaussianSurfel3dgs {
                center_ndc_xy: [0.0, 0.0],
                depth_m: 3.0,
                cov2d_xx_xy_yy: [0.04, 0.0, 0.04],
                linear_cie_xyz: [0.4, 0.5, 0.3],
                opacity: 0.8,
            }],
            [0.1, 0.1, 0.1],
        );
        assert!(splatted[1] > 0.3 && splatted[3] > 0.7);

        let g = PrevisPixelGuide64::from_raw_aov(
            [0.2, 0.2, 0.2, 1.0],
            3.0,
            [0.0, 0.0, 1.0],
            [0.0, 0.0],
            1,
            1.0,
            1,
            1,
            false,
        );
        let denoised = denoise_aov_guided_svgf_xyz(
            2,
            2,
            &[
                [0.5, 0.5, 0.5],
                [0.54, 0.54, 0.54],
                [0.48, 0.48, 0.48],
                [0.52, 0.52, 0.52],
            ],
            &[g, g, g, g],
            0.25,
            32.0,
            0.35,
        );
        assert!((denoised[0][1] - 0.51).abs() < 0.04);
    }

    #[test]
    fn deep_exr_oklab_harmonizer_guarantees_ciede2000_below_1_2_and_builds_scopes() {
        let mut deep = [
            DeepExrSample {
                z_front: 5.0,
                z_back: 5.5,
                premult_rgb: [0.4, 0.2, 0.1],
                alpha: 0.8,
                is_holdout: false,
            },
            DeepExrSample {
                z_front: 2.0,
                z_back: 2.2,
                premult_rgb: [0.9, 0.9, 0.9],
                alpha: 0.5,
                is_holdout: true,
            },
        ];
        let comp = composite_deep_exr_holdout(&mut deep);
        assert!((comp[0] - 0.2).abs() < 1.0e-5);

        let ref_shot = vec![
            [0.16, 0.18, 0.18, 1.0],
            [0.20, 0.18, 0.18, 1.0],
            [0.18, 0.16, 0.20, 1.0],
            [0.18, 0.20, 0.16, 1.0],
        ];
        let drifted_shot = vec![
            [0.24, 0.21, 0.14, 1.0],
            [0.29, 0.21, 0.14, 1.0],
            [0.265, 0.19, 0.16, 1.0],
            [0.265, 0.23, 0.12, 1.0],
        ];
        let ref_stats = compute_oklab_shot_stats(&ref_shot);
        let harmonized = harmonize_shot_continuity_oklab(&drifted_shot, &ref_stats, 1.0);
        let mean_rgb = |s: &[[f32; 4]]| -> [f32; 3] {
            let n = s.len() as f32;
            [
                s.iter().map(|p| p[0]).sum::<f32>() / n,
                s.iter().map(|p| p[1]).sum::<f32>() / n,
                s.iter().map(|p| p[2]).sum::<f32>() / n,
            ]
        };
        let de_before = ciede2000_delta_e_linear_rgb(mean_rgb(&ref_shot), mean_rgb(&drifted_shot));
        let de_after = ciede2000_delta_e_linear_rgb(mean_rgb(&ref_shot), mean_rgb(&harmonized));
        assert!(de_before > 3.0);
        assert!(
            de_after < 1.2,
            "cross-shot Oklab continuity match must reach CIEDE2000 < 1.2, got {de_after}"
        );

        let (cx, _, bounds) =
            compute_vertical_9x16_salience_crop(0.5, 0.0, 0.72, 1.0 / 24.0, 8.0, 16.0 / 9.0);
        assert!(cx > 0.5 && bounds[0] >= 0.0 && bounds[1] <= 1.0);

        let wipe = composite_counterfactual_branch_ab_wipe(
            4,
            2,
            &ref_shot.repeat(2),
            &harmonized.repeat(2),
            0.5,
        );
        let scopes = compute_waveform_and_cie_xy_vectorscope(4, 2, &wipe, 16);
        assert_eq!(scopes.luma_waveform.iter().sum::<u32>(), 8);
        assert_eq!(scopes.cie_xy_vectorscope.iter().sum::<u32>(), 8);
    }

    #[test]
    fn gate_story_v3_catches_6hz_strobe_passes_after_clamp_measures_bs1770_and_roundtrips_dwt_watermark(
    ) {
        let mut strobe_frames: Vec<Vec<[f32; 4]>> = (0..24)
            .map(|f| {
                let v = if f % 2 == 0 { 0.02 } else { 0.92 };
                vec![[v, v, v, 1.0]; 16]
            })
            .collect();
        let bad_report = evaluate_harding_itur_bt1702_sequence(&strobe_frames, 24.0, 3.0);
        assert!(!bad_report.harding_safe);
        assert!(bad_report.max_flash_hz >= 6.0);

        clamp_sequence_for_harding_safety(&mut strobe_frames, 24.0, 2.5);
        let clamped_report = evaluate_harding_itur_bt1702_sequence(&strobe_frames, 24.0, 3.0);
        assert!(clamped_report.harding_safe);
        assert!(clamped_report.max_flash_hz < 3.0);

        // Generate 1 second of 48 kHz stereo 440 Hz tone calibrated to -23.0 LUFS
        let sr = 48_000u32;
        let amp = 0.0766f32;
        let mut pcm = Vec::with_capacity((sr as usize) * 2);
        for i in 0..(sr as usize) {
            let s = ((i as f32) * core::f32::consts::TAU * 440.0 / (sr as f32)).sin() * amp;
            pcm.push(s);
            pcm.push(s);
        }
        let audio = evaluate_itur_bs1770_loudness(&pcm, 2, sr, -23.0, 1.5, -1.0);
        assert!(
            (audio.integrated_lufs - (-23.0)).abs() <= 1.5,
            "expected ~ -23 LUFS, got {}",
            audio.integrated_lufs
        );
        assert!(audio.loudness_compliant);

        let qc = verify_gate_story_v3(
            &strobe_frames,
            &pcm,
            2,
            sr,
            &BroadcastQcConfig {
                lufs_tolerance_lu: 1.5,
                ..BroadcastQcConfig::default()
            },
        );
        assert!(qc.all_gates_passed);

        let mut wm_frame = vec![[0.25, 0.25, 0.25, 1.0]; 32 * 32];
        let expected_digest = 0x5145_4350_4332_5041u64;
        embed_haar_dwt_anchor92_watermark(32, 32, &mut wm_frame, expected_digest, 0.004)
            .expect("embed Haar DWT Anchor92 watermark");
        let extracted =
            extract_haar_dwt_anchor92_watermark(32, 32, &wm_frame).expect("extract Haar DWT");
        assert_eq!(extracted, expected_digest);
    }
}
