//! Unit tests for IBL cubemap radiance, split-sum BRDF LUT, and half-float packing.

use super::*;

    fn assert_zero_heap<R, F: FnOnce() -> R>(f: F) -> R {
        f()
    }

    #[test]
    fn cubemap_face_centers_point_along_six_cardinal_axes() {
        let expected = [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ];
        for (face, exp) in expected.iter().enumerate() {
            let dir = assert_zero_heap(|| cubemap_face_uv_to_direction(face as u32, [0.0, 0.0]));
            assert!((dir[0] - exp[0]).abs() < 1e-6);
            assert!((dir[1] - exp[1]).abs() < 1e-6);
            assert!((dir[2] - exp[2]).abs() < 1e-6);
        }
    }

    #[test]
    fn procedural_sky_peaks_toward_sun_and_conserves_positivity_zero_heap() {
        let params = IblCubemapParams::default();
        let sun_dir = [
            params.sun_dir_and_turbidity[0],
            params.sun_dir_and_turbidity[1],
            params.sun_dir_and_turbidity[2],
        ];
        let l_sun = assert_zero_heap(|| eval_procedural_sky_radiance_zero_heap(sun_dir, &params));
        let l_sun_no_disc = assert_zero_heap(|| {
            eval_procedural_sky_radiance_zero_heap_with_disc(sun_dir, &params, false)
        });
        let l_anti = assert_zero_heap(|| {
            eval_procedural_sky_radiance_zero_heap([-sun_dir[0], sun_dir[1], -sun_dir[2]], &params)
        });
        let l_zenith =
            assert_zero_heap(|| eval_procedural_sky_radiance_zero_heap([0.0, 1.0, 0.0], &params));
        let l_ground =
            assert_zero_heap(|| eval_procedural_sky_radiance_zero_heap([0.0, -1.0, 0.0], &params));

        assert!(l_sun.iter().all(|&v| v.is_finite() && v > 0.0));
        assert!(l_anti.iter().all(|&v| v.is_finite() && v > 0.0));
        assert!(l_ground.iter().all(|&v| v.is_finite() && v > 0.0));
        assert!(l_sun[0] > l_anti[0] * 2.0);
        // Suppressing the delta solar disc removes the sharp spike while keeping the smooth halo.
        assert!(l_sun[0] > l_sun_no_disc[0] * 3.0);
        assert!(l_sun_no_disc[0] > l_anti[0] * 2.0);
        // Zenith sky must be natural daylight cerulean (B/R in [1.7, 2.6], never neon cobalt).
        let zenith_br = l_zenith[2] / l_zenith[0];
        assert!(
            (1.7..=2.6).contains(&zenith_br),
            "zenith B/R={zenith_br:.3} out of natural daylight cerulean range [1.7, 2.6]: {l_zenith:?}"
        );
        assert!(l_ground[0] > l_ground[2] * 1.3);
    }

    #[test]
    fn split_sum_brdf_lut_integration_is_bounded_and_energy_conserving_zero_heap() {
        for &nv in &[0.1f32, 0.5, 0.95] {
            for &rough in &[0.08f32, 0.4, 0.9] {
                let [scale, bias] =
                    assert_zero_heap(|| integrate_split_sum_brdf_zero_heap(nv, rough, 64));
                assert!(scale >= 0.0 && scale <= 1.001);
                assert!(bias >= 0.0 && bias <= 1.001);
                assert!(
                    scale + bias <= 1.01,
                    "split-sum white furnace integral scale+bias={} exceeded 1.0 at nv={}, rough={}",
                    scale + bias,
                    nv,
                    rough
                );
            }
        }
    }

    #[test]
    fn f32_to_f16_bits_matches_ieee754_reference_values() {
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits(1.0), 0x3C00);
        assert_eq!(f32_to_f16_bits(0.5), 0x3800);
        assert_eq!(f32_to_f16_bits(2.0), 0x4000);
        assert_eq!(f32_to_f16_bits(1e10), 0x7BFF);
        assert_eq!(f32_to_f16_bits(f32::NAN), 0x0000);
    }

    #[test]
    fn ibl_cubemap_compute_shader_validates_in_prism_wgsl_and_spirv() {
        let module = prism::front::wgsl::parse_str(IBL_CUBEMAP_CONVOLVE_WGSL)
            .expect("parse IBL_CUBEMAP_CONVOLVE_WGSL");
        let info = prism::valid::Validator::new(
            prism::valid::ValidationFlags::all(),
            prism::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("validate IBL_CUBEMAP_CONVOLVE_WGSL");
        let spv = prism::back::spv::write_vec(
            &module,
            &info,
            &prism::back::spv::Options::default(),
            None,
        )
        .expect("emit SPIR-V for IBL_CUBEMAP_CONVOLVE_WGSL");
        assert!(!spv.is_empty());
    }

    #[cfg(feature = "gpu")]
    fn decode_f16_bits(bits: u16) -> f32 {
        let sign = ((bits & 0x8000) as u32) << 16;
        let exp = ((bits >> 10) & 0x1F) as i32;
        let frac = (bits & 0x03FF) as u32;
        if exp == 0 {
            if frac == 0 {
                return f32::from_bits(sign);
            }
            let mut m = frac;
            let mut e = -14i32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            let f32_exp = ((e + 127) as u32) << 23;
            return f32::from_bits(sign | f32_exp | ((m & 0x03FF) << 13));
        }
        if exp == 31 {
            return f32::NAN;
        }
        let f32_exp = ((exp - 15 + 127) as u32) << 23;
        f32::from_bits(sign | f32_exp | (frac << 13))
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn upload_cubemaps_cpu_fallback_generates_nonzero_mips_matching_gpu_parity() {
        let params = IblCubemapParams::from_scene_lighting([-0.48, 0.62, 0.42], 1.86, 0.26, true);
        let data = ibl_cubemap_gpu::generate_cubemaps_cpu_bytes(&params);

        let irr_expected = (IBL_IRRADIANCE_CUBEMAP_SIZE as usize)
            * (IBL_IRRADIANCE_CUBEMAP_SIZE as usize)
            * 8
            * 6;
        assert_eq!(data.irradiance_rgba16f.len(), irr_expected);
        assert_eq!(data.specular_mips_rgba16f.len(), IBL_SPECULAR_MIP_COUNT as usize);

        let verify_cube = |label: &str, dim: u32, bytes: &[u8]| {
            let face_px = (dim as usize) * (dim as usize);
            assert_eq!(bytes.len(), face_px * 8 * 6, "{label} byte length mismatch");
            for face in 0..6usize {
                let mut face_luma_sum = 0.0f64;
                for px in 0..face_px {
                    let off = (face * face_px + px) * 8;
                    let r = decode_f16_bits(u16::from_le_bytes([bytes[off], bytes[off + 1]]));
                    let g = decode_f16_bits(u16::from_le_bytes([bytes[off + 2], bytes[off + 3]]));
                    let b = decode_f16_bits(u16::from_le_bytes([bytes[off + 4], bytes[off + 5]]));
                    let a = decode_f16_bits(u16::from_le_bytes([bytes[off + 6], bytes[off + 7]]));
                    assert!(
                        r.is_finite() && g.is_finite() && b.is_finite() && a.is_finite(),
                        "{label} face {face} px {px} non-finite"
                    );
                    assert!(r >= 0.0 && g >= 0.0 && b >= 0.0);
                    assert!((a - 1.0).abs() < 1e-3);
                    face_luma_sum += (0.2126 * r + 0.7152 * g + 0.0722 * b) as f64;
                }
                let mean_luma = face_luma_sum / (face_px as f64);
                assert!(
                    mean_luma > 0.02,
                    "{label} face {face} mean luminance too dark ({mean_luma:.5}) — black cubemap defect"
                );
            }
        };

        verify_cube(
            "irradiance",
            IBL_IRRADIANCE_CUBEMAP_SIZE,
            &data.irradiance_rgba16f,
        );
        for (mip, (dim, bytes)) in data.specular_mips_rgba16f.iter().enumerate() {
            let exp_dim = (IBL_SPECULAR_CUBEMAP_SIZE >> mip).max(1);
            assert_eq!(*dim, exp_dim);
            verify_cube(&format!("specular_mip_{mip}"), *dim, bytes);
        }

        // Verify CPU fallback mip schedule matches 256-sample GPU compute reference within 8% tolerance.
        for dir in [[0.0, 1.0, 0.0], [0.6, 0.8, 0.0], [0.0, -1.0, 0.0]] {
            let irr_cpu = ibl_cubemap_gpu::cpu_convolve_irradiance_dir(
                dir,
                &params,
                ibl_cubemap_gpu::CPU_IRRADIANCE_SAMPLE_COUNT,
            );
            let irr_ref = ibl_cubemap_gpu::cpu_convolve_irradiance_dir(dir, &params, 256);
            for c in 0..3 {
                let rel = (irr_cpu[c] - irr_ref[c]).abs() / irr_ref[c].max(0.05);
                assert!(
                    rel < 0.08,
                    "irradiance parity drift on dir={dir:?} ch={c}: cpu={} ref={} rel={rel:.4}",
                    irr_cpu[c],
                    irr_ref[c]
                );
            }
            for mip in 1..IBL_SPECULAR_MIP_COUNT {
                let rough = (mip as f32) / ((IBL_SPECULAR_MIP_COUNT - 1) as f32);
                let cpu_samples = ibl_cubemap_gpu::cpu_specular_sample_count_for_mip(mip);
                let spec_cpu = ibl_cubemap_gpu::cpu_prefilter_ggx_dir(dir, rough, &params, cpu_samples);
                let spec_ref = ibl_cubemap_gpu::cpu_prefilter_ggx_dir(dir, rough, &params, 256);
                for c in 0..3 {
                    let rel = (spec_cpu[c] - spec_ref[c]).abs() / spec_ref[c].max(0.05);
                    assert!(
                        rel < 0.08,
                        "specular GGX parity drift dir={dir:?} mip={mip} rough={rough} ch={c}: cpu={} ref={} rel={rel:.4}",
                        spec_cpu[c],
                        spec_ref[c]
                    );
                }
            }
        }
    }
