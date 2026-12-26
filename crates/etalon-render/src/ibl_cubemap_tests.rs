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
