import etalon::std::emf_core::{
    EMF_BAND_ALL_BIOPHYSICAL,
    EMF_SRC_CONSTITUTIVE_BIOPHYSICAL,
    emf_standpoint_wavelengths_nm
};
import etalon::std::emf_optics::{EmfFresnelStokes4};
import etalon::std::emf_shifts::{emf_planck_spectral_radiance4};
import etalon::std::emf_observer::{EmfWaveSample, emf_project_standpoint_linear_srgb};

fn emf_compose_wave_sample(
    radiance4: vec4<f32>,
    stokes_quv: vec3<f32>,
    kelvin_hint: f32,
    band_mask: u32,
    source_class: u32
) -> EmfWaveSample {
    var s: EmfWaveSample;
    s.radiance4 = max(radiance4, vec4<f32>(0.0));
    s.stokes_quv = stokes_quv;
    s.kelvin_hint = kelvin_hint;
    s.band_mask = band_mask;
    s.source_class = source_class;
    return s;
}
