import etalon::std::math::{ETALON_PI, ETALON_INV_PI};
import etalon::std::emf_optics::{EmfFresnelStokes4, emf_fresnel_dielectric_stokes4};

struct EmfBrdfResponse4 {
    radiance4: vec4<f32>,
    stokes_qu: vec2<f32>,
}

fn d_ggx_isotropic(n_dot_h: f32, alpha: f32) -> f32 {
    let a2 = max(alpha * alpha, 1.0e-4);
    let f = fma(n_dot_h * a2 - n_dot_h, n_dot_h, 1.0);
    return a2 / max(ETALON_PI * f * f, 1.0e-7);
}

fn d_ggx_anisotropic(n_dot_h: f32, t_dot_h: f32, b_dot_h: f32, at: f32, ab: f32) -> f32 {
    let a2 = max(at * ab, 1.0e-4);
    let v = vec3<f32>(ab * t_dot_h, at * b_dot_h, a2 * n_dot_h);
    let v2 = dot(v, v);
    let w2 = a2 / max(v2, 1.0e-7);
    return a2 * w2 * w2 * ETALON_INV_PI;
}

fn v_smith_ggx_correlated(n_dot_v: f32, n_dot_l: f32, alpha: f32) -> f32 {
    let a2 = max(alpha * alpha, 1.0e-4);
    let ggx_v = n_dot_l * sqrt(fma(n_dot_v * (1.0 - a2), n_dot_v, a2));
    let ggx_l = n_dot_v * sqrt(fma(n_dot_l * (1.0 - a2), n_dot_l, a2));
    return 0.5 / max(ggx_v + ggx_l, 1.0e-5);
}

fn f_schlick_vec3(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    let m = clamp(1.0 - cos_theta, 0.0, 1.0);
    let m2 = m * m;
    return f0 + (vec3<f32>(1.0) - f0) * (m2 * m2 * m);
}

fn f_schlick_vec4(cos_theta: f32, f0: vec4<f32>) -> vec4<f32> {
    let m = clamp(1.0 - cos_theta, 0.0, 1.0);
    let m2 = m * m;
    return f0 + (vec4<f32>(1.0) - f0) * (m2 * m2 * m);
}

fn d_charlie_sheen(n_dot_h: f32, roughness: f32) -> f32 {
    let inv_alpha = 1.0 / max(roughness, 0.04);
    let cos2h = n_dot_h * n_dot_h;
    let sin2h = max(1.0 - cos2h, 0.0078125);
    return (2.0 + inv_alpha) * pow(sin2h, inv_alpha * 0.5) / (2.0 * ETALON_PI);
}

fn thin_film_airy_iridescence(cos_theta: f32, film_nm: f32, film_ior: f32) -> vec3<f32> {
    let sin2_t = (1.0 - cos_theta * cos_theta) / max(film_ior * film_ior, 1.0);
    let cos_t = sqrt(max(1.0 - sin2_t, 0.0));
    let opd_nm = 2.0 * film_ior * film_nm * cos_t;
    let phase = vec3<f32>(6.2831853) * (opd_nm / vec3<f32>(630.0, 532.0, 460.0)) + vec3<f32>(ETALON_PI);
    return clamp(0.5 - 0.5 * cos(phase), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn evaluate_analytical_sss(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    subsurface_tint: vec3<f32>,
    thickness: f32,
    sss_amount: f32
) -> vec3<f32> {
    let n_dot_l = dot(n, l);
    let wrap = clamp((n_dot_l + 0.45 * sss_amount) / (1.0 + 0.45 * sss_amount), 0.0, 1.0);
    let scatter_dir = normalize(l + n * 0.38);
    let back_trans = pow(clamp(dot(v, -scatter_dir), 0.0, 1.0), 3.2) * exp(-max(thickness, 0.05) * 2.4);
    return subsurface_tint * sss_amount * (wrap * 0.35 + back_trans * 1.15);
}

fn evaluate_emf_sss4(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    transmittance_spectrum4: vec4<f32>,
    light_spectrum4: vec4<f32>,
    thickness: f32,
    sss_amount: f32
) -> vec4<f32> {
    let n_dot_l = dot(n, l);
    let wrap = clamp((n_dot_l + 0.45 * sss_amount) / (1.0 + 0.45 * sss_amount), 0.0, 1.0);
    let scatter_dir = normalize(l + n * 0.38);
    let back_trans = pow(clamp(dot(v, -scatter_dir), 0.0, 1.0), 3.2) * exp(-max(thickness, 0.05) * 2.3);
    return transmittance_spectrum4 * light_spectrum4 * (sss_amount * (wrap * 0.36 + back_trans * 1.18));
}

fn evaluate_emf_cook_torrance4(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    diffuse_refl4: vec4<f32>,
    fresnel_stokes: EmfFresnelStokes4,
    light_spectrum4: vec4<f32>,
    roughness: f32,
    metallic: f32,
    ao: f32
) -> EmfBrdfResponse4 {
    let n_dot_v = max(dot(n, v), 1.0e-4);
    let n_dot_l = max(dot(n, l), 0.0);
    let h = normalize(v + l);
    let n_dot_h = clamp(dot(n, h), 0.0, 1.0);

    let perc_rough = clamp(roughness, 0.045, 1.0);
    let alpha = perc_rough * perc_rough;
    let d = d_ggx_isotropic(n_dot_h, alpha);
    let vis = v_smith_ggx_correlated(n_dot_v, max(n_dot_l, 1.0e-4), alpha);
    let energy_comp = vec4<f32>(1.0) + fresnel_stokes.refl4 * (1.0 / max(1.0 - 0.28 * alpha, 0.35) - 1.0);

    let spec4 = (d * vis) * fresnel_stokes.refl4 * energy_comp * n_dot_l * light_spectrum4;
    let kd4 = (vec4<f32>(1.0) - fresnel_stokes.refl4) * (1.0 - clamp(metallic, 0.0, 1.0));
    let diff4 = kd4 * diffuse_refl4 * ETALON_INV_PI * mix(0.65, 1.0, ao) * n_dot_l * light_spectrum4;

    let spec_i = dot(spec4, vec4<f32>(0.25));
    let depol_rough = clamp(1.0 - 0.62 * perc_rough, 0.15, 1.0);
    var out: EmfBrdfResponse4;
    out.radiance4 = diff4 + spec4;
    out.stokes_qu = fresnel_stokes.stokes_qu_ratio * (spec_i * depol_rough);
    return out;
}

fn evaluate_cook_torrance_pbr(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    albedo: vec3<f32>,
    roughness: f32,
    metallic: f32,
    ao: f32
) -> vec3<f32> {
    let n_dot_v = max(dot(n, v), 1.0e-4);
    let n_dot_l = max(dot(n, l), 0.0);
    let h = normalize(v + l);
    let n_dot_h = clamp(dot(n, h), 0.0, 1.0);
    let l_dot_h = clamp(dot(l, h), 0.0, 1.0);

    let perc_rough = clamp(roughness, 0.045, 1.0);
    let alpha = perc_rough * perc_rough;
    let f0 = mix(vec3<f32>(0.04), albedo, clamp(metallic, 0.0, 1.0));

    let d = d_ggx_isotropic(n_dot_h, alpha);
    let vis = v_smith_ggx_correlated(n_dot_v, max(n_dot_l, 1.0e-4), alpha);
    let f = f_schlick_vec3(l_dot_h, f0);

    let energy_comp = vec3<f32>(1.0) + f0 * (1.0 / max(1.0 - 0.28 * alpha, 0.35) - 1.0);
    let specular = d * vis * f * energy_comp;
    let kd = (vec3<f32>(1.0) - f) * (1.0 - clamp(metallic, 0.0, 1.0));
    let diffuse = kd * albedo * ETALON_INV_PI * mix(0.65, 1.0, ao);
    return (diffuse + specular) * n_dot_l;
}
