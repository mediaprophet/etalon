// Copyright (c) 2026-2027 Timothy Charles Holborn — CC BY-NC-ND 4.0.
#![deny(clippy::large_stack_arrays)]

pub use etalon_wgsl_forge;
pub use etalon_wgsl_forge::*;

pub mod cache_envelope;
pub mod law_gate;
pub mod ptx_verify;
pub mod remat;
pub mod tensor_graph;

pub use cache_envelope::{
    blake3_hash_pure, compute_payload_blake3, CacheIntegrityError, CachePayloadKind,
    ForgeVerifiedCacheEnvelope, PureBlake3Hasher, FORGE_CACHE_ENVELOPE_BYTES,
    FORGE_CACHE_ENVELOPE_VERSION,
};
pub use law_gate::{
    sanitize_control_flags_for_dp, verify_graph_and_laws, verify_law_declaration,
    LawDeclarationDesc, LawGateError, LawGatePolicy, LawGateReport, LawKind,
};
pub use ptx_verify::{verify_tmem_balanced_cfg, TmemCfgReport, TmemVerifyError};
pub use remat::{
    binomial_capacity, extract_dace_containers_from_graph, minimal_repetition_level,
    optimal_griewank_walther_advances, plan_revolve_wavefield, solve_checkmate_dp,
    solve_checkmate_remat_for_graph, CheckmateRematPlan, DaCeMacroContainer, DeviceRoofProfile,
    MacroContainerKind, RematError, RematPolicy, RevolveAction, RevolveError, RevolveStateMachine,
    RevolveWavePlan,
};
pub use tensor_graph::{
    dual_lse_loss_and_grad_f64, eval_gemm_vjp_f64, outline_repeated_layers, synthesize_macro_vjp,
    CublasLtGemmBinding, ForgeMacroNode, ForgeTensorDType, ForgeTensorDesc, ForgeTensorGraph,
    ForgeTensorOp, HornGradMode, LayerArenaStrideEntry, NodeId, OptimizerKind,
    OutlinedBlockTemplate, OutlinedTensorGraph, PcGradScope, SonicRoundingMode, SynthesizedVjpNode,
    SynthesizedVjpPlan, TensorGraphError, TensorId, VjpKernelTemplate,
    DEFAULT_TENSOR_ARENA_ALIGN, DMOS_MAX_HOT_VRAM_SLOTS,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn facade_reexports_arena_and_specialization_apis() {
        let _ = crate::FORGE_SCHEMA_VERSION_NUM;
        let _ = crate::arena_passes::slm_aliasing::SLM_CAP_16KB;
        let _ = crate::arena_passes::slm_aliasing::SLM_CAP_32KB;
        let _ = crate::specialization_matrix::SpecializationTier::Tier1DynamicUniform;
        let _ = crate::emit::native_fast_path::NativeTarget::SpirV;
        let _ = crate::etalon_wgsl_forge::FORGE_CACHE_MAGIC;
    }

    #[test]
    fn end_to_end_macro_graph_law_gate_vjp_remat_and_cache_seal() {
        let mut g = ForgeTensorGraph::new();
        let x = g
            .add_tensor(ForgeTensorDesc::new("x", &[1024, 512], ForgeTensorDType::Bf16, false).unwrap())
            .unwrap();
        let mut lora = ForgeTensorDesc::new("lora_ab", &[512, 512], ForgeTensorDType::Bf16, true).unwrap();
        lora.is_parameter = true;
        lora.cartridge_slot = 2;
        let lora_id = g.add_tensor(lora).unwrap();

        let norm = g
            .add_tensor(ForgeTensorDesc::new("norm", &[1024, 512], ForgeTensorDType::Fp8E4m3, false).unwrap())
            .unwrap();
        g.add_node(
            ForgeTensorOp::FusedResidualRmsNormFp8 {
                tokens: 1024,
                hidden_dim: 512,
                eps: 1.0e-6,
                delta_attn_sources: 1,
                emit_fp8: true,
            },
            &[x],
            norm,
            Some(0),
            0,
            false,
        )
        .unwrap();

        let h = g
            .add_tensor(ForgeTensorDesc::new("h", &[1024, 512], ForgeTensorDType::Bf16, false).unwrap())
            .unwrap();
        g.add_node(
            ForgeTensorOp::PagedOLoRaSegGemm {
                tokens: 1024,
                d_in: 512,
                d_out: 512,
                active_rank: 16,
                r_max_envelope: 64,
                cartridge_slot: 2,
            },
            &[norm, lora_id],
            h,
            Some(0),
            0,
            false,
        )
        .unwrap();

        let ce = g
            .add_tensor(ForgeTensorDesc::new("ce", &[1], ForgeTensorDType::F32, false).unwrap())
            .unwrap();
        g.add_node(
            ForgeTensorOp::ChunkedDualLseCrossEntropy {
                tokens: 1024,
                hidden_dim: 512,
                vocab_size: 65_536,
                vocab_tile: 4_096,
                lambda_shacl: 0.5,
                z_loss_coeff: 1.0e-4,
                logit_softcap: 0.0,
            },
            &[h],
            ce,
            None,
            0,
            false,
        )
        .unwrap();
        g.mark_loss(ce).unwrap();

        let law = LawDeclarationDesc {
            name: "radiative_equilibrium".to_string(),
            kind: LawKind::Physical,
            lhs_unit: PhysicalUnit::irradiance(),
            rhs_unit: PhysicalUnit::heat_flux(),
            lhs_frame: Some(CoordFrame::WorldSpace),
            rhs_frame: Some(CoordFrame::WorldSpace),
            residual_scale: 1.0,
        };
        let gate_rep = verify_graph_and_laws(&g, &[law], &LawGatePolicy::default()).unwrap();
        assert_eq!(gate_rep.laws_verified, 1);

        let vjp = synthesize_macro_vjp(&g).unwrap();
        assert_eq!(vjp.reverse_nodes.len(), 2);

        let remat_plan = solve_checkmate_remat_for_graph(
            &g,
            DeviceRoofProfile::h3_desktop_dgpu(),
            64 * 1024 * 1024,
        )
        .unwrap();
        assert_eq!(remat_plan.policies[0], RematPolicy::RecomputeFused);
        assert_eq!(remat_plan.policies[1], RematPolicy::SaveArena);
        assert_eq!(remat_plan.policies[2], RematPolicy::SaveArena);
    }
}
