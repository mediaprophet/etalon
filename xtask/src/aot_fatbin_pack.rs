// Copyright (c) 2026-2027 Timothy Charles Holborn — CC BY-NC-ND 4.0.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, bail};
use pico_args::Arguments;
use xshell::Shell;

pub const EFATBIN_MAGIC: [u8; 8] = *b"ETALFATB";
pub const QECP87_MANIFEST_MAGIC: [u8; 8] = *b"QECP87v1";
pub const EFATBIN_VERSION: u16 = 1;
pub const EFATBIN_ALIGNMENT: usize = 64;
pub const CORE_BOOT_PACK_MAX_BYTES: usize = 12 * 1024 * 1024;
pub const MAX_TIER_A_KERNELS_PER_SM: usize = 32;
pub const KERNEL_BUNDLE_MAGIC: u32 = 0x4B52_4E4C;
pub const EFATBIN_DIGEST_SHA256: u8 = 1;

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

pub fn sha256_digest(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (data.len() as u64) * 8;
    let pad_zeros = (56 + 64 - ((data.len() + 1) % 64)) % 64;
    let mut msg = Vec::with_capacity(data.len() + 1 + pad_zeros + 8);
    msg.extend_from_slice(data);
    msg.push(0x80);
    msg.resize(msg.len() + pad_zeros, 0u8);
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([chunk[i * 4], chunk[i * 4 + 1], chunk[i * 4 + 2], chunk[i * 4 + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(SHA256_K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g; g = f; f = e; e = d.wrapping_add(t1);
            d = c; c = b; b = a; a = t1.wrapping_add(t2);
        }
        for (dst, add) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *dst = dst.wrapping_add(add);
        }
    }
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PackSmArch {
    Sm80 = 0, Sm86 = 1, Sm89 = 2, Sm90a = 3, Sm100a = 4, Sm120 = 5,
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PackDtypeClass {
    MmaSyncBf16 = 0, MmaSyncFp8 = 1,
    HopperWgmmaBf16 = 2, HopperWgmmaFp8 = 3, HopperTmaClusterFp8 = 4,
    BlackwellTcgen05Bf16Fp8 = 5, BlackwellTcgen05Mxfp4 = 6, BlackwellTcgen05Nvfp4 = 7,
}

impl PackSmArch {
    pub const ALL: [Self; 6] = [Self::Sm80, Self::Sm86, Self::Sm89, Self::Sm90a, Self::Sm100a, Self::Sm120];

    pub const fn arch_flag(self) -> &'static str {
        ["sm_80", "sm_86", "sm_89", "sm_90a", "sm_100a", "sm_120"][self as usize]
    }

    pub const fn ptx_version(self) -> &'static str {
        ["8.0", "8.0", "8.4", "8.5", "8.7", "8.7"][self as usize]
    }
}

impl PackDtypeClass {
    pub const ALL: [Self; 8] = [
        Self::MmaSyncBf16, Self::MmaSyncFp8, Self::HopperWgmmaBf16, Self::HopperWgmmaFp8,
        Self::HopperTmaClusterFp8, Self::BlackwellTcgen05Bf16Fp8,
        Self::BlackwellTcgen05Mxfp4, Self::BlackwellTcgen05Nvfp4,
    ];
}

pub const fn is_sm_dtype_valid(sm: PackSmArch, dtype: PackDtypeClass) -> bool {
    match dtype {
        PackDtypeClass::MmaSyncBf16 => matches!(sm, PackSmArch::Sm80 | PackSmArch::Sm86 | PackSmArch::Sm89),
        PackDtypeClass::MmaSyncFp8 => matches!(sm, PackSmArch::Sm89),
        PackDtypeClass::HopperWgmmaBf16 | PackDtypeClass::HopperWgmmaFp8 | PackDtypeClass::HopperTmaClusterFp8 => {
            matches!(sm, PackSmArch::Sm90a)
        }
        PackDtypeClass::BlackwellTcgen05Bf16Fp8 | PackDtypeClass::BlackwellTcgen05Mxfp4 | PackDtypeClass::BlackwellTcgen05Nvfp4 => {
            matches!(sm, PackSmArch::Sm100a | PackSmArch::Sm120)
        }
    }
}

const TIER_A_CANONICAL_KERNELS: [&str; 18] = [
    "fa2_varlen_tile_bitmask", "gdn_chunk64_wy_fwd", "gdn_chunk64_wy_bwd",
    "sonic_moe_grouped_gemm", "chunked_dual_lse_ce", "forge_log_logic_horn",
    "fused_residual_rmsnorm", "kahan_philox_sr_cast", "polar_express_normuon",
    "sram_precond_soap", "adopt_8bit_step", "stiefel_qr_retract",
    "radix_paged_kv_rollout", "matryoshka_4block_head", "rho1_rank0_frozen_nll",
    "arena_radix_expert_sort", "dmos_paged_lora_seg_gemm", "sanctuary_r7_memset_fence",
];

fn push_lz4_ext(out: &mut Vec<u8>, len: usize) {
    if len >= 15 {
        let mut rem = len - 15;
        while rem >= 255 { out.push(255); rem -= 255; }
        out.push(rem as u8);
    }
}

pub fn lz4_compress_block(src: &[u8]) -> Vec<u8> {
    if src.is_empty() { return Vec::new(); }
    let (mut out, mut dict) = (Vec::with_capacity(src.len()), vec![usize::MAX; 4096]);
    let (mut anchor, mut ip) = (0usize, 0usize);
    while ip + 12 <= src.len() {
        let w = u32::from_le_bytes([src[ip], src[ip + 1], src[ip + 2], src[ip + 3]]);
        let h = ((w.wrapping_mul(2_654_435_761)) >> 20) as usize;
        let ref_pos = dict[h];
        dict[h] = ip;
        if ref_pos != usize::MAX && ip > ref_pos && (ip - ref_pos) <= 65_535 && src[ref_pos..ref_pos + 4] == src[ip..ip + 4] {
            let (max_m, mut mlen) = (src.len() - 5 - ip, 4usize);
            while mlen < max_m && src[ref_pos + mlen] == src[ip + mlen] { mlen += 1; }
            let (lit_len, ml_code) = (ip - anchor, mlen - 4);
            out.push(((lit_len.min(15) as u8) << 4) | (ml_code.min(15) as u8));
            push_lz4_ext(&mut out, lit_len);
            out.extend_from_slice(&src[anchor..ip]);
            out.extend_from_slice(&((ip - ref_pos) as u16).to_le_bytes());
            push_lz4_ext(&mut out, ml_code);
            ip += mlen;
            anchor = ip;
        } else {
            ip += 1;
        }
    }
    let tail = src.len() - anchor;
    out.push((tail.min(15) as u8) << 4);
    push_lz4_ext(&mut out, tail);
    out.extend_from_slice(&src[anchor..]);
    out
}

pub fn lz4_decompress_block(src: &[u8], expected_len: usize) -> anyhow::Result<Vec<u8>> {
    let (mut out, mut ip) = (Vec::with_capacity(expected_len), 0usize);
    let read_ext = |src: &[u8], ip: &mut usize, mut acc: usize| -> anyhow::Result<usize> {
        loop {
            let b = *src.get(*ip).context("truncated LZ4 varint")?;
            *ip += 1;
            acc = acc.checked_add(b as usize).context("LZ4 length overflow")?;
            if b != 255 { return Ok(acc); }
        }
    };
    while ip < src.len() {
        let token = src[ip];
        ip += 1;
        let mut lit_len = (token >> 4) as usize;
        if lit_len == 15 { lit_len = read_ext(src, &mut ip, 15)?; }
        if ip + lit_len > src.len() || out.len() + lit_len > expected_len {
            bail!("LZ4 literal bounds violation");
        }
        out.extend_from_slice(&src[ip..ip + lit_len]);
        ip += lit_len;
        if ip == src.len() { break; }
        if ip + 2 > src.len() { bail!("truncated LZ4 match offset"); }
        let offset = u16::from_le_bytes([src[ip], src[ip + 1]]) as usize;
        ip += 2;
        if offset == 0 || offset > out.len() { bail!("invalid LZ4 match offset"); }
        let mut mlen = (token & 0x0F) as usize;
        if mlen == 15 { mlen = read_ext(src, &mut ip, 15)?; }
        mlen += 4;
        if out.len() + mlen > expected_len { bail!("LZ4 match exceeds expected_len"); }
        let start = out.len() - offset;
        for i in 0..mlen { out.push(out[start + i]); }
    }
    if out.len() != expected_len { bail!("LZ4 length mismatch"); }
    Ok(out)
}

fn kernels_for_valid_slice(dtype: PackDtypeClass) -> &'static [&'static str] {
    match dtype {
        PackDtypeClass::MmaSyncBf16 => &TIER_A_CANONICAL_KERNELS[..18],
        PackDtypeClass::MmaSyncFp8 => &TIER_A_CANONICAL_KERNELS[..10],
        PackDtypeClass::HopperWgmmaBf16 => &TIER_A_CANONICAL_KERNELS[..12],
        PackDtypeClass::HopperWgmmaFp8 => &TIER_A_CANONICAL_KERNELS[..12],
        PackDtypeClass::HopperTmaClusterFp8 => &TIER_A_CANONICAL_KERNELS[..6],
        PackDtypeClass::BlackwellTcgen05Bf16Fp8 => &TIER_A_CANONICAL_KERNELS[..12],
        PackDtypeClass::BlackwellTcgen05Mxfp4 => &TIER_A_CANONICAL_KERNELS[..10],
        PackDtypeClass::BlackwellTcgen05Nvfp4 => &TIER_A_CANONICAL_KERNELS[..10],
    }
}

pub fn build_core_boot_efatbin() -> anyhow::Result<Vec<u8>> {
    let mut slices = Vec::new();
    let mut per_sm_kernels = [0usize; 6];
    for sm in PackSmArch::ALL {
        for dtype in PackDtypeClass::ALL {
            if !is_sm_dtype_valid(sm, dtype) { continue; }
            let names = kernels_for_valid_slice(dtype);
            per_sm_kernels[sm as usize] += names.len();
            if per_sm_kernels[sm as usize] > MAX_TIER_A_KERNELS_PER_SM {
                bail!("SM {} exceeded <= 32 Tier-A kernel budget", sm.arch_flag());
            }
            let mut raw = Vec::new();
            raw.extend_from_slice(&KERNEL_BUNDLE_MAGIC.to_le_bytes());
            raw.extend_from_slice(&(names.len() as u16).to_le_bytes());
            raw.extend_from_slice(&[sm as u8, dtype as u8]);
            for (kid, &kname) in names.iter().enumerate() {
                let ptx = format!(
                    ".version {}\n.target {}\n.address_size 64\n.visible .entry {kname}(.param .u64 ctrl_ptr)\n{{\n    ret;\n}}\n",
                    sm.ptx_version(), sm.arch_flag()
                );
                raw.extend_from_slice(&(kid as u16).to_le_bytes());
                raw.extend_from_slice(&(kname.len() as u16).to_le_bytes());
                raw.extend_from_slice(&(ptx.len() as u32).to_le_bytes());
                raw.extend_from_slice(kname.as_bytes());
                raw.extend_from_slice(ptx.as_bytes());
            }
            slices.push((sm, dtype, names.len() as u16, (1u32 << names.len()) - 1, raw));
        }
    }

    let mut payload_cursor = 64 + slices.len() * 64;
    let (mut toc, mut payloads, mut sm_mask) = (Vec::with_capacity(slices.len() * 64), Vec::new(), 0u8);
    for (sm, dtype, kcount, fmask, raw) in &slices {
        sm_mask |= 1u8 << (*sm as u8);
        let raw_digest = sha256_digest(raw);
        let comp = lz4_compress_block(raw);
        let padded_len = comp.len().div_ceil(EFATBIN_ALIGNMENT) * EFATBIN_ALIGNMENT;
        let mut entry = [0u8; 64];
        entry[0] = *sm as u8;
        entry[1] = *dtype as u8;
        entry[2..4].copy_from_slice(&kcount.to_le_bytes());
        entry[4..8].copy_from_slice(&fmask.to_le_bytes());
        entry[8..16].copy_from_slice(&(payload_cursor as u64).to_le_bytes());
        entry[16..20].copy_from_slice(&(comp.len() as u32).to_le_bytes());
        entry[20..24].copy_from_slice(&(raw.len() as u32).to_le_bytes());
        entry[32..64].copy_from_slice(&raw_digest);
        toc.extend_from_slice(&entry);
        payloads.extend_from_slice(&comp);
        payloads.resize(payloads.len() + (padded_len - comp.len()), 0u8);
        payload_cursor += padded_len;
    }

    let (manifest_off, total_bytes) = (payload_cursor, payload_cursor + 128);
    if total_bytes > CORE_BOOT_PACK_MAX_BYTES {
        bail!("CoreBootPack size {total_bytes} exceeds 12 MiB ceiling");
    }
    let toc_digest = sha256_digest(&toc);
    let mut out = Vec::with_capacity(total_bytes);
    let mut hdr = [0u8; 64];
    hdr[0..8].copy_from_slice(&EFATBIN_MAGIC);
    hdr[8..10].copy_from_slice(&EFATBIN_VERSION.to_le_bytes());
    hdr[10..12].copy_from_slice(&(slices.len() as u16).to_le_bytes());
    hdr[12] = sm_mask;
    hdr[13] = EFATBIN_DIGEST_SHA256;
    hdr[14..16].copy_from_slice(&0x0003u16.to_le_bytes());
    hdr[16..24].copy_from_slice(&(total_bytes as u64).to_le_bytes());
    hdr[24..32].copy_from_slice(&(manifest_off as u64).to_le_bytes());
    hdr[32..64].copy_from_slice(&toc_digest);
    out.extend_from_slice(&hdr);
    out.extend_from_slice(&toc);
    out.extend_from_slice(&payloads);

    let (ed_fp, ml_fp) = ([0xE2u8; 16], [0x87u8; 16]);
    let merkle_root = sha256_digest(&out);
    let mut cmsg = Vec::with_capacity(91);
    cmsg.extend_from_slice(b"QECP-87-ETALFATB-v1");
    cmsg.extend_from_slice(&ed_fp);
    cmsg.extend_from_slice(&ml_fp);
    cmsg.extend_from_slice(&(manifest_off as u64).to_le_bytes());
    cmsg.extend_from_slice(&merkle_root);
    let commit = sha256_digest(&cmsg);

    let mut env = [0u8; 128];
    env[0..8].copy_from_slice(&QECP87_MANIFEST_MAGIC);
    env[8..24].copy_from_slice(&ed_fp);
    env[24..40].copy_from_slice(&ml_fp);
    env[40..48].copy_from_slice(&(manifest_off as u64).to_le_bytes());
    env[48..56].copy_from_slice(&1u64.to_le_bytes());
    env[64..96].copy_from_slice(&merkle_root);
    env[96..128].copy_from_slice(&commit);
    out.extend_from_slice(&env);
    Ok(out)
}

pub fn validate_output_path_outside_git_repo(repo_root: &Path, out_path: &Path) -> anyhow::Result<()> {
    if out_path.extension().and_then(|e| e.to_str()) == Some("cubin") {
        bail!("raw .cubin blobs are forbidden by ADV-22");
    }
    let abs_repo = repo_root.canonicalize().unwrap_or_else(|_| repo_root.to_path_buf());
    let abs_out = if out_path.is_absolute() {
        out_path.to_path_buf()
    } else {
        abs_repo.join(out_path)
    };
    if abs_out.starts_with(&abs_repo) {
        bail!("refusing to write binary fatbin inside git repository tree: {}", abs_out.display());
    }
    Ok(())
}

pub fn verify_efatbin_single_sm_slice(bytes: &[u8], target_sm: PackSmArch) -> anyhow::Result<usize> {
    if bytes.len() > CORE_BOOT_PACK_MAX_BYTES || !bytes.len().is_multiple_of(64) || bytes.len() < 192 {
        bail!("invalid CoreBootPack container size or alignment");
    }
    if bytes[0..8] != EFATBIN_MAGIC { bail!("invalid ETALFATB magic"); }
    let slice_count = u16::from_le_bytes([bytes[10], bytes[11]]) as usize;
    let manifest_off = u64::from_le_bytes(bytes[24..32].try_into().unwrap()) as usize;
    if manifest_off + 128 != bytes.len() { bail!("corrupt manifest offset"); }
    if sha256_digest(&bytes[64..64 + slice_count * 64]) != bytes[32..64] {
        bail!("TOC SHA-256 mismatch");
    }
    let env = &bytes[manifest_off..];
    if env[0..8] != QECP87_MANIFEST_MAGIC || sha256_digest(&bytes[..manifest_off]) != env[64..96] {
        bail!("QECP-87 container merkle root mismatch");
    }
    let mut loaded = 0usize;
    for idx in 0..slice_count {
        let e = &bytes[64 + idx * 64..64 + (idx + 1) * 64];
        if e[0] != target_sm as u8 { continue; }
        let off = u64::from_le_bytes(e[8..16].try_into().unwrap()) as usize;
        let clen = u32::from_le_bytes(e[16..20].try_into().unwrap()) as usize;
        let ulen = u32::from_le_bytes(e[20..24].try_into().unwrap()) as usize;
        let raw = lz4_decompress_block(&bytes[off..off + clen], ulen)?;
        if sha256_digest(&raw) != e[32..64] { bail!("slice SHA-256 mismatch"); }
        loaded += 1;
    }
    if loaded == 0 { bail!("missing target SM slice"); }
    Ok(loaded)
}

pub fn run_build_aot_fatbins(shell: Shell, mut args: Arguments) -> anyhow::Result<()> {
    let verify_only = args.contains("--verify-only");
    let output: Option<PathBuf> = args.opt_value_from_str("--output")?;
    let rest = args.finish();
    if !rest.is_empty() {
        bail!("unexpected arguments to build-aot-fatbins: {rest:?}");
    }
    let blob = build_core_boot_efatbin()?;
    let _ = verify_efatbin_single_sm_slice(&blob, PackSmArch::Sm89)?;
    if let (false, Some(out_path)) = (verify_only, output) {
        validate_output_path_outside_git_repo(&shell.current_dir(), &out_path)?;
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&out_path, &blob)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aot_fatbin_sha256_pruning_12mib_cap_and_1bit_corruption_guard() {
        let abc = sha256_digest(b"abc");
        assert_eq!(&abc[..4], &[0xba, 0x78, 0x16, 0xbf]);

        let valid = PackSmArch::ALL
            .iter()
            .flat_map(|&s| PackDtypeClass::ALL.iter().map(move |&d| (s, d)))
            .filter(|&(s, d)| is_sm_dtype_valid(s, d))
            .count();
        assert_eq!(valid, 13);
        assert!(!is_sm_dtype_valid(PackSmArch::Sm80, PackDtypeClass::MmaSyncFp8));
        assert!(!is_sm_dtype_valid(PackSmArch::Sm89, PackDtypeClass::HopperWgmmaBf16));
        assert!(!is_sm_dtype_valid(PackSmArch::Sm90a, PackDtypeClass::BlackwellTcgen05Mxfp4));

        let mut pack = build_core_boot_efatbin().unwrap();
        assert!(pack.len() <= CORE_BOOT_PACK_MAX_BYTES && pack.len().is_multiple_of(64));
        assert_eq!(verify_efatbin_single_sm_slice(&pack, PackSmArch::Sm90a).unwrap(), 3);

        let repo = Path::new("/home/antigravity/mediaprophet/etalon");
        assert!(validate_output_path_outside_git_repo(repo, Path::new("crates/leak.efatbin")).is_err());
        assert!(validate_output_path_outside_git_repo(repo, Path::new("/tmp/leak.cubin")).is_err());
        assert!(validate_output_path_outside_git_repo(repo, Path::new("/tmp/etalon-train-boot.efatbin")).is_ok());

        pack[192] ^= 0x01;
        assert!(verify_efatbin_single_sm_slice(&pack, PackSmArch::Sm90a).is_err());
    }
}
