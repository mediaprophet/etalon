#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKSPACE_ROOT="$(cd "${REPO_ROOT}/.." && pwd)"
PRISM_BIN="${REPO_ROOT}/target/debug/prism"

if [[ ! -x "${PRISM_BIN}" ]]; then
    cargo build --manifest-path "${REPO_ROOT}/Cargo.toml" -p prism-cli
fi

PRISM_BIN="${PRISM_BIN}" REPO_ROOT="${REPO_ROOT}" WORKSPACE_ROOT="${WORKSPACE_ROOT}" python3 - <<'PY'
import os
import pathlib
import re
import subprocess
import sys
import tempfile

prism_bin = os.environ["PRISM_BIN"]
repo_root = pathlib.Path(os.environ["REPO_ROOT"])
ws_root = pathlib.Path(os.environ["WORKSPACE_ROOT"])

pass_count = 0
fail_count = 0

def validate_wgsl_text(label: str, source: str, tmp_dir: pathlib.Path) -> None:
    global pass_count, fail_count
    p = tmp_dir / "check.wgsl"
    p.write_text(source, encoding="utf-8")
    res = subprocess.run([prism_bin, str(p)], capture_output=True, text=True)
    if res.returncode == 0:
        pass_count += 1
    else:
        fail_count += 1
        sys.stderr.write(f"[FAIL] {label}\n{res.stderr}\n")

def validate_file(label: str, path: pathlib.Path, tmp_dir: pathlib.Path) -> None:
    validate_wgsl_text(label, path.read_text(encoding="utf-8"), tmp_dir)

with tempfile.TemporaryDirectory() as td:
    tmp = pathlib.Path(td)

    # 1. etalon-render standalone + multi-file linked shaders
    sdir = repo_root / "crates/etalon-render/src/shaders"
    linked_fragments = {
        "ambient.wgsl",
        "projector.wgsl",
        "mesh.wgsl",
        "output_composite.wgsl",
        "temporal_output.wgsl",
        "bloom.wgsl",
        "holographic.wgsl",
    }
    for f in sorted(sdir.glob("*.wgsl")):
        if f.name in linked_fragments:
            continue
        validate_file(f"etalon-render/{f.name}", f, tmp)

    linked_pairs = [
        ("etalon-render/ambient(linked)", ["spectral.wgsl", "ambient.wgsl"]),
        ("etalon-render/projector(linked)", ["spectral.wgsl", "projector.wgsl"]),
        ("etalon-render/mesh(linked)", ["shadow_receiver.wgsl", "mesh.wgsl"]),
        ("etalon-render/output(linked)", ["output_transform.wgsl", "output_composite.wgsl"]),
        ("etalon-render/temporal_output(linked)", ["output_transform.wgsl", "temporal_output.wgsl"]),
        ("etalon-render/bloom(linked)", ["output_transform.wgsl", "bloom.wgsl"]),
        ("etalon-render/holographic(linked)", ["spectral.wgsl", "holographic.wgsl"]),
    ]
    for label, parts in linked_pairs:
        merged = "\n".join((sdir / p).read_text(encoding="utf-8") for p in parts)
        validate_wgsl_text(label, merged, tmp)

    # etalon-render webizen_core shaders
    wc_dir = repo_root / "crates/etalon-render/src/webizen_core/shaders"
    if wc_dir.is_dir():
        for f in sorted(wc_dir.glob("*.wgsl")):
            validate_file(f"etalon-render/webizen_core/{f.name}", f, tmp)

    # 2. Linked WESL outputs (desktop + mobile + GLSL ES 3.00 bundle companion WGSLs)
    wesl_out = repo_root / "target/wesl_linked"
    if wesl_out.is_dir():
        for f in sorted(wesl_out.glob("*.wgsl")):
            validate_file(f"wesl_linked/{f.name}", f, tmp)

    # 3. Remaining etalon crates (inference, nquin, tensor, sense-gpu, diagnostics, wgsl-forge, core, blit)
    inf_dir = repo_root / "crates/etalon-inference/src/gpu_resources/shaders"
    for f in sorted(inf_dir.rglob("*.wgsl")):
        rel = f.relative_to(inf_dir)
        if f.name in ("dequant_template.wgsl", "fused_ffn.wgsl", "coop_gemv_subgroup.wgsl"):
            continue
        validate_file(f"etalon-inference/{rel}", f, tmp)

    # Link etalon-inference template-composed shaders
    for sub_label, base_dir in [("native", inf_dir), ("wasm", inf_dir / "wasm")]:
        tmpl_p = base_dir / "dequant_template.wgsl"
        ffn_p = base_dir / "fused_ffn.wgsl"
        if tmpl_p.exists() and ffn_p.exists():
            tmpl = tmpl_p.read_text(encoding="utf-8")
            gate_fn = tmpl.replace("$S", "_gate").replace("$W", "gate_words")
            up_fn = tmpl.replace("$S", "_up").replace("$W", "up_words")
            ffn_raw = ffn_p.read_text(encoding="utf-8")
            if "// @@DEQUANT_FUNCTIONS@@" in ffn_raw:
                ffn_src = ffn_raw.replace("// @@DEQUANT_FUNCTIONS@@", gate_fn + "\n" + up_fn)
            else:
                ffn_src = ffn_raw + "\n" + gate_fn + "\n" + up_fn
            validate_wgsl_text(f"etalon-inference/{sub_label}/fused_ffn(linked)", ffn_src, tmp)

    ft_p = inf_dir / "fused_transformer.wgsl"
    sg_p = inf_dir / "coop_gemv_subgroup.wgsl"
    if ft_p.exists() and sg_p.exists():
        sg_merged = "enable subgroups;\n" + ft_p.read_text(encoding="utf-8") + "\n" + sg_p.read_text(encoding="utf-8")
        validate_wgsl_text("etalon-inference/coop_gemv_subgroup(linked)", sg_merged, tmp)

    other_etalon_dirs = [
        repo_root / "crates/etalon-inference/src/projections",
        repo_root / "crates/etalon-nquin/src/shaders",
        repo_root / "crates/etalon-tensor/src/shaders",
        repo_root / "crates/etalon-sense-gpu/src",
        repo_root / "crates/etalon-diagnostics/src",
        repo_root / "crates/etalon-wgsl-forge/src/numerical",
        repo_root / "etalon/src/util",
    ]
    for d in other_etalon_dirs:
        if d.is_dir():
            for f in sorted(d.rglob("*.wgsl")):
                validate_file(f"etalon/{f.relative_to(repo_root)}", f, tmp)

    # etalon-core shaders (validate_draw + linked timestamp_normalization)
    vd_p = repo_root / "etalon-core/src/indirect_validation/validate_draw.wgsl"
    if vd_p.exists():
        validate_file("etalon-core/validate_draw.wgsl", vd_p, tmp)
    ts_common = repo_root / "etalon-core/src/timestamp_normalization/common.wgsl"
    ts_norm = repo_root / "etalon-core/src/timestamp_normalization/timestamp_normalization.wgsl"
    if ts_common.exists() and ts_norm.exists():
        validate_wgsl_text(
            "etalon-core/timestamp_normalization(linked)",
            ts_common.read_text(encoding="utf-8") + "\n" + ts_norm.read_text(encoding="utf-8"),
            tmp,
        )

    # 4. Vello #ifdef/#ifndef/#else/#endif + #import preprocessor for hypermedia-production & Aether
    def preprocess_vello(shader_dir: pathlib.Path, src: str, defines: set, seen: set) -> str:
        out_lines = []
        stack = []
        for line in src.splitlines():
            stripped = line.strip()
            if stripped.startswith("#ifdef "):
                sym = stripped[7:].strip()
                stack.append(sym in defines)
                continue
            if stripped.startswith("#ifndef "):
                sym = stripped[8:].strip()
                stack.append(sym not in defines)
                continue
            if stripped == "#else":
                if stack:
                    stack[-1] = not stack[-1]
                continue
            if stripped == "#endif":
                if stack:
                    stack.pop()
                continue
            if not all(stack):
                continue
            if stripped.startswith("#enable "):
                continue
            m = re.match(r"^\s*#import\s+([a-zA-Z0-9_:]+)", line)
            if m:
                mod_name = m.group(1).replace("::", "/")
                cand = shader_dir / f"{mod_name}.wgsl"
                if not cand.exists():
                    cand = shader_dir / "shared" / f"{mod_name}.wgsl"
                if cand.exists():
                    key = str(cand.resolve())
                    if key not in seen:
                        seen.add(key)
                        out_lines.append(preprocess_vello(shader_dir, cand.read_text(encoding="utf-8"), defines, seen))
                continue
            out_lines.append(line)
        return "\n".join(out_lines)

    for repo_name, vdir in [
        ("hypermedia-production", ws_root / "hypermedia-production/crates/vector-compute-shaders/shader"),
        ("Aether", ws_root / "Aether/vendor/hypermedia/vector-compute-shaders/shader"),
    ]:
        if vdir.is_dir():
            for f in sorted(vdir.glob("*.wgsl")):
                defs = {"full", "eight_bit"} if f.name == "fine.wgsl" else {"full"}
                resolved = preprocess_vello(vdir, f.read_text(encoding="utf-8"), defs, set())
                validate_wgsl_text(f"{repo_name}/vector-compute/{f.name}", resolved, tmp)

    # 5. Sibling repositories: qualiaDB, hypermedia-production pixel-buffer, webizen-website, synth, anvil, poet
    sibling_roots = [
        ("hypermedia-production", ws_root / "hypermedia-production/crates/pixel-buffer-output/shaders"),
        ("qualiaDB", ws_root / "qualiaDB/crates/qualia-core-db/src"),
        ("qualiaDB", ws_root / "qualiaDB/crates/webizen-render/src/shaders"),
        ("webizen-website", ws_root / "webizen-website/native/world-host/src"),
        ("synth", ws_root / "synth/docs/production-core"),
        ("anvil", ws_root / "anvil/crates"),
        ("poet", ws_root / "poet/crates"),
    ]
    for repo_name, sroot in sibling_roots:
        if not sroot.is_dir():
            continue
        for f in sorted(sroot.rglob("*.wgsl")):
            if "target" in f.parts or "tests" in f.parts:
                continue
            txt = f.read_text(encoding="utf-8", errors="ignore")
            if "coop_gemv_subgroup" in f.name:
                ft_q = f.parent / "fused_transformer.wgsl"
                if ft_q.exists():
                    validate_wgsl_text(
                        f"{repo_name}/{f.name}(linked)",
                        "enable subgroups;\n" + ft_q.read_text(encoding="utf-8") + "\n" + txt,
                        tmp,
                    )
                continue
            validate_file(f"{repo_name}/{f.relative_to(sroot)}", f, tmp)

print(f"Prism (Naga-derived) CLI Ecosystem WGSL Validation Summary: {pass_count} passed, {fail_count} failed.")
sys.exit(1 if fail_count else 0)
PY
