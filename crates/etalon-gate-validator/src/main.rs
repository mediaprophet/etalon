//! Native CLI entrypoint for `etalon-gate-validator`.
//!
//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

use std::ffi::OsString;
use std::fs;
use std::path::PathBuf;

use etalon_gate_validator::{
    parse_watermark_hex, validate_gate_request, GateValidationRequest,
};

#[derive(Clone, Debug, PartialEq)]
struct CliArgs {
    request: GateValidationRequest,
    out_json: Option<PathBuf>,
    show_help: bool,
}

fn usage() -> &'static str {
    "Usage: etalon-gate-validator --exr <path> [--exr <path> ...] --wav <path> [OPTIONS]

Required:
  --exr <path>                     OpenEXR 2.0 scanline frame path (repeatable, frame order)
  --wav <path>                     WAV PCM (16/24/32-bit int or 32-bit float) audio path

Options:
  --fps <f32>                      Frame rate in fps (default: 24.0)
  --max-flash-hz <f32>             ITU-R BT.1702 Harding flash ceiling in Hz (default: 3.0)
  --target-lufs <f32>              ITU-R BS.1770-4 integrated loudness target (default: -23.0)
  --lufs-tolerance <f32>           Loudness tolerance in LU (default: 1.0)
  --max-true-peak-dbtp <f32>       True-peak ceiling in dBTP (default: -1.0)
  --expected-watermark-hex <hex>   Expected 64-bit Haar DWT Anchor92 watermark hex digest
  --sanctuary-compare-exr <path>   Comparison OpenEXR path for Sanctuary zero-egress pixel diff (repeatable)
  --out-json <path>                Write pretty JSON receipt to file in addition to stdout
  -h, --help                       Show this help message

Exit codes:
  0  All gates passed (receipt.passed == true)
  1  CLI argument error or I/O failure
  2  One or more quality / integrity / Sanctuary gates failed"
}

fn take_value(
    flag: &str,
    inline: Option<OsString>,
    iter: &mut impl Iterator<Item = OsString>,
) -> Result<OsString, String> {
    if let Some(v) = inline {
        if v.is_empty() {
            return Err(format!("empty value provided for `{flag}`"));
        }
        return Ok(v);
    }
    iter.next()
        .ok_or_else(|| format!("missing value for `{flag}`"))
}

fn take_utf8(
    flag: &str,
    inline: Option<OsString>,
    iter: &mut impl Iterator<Item = OsString>,
) -> Result<String, String> {
    let raw = take_value(flag, inline, iter)?;
    raw.into_string()
        .map_err(|_| format!("non-UTF-8 value provided for `{flag}`"))
}

fn parse_f32_flag(flag: &str, val: &str) -> Result<f32, String> {
    let parsed: f32 = val
        .parse()
        .map_err(|e| format!("invalid float `{val}` for `{flag}`: {e}"))?;
    if !parsed.is_finite() {
        return Err(format!("non-finite float `{val}` for `{flag}`"));
    }
    Ok(parsed)
}

fn parse_cli_args<I, S>(args: I) -> Result<CliArgs, String>
where
    I: IntoIterator<Item = S>,
    S: Into<OsString>,
{
    let mut iter = args.into_iter().map(Into::into);
    let _program = iter.next();

    let mut request = GateValidationRequest::default();
    let mut out_json: Option<PathBuf> = None;
    let mut saw_wav = false;
    let mut saw_wm = false;
    let mut saw_out = false;

    while let Some(arg_os) = iter.next() {
        let arg_str = arg_os
            .to_str()
            .ok_or_else(|| "non-UTF-8 CLI flag encountered".to_string())?;

        if arg_str == "-h" || arg_str == "--help" {
            return Ok(CliArgs {
                request,
                out_json,
                show_help: true,
            });
        }

        let (flag, inline_val) = match arg_str.split_once('=') {
            Some((k, v)) => (k, Some(OsString::from(v))),
            None => (arg_str, None),
        };

        match flag {
            "--exr" => {
                let p = PathBuf::from(take_value(flag, inline_val, &mut iter)?);
                request.exr_paths.push(p);
            }
            "--wav" => {
                if saw_wav {
                    return Err("duplicate `--wav` argument".to_string());
                }
                saw_wav = true;
                request.wav_path = Some(PathBuf::from(take_value(flag, inline_val, &mut iter)?));
            }
            "--fps" => {
                let s = take_utf8(flag, inline_val, &mut iter)?;
                let v = parse_f32_flag(flag, &s)?;
                if v <= 0.0 {
                    return Err(format!("`--fps` must be > 0.0, got {v}"));
                }
                request.fps = v;
            }
            "--max-flash-hz" => {
                let s = take_utf8(flag, inline_val, &mut iter)?;
                let v = parse_f32_flag(flag, &s)?;
                if v <= 0.0 {
                    return Err(format!("`--max-flash-hz` must be > 0.0, got {v}"));
                }
                request.max_flash_hz = v;
            }
            "--target-lufs" => {
                let s = take_utf8(flag, inline_val, &mut iter)?;
                request.target_lufs = parse_f32_flag(flag, &s)?;
            }
            "--lufs-tolerance" => {
                let s = take_utf8(flag, inline_val, &mut iter)?;
                let v = parse_f32_flag(flag, &s)?;
                if v <= 0.0 {
                    return Err(format!("`--lufs-tolerance` must be > 0.0, got {v}"));
                }
                request.lufs_tolerance_lu = v;
            }
            "--max-true-peak-dbtp" => {
                let s = take_utf8(flag, inline_val, &mut iter)?;
                request.max_true_peak_dbtp = parse_f32_flag(flag, &s)?;
            }
            "--expected-watermark-hex" => {
                if saw_wm {
                    return Err("duplicate `--expected-watermark-hex` argument".to_string());
                }
                saw_wm = true;
                let s = take_utf8(flag, inline_val, &mut iter)?;
                let _ = parse_watermark_hex(&s)?;
                request.expected_watermark_hex = Some(s);
            }
            "--sanctuary-compare-exr" => {
                let p = PathBuf::from(take_value(flag, inline_val, &mut iter)?);
                request.sanctuary_compare_exr_paths.push(p);
            }
            "--out-json" => {
                if saw_out {
                    return Err("duplicate `--out-json` argument".to_string());
                }
                saw_out = true;
                out_json = Some(PathBuf::from(take_value(flag, inline_val, &mut iter)?));
            }
            other => {
                return Err(format!("unknown or unexpected argument `{other}`"));
            }
        }
    }

    if request.exr_paths.is_empty() {
        return Err("missing required `--exr <path>` argument".to_string());
    }
    if request.wav_path.is_none() {
        return Err("missing required `--wav <path>` argument".to_string());
    }
    if !request.sanctuary_compare_exr_paths.is_empty()
        && request.sanctuary_compare_exr_paths.len() != request.exr_paths.len()
    {
        return Err(format!(
            "`--sanctuary-compare-exr` count ({}) must match `--exr` count ({})",
            request.sanctuary_compare_exr_paths.len(),
            request.exr_paths.len()
        ));
    }

    Ok(CliArgs {
        request,
        out_json,
        show_help: false,
    })
}

fn run<I, S>(args: I) -> i32
where
    I: IntoIterator<Item = S>,
    S: Into<OsString>,
{
    let cli = match parse_cli_args(args) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("etalon-gate-validator: {err}\n\n{}", usage());
            return 1;
        }
    };

    if cli.show_help {
        println!("{}", usage());
        return 0;
    }

    let receipt = match validate_gate_request(&cli.request) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("etalon-gate-validator: {err}");
            return 1;
        }
    };

    let json = match serde_json::to_string_pretty(&receipt) {
        Ok(j) => j,
        Err(err) => {
            eprintln!("etalon-gate-validator: failed to serialize receipt JSON: {err}");
            return 1;
        }
    };

    if let Some(out_path) = &cli.out_json {
        if let Err(err) = fs::write(out_path, format!("{json}\n")) {
            eprintln!(
                "etalon-gate-validator: failed to write `{}`: {err}",
                out_path.display()
            );
            return 1;
        }
    }

    println!("{json}");
    if receipt.passed && receipt.status == "passed" {
        0
    } else {
        2
    }
}

fn main() {
    let code = run(std::env::args_os());
    std::process::exit(code);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_required_and_optional_cli_flags() {
        let parsed = parse_cli_args([
            "etalon-gate-validator",
            "--exr",
            "f0.exr",
            "--exr=f1.exr",
            "--wav",
            "mix.wav",
            "--fps",
            "24.0",
            "--max-flash-hz",
            "3.0",
            "--target-lufs=-23.0",
            "--expected-watermark-hex",
            "0x5145435043325041",
            "--out-json",
            "receipt.json",
        ])
        .expect("valid CLI flags parse");

        assert!(!parsed.show_help);
        assert_eq!(
            parsed.request.exr_paths,
            vec![PathBuf::from("f0.exr"), PathBuf::from("f1.exr")]
        );
        assert_eq!(parsed.request.wav_path, Some(PathBuf::from("mix.wav")));
        assert_eq!(parsed.request.fps, 24.0);
        assert_eq!(parsed.request.max_flash_hz, 3.0);
        assert_eq!(parsed.request.target_lufs, -23.0);
        assert_eq!(
            parsed.request.expected_watermark_hex.as_deref(),
            Some("0x5145435043325041")
        );
        assert_eq!(parsed.out_json, Some(PathBuf::from("receipt.json")));
    }

    #[test]
    fn rejects_missing_required_flags_and_bad_hex() {
        assert!(parse_cli_args(["etalon-gate-validator", "--wav", "mix.wav"]).is_err());
        assert!(parse_cli_args(["etalon-gate-validator", "--exr", "f0.exr"]).is_err());
        assert!(parse_cli_args([
            "etalon-gate-validator",
            "--exr",
            "f0.exr",
            "--wav",
            "mix.wav",
            "--expected-watermark-hex",
            "not_hex",
        ])
        .is_err());
        assert!(parse_cli_args([
            "etalon-gate-validator",
            "--exr",
            "f0.exr",
            "--wav",
            "mix.wav",
            "--fps",
            "0",
        ])
        .is_err());
    }
}
