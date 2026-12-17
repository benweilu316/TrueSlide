"""
Command-Line Interface for TrueSlide:
  - trueslide restore : Joint multi-channel RND-PhyRestore v2.1 (2x/4x HDR + optional --auto-psf)
  - trueslide verify  : Independent anti-hallucination physical judge & nullspace lock heatmap
  - trueslide merge   : Two-stage DAPI-anchored multi-round registration & merge with Jacobian lock
  - trueslide analyze : Automated tumor-nest delineation + single-cell segmentation + immune spatial profiling
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np

from .audit import audit_channel_restoration, build_evidence_bundle, single_cell_fidelity_audit
from .downstream import analyze_tumor_immune_spatial
from .io_ome import read_ome_channels, write_pyramidal_ome_tiff
from .psf_calib import calibrate_slide_psf
from .registration import apply_coarse_tps_warp, estimate_global_rigid_dapi, fit_dapi_smooth_tps_field
from .rnd_restore import restore_slide_rnd
from .verify import verify_slide_restoration


def _read_any_image_channels(path: str, ch_indices=None):
    """Read multi-channel TIFF/OME-TIFF or standard PNG/JPG image into (pages_list, names_list)."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".tif", ".tiff"):
        return read_ome_channels(path, ch_indices)
    arr = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    if arr.ndim == 2:
        pages, names = [np.ascontiguousarray(arr)], ["Channel_0"]
    else:
        # OpenCV reads BGR(A); keep channels in order
        C = arr.shape[2]
        pages = [np.ascontiguousarray(arr[..., i]) for i in range(C)]
        names = [f"Channel_{i}" for i in range(C)]
    if ch_indices is not None:
        pages = [pages[i] for i in ch_indices]
        names = [names[i] for i in ch_indices]
    return pages, names


def _parse_int_list(s: str):
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def _parse_float_list(s: str):
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def cmd_restore(args):
    ch_idx = _parse_int_list(args.channels) if args.channels else None
    pages, names = read_ome_channels(args.input, ch_idx)
    C = len(pages)
    psf_report = None
    spatial_grids = None

    if args.auto_psf:
        bounds = _parse_float_list(args.psf_bounds)
        if len(bounds) != 2 or bounds[0] >= bounds[1]:
            raise ValueError(f"--psf-bounds must be 'min,max' with min < max, got {args.psf_bounds!r}")
        print(
            f"[TrueSlide] Auto-calibrating physical PSF across {C} channels "
            f"(bounds=[{bounds[0]:.2f}, {bounds[1]:.2f}], grid={args.psf_spatial_grid}x{args.psf_spatial_grid})...",
            flush=True,
        )
        sigmas, psf_report = calibrate_slide_psf(
            pages,
            ch_names=names,
            scale=args.scale,
            sigma_bounds=(bounds[0], bounds[1]),
            snr_min=args.psf_snr_min,
            spatial_grid=args.psf_spatial_grid,
        )
        spatial_grids = psf_report.pop("spatial_sigma_grids_np", None)
        for nm, sig in zip(names, sigmas):
            d = psf_report["per_channel"][nm]
            w_txt = f" WARN={d['warnings']}" if d["warnings"] else ""
            print(
                f"  - {nm:14s}: sigma={sig:.3f} px (raw={d['sigma_raw']}, method={d['method']}, "
                f"SNR={d['snr']['snr_eff']:.1f}, aniso={d['anisotropy_ratio']:.2f}){w_txt}",
                flush=True,
            )
    elif args.sigmas:
        sigmas = _parse_float_list(args.sigmas)
        if len(sigmas) == 1:
            sigmas = sigmas * C
    else:
        sigmas = [0.76] * C

    def _prog(done, total, elapsed):
        if done == 1 or done % max(1, total // 10) == 0 or done == total:
            print(f"[TrueSlide] Tile {done}/{total} ({elapsed:.1f}s)", flush=True)

    print(f"[TrueSlide] Restoring {C} channels ({pages[0].shape[1]}x{pages[0].shape[0]}) at {args.scale}x ({args.dtype})...", flush=True)
    restored = restore_slide_rnd(
        pages,
        sigmas,
        scale=args.scale,
        tile_core=args.tile_size,
        margin=args.margin,
        n_outer=args.outer_iters,
        lam_rn_final=args.lam_rn,
        edge_boost=args.edge_boost,
        out_dtype=args.dtype,
        device=args.device,
        psf_sigma_grid=spatial_grids,
        progress_cb=_prog,
    )
    info = write_pyramidal_ome_tiff(
        args.output,
        restored,
        names,
        phys_um_px=args.pixel_size / float(args.scale),
        n_pyr_levels=args.pyramid_levels,
    )
    print(f"[TrueSlide] Wrote {args.output} ({info['size_mb']} MB, {info['n_pyramid_levels']} levels, MD5={info['md5']})")

    if args.audit_json:
        scale_div = 256.0 if (args.dtype == "uint16" and pages[0].dtype == np.uint8) else 1.0
        per_ch = {}
        for i in range(C):
            st, _ = audit_channel_restoration(pages[i], restored[i].astype(np.float32) / scale_div, scale=args.scale)
            per_ch[names[i]] = st
        cell_st = single_cell_fidelity_audit(
            pages,
            [r.astype(np.float32) / scale_div for r in restored],
            names,
            dapi_idx=0,
            scale=args.scale,
            phys_um_px=args.pixel_size,
        )
        extra = {"auto_psf_calibration": psf_report} if psf_report is not None else None
        build_evidence_bundle(
            args.audit_json, per_ch, single_cell_audit=cell_st, deliverables={"restored_ome_tiff": info}, extra=extra
        )
        print(f"[TrueSlide] Audit bundle written -> {args.audit_json}")


def cmd_verify(args):
    ch_idx = _parse_int_list(args.channels) if args.channels else None
    raw_pages, raw_names = _read_any_image_channels(args.raw, ch_idx)
    cand_pages, _ = _read_any_image_channels(args.candidate, ch_idx)
    C = len(raw_pages)

    if args.sigmas and args.sigmas.lower() != "auto":
        sig_list = _parse_float_list(args.sigmas)
        if len(sig_list) == 1:
            sig_list = sig_list * C
    else:
        sig_list = None

    scale_arg = None if (args.scale is None or str(args.scale).lower() == "auto") else int(args.scale)
    dapi_arg = None if args.dapi_idx < 0 else int(args.dapi_idx)

    print(f"[TrueSlide Verify] Auditing {C} channel(s): raw={args.raw} vs candidate={args.candidate}...", flush=True)
    report, _ = verify_slide_restoration(
        raw_pages,
        cand_pages,
        ch_names=raw_names,
        psf_sigmas=sig_list,
        dapi_idx=dapi_arg,
        scale=scale_arg,
        intensity_scale=args.intensity_scale,
        phys_um_px=args.pixel_size,
        device=args.device,
        out_json_path=args.out_json or None,
        out_heatmap_path=args.out_map or None,
    )
    verdict = report["overall_verdict"]
    sm = report["summary"]
    print(
        f"[TrueSlide Verify] OVERALL VERDICT: {verdict} "
        f"(PASS={sm['n_pass']}, WARN={sm['n_warn']}, FAIL={sm['n_fail']} | "
        f"Mean RSP={sm['mean_squirrel_rsp']:.5f}, Max Local Blob={sm['max_local_blob_rel_pct']:.1f}%, "
        f"Physics Lock={sm['mean_physics_lock']:.4f}, Nullspace Ratio={sm['mean_nullspace_ratio']:.4f})",
        flush=True,
    )
    for r in report["fail_reasons"]:
        print(f"  [FAIL] {r}", flush=True)
    for r in report["warn_reasons"]:
        print(f"  [WARN] {r}", flush=True)
    if args.out_json:
        print(f"[TrueSlide Verify] JSON report -> {args.out_json}", flush=True)
    if args.out_map:
        print(f"[TrueSlide Verify] Diagnostic heatmap -> {args.out_map}", flush=True)
    if args.strict_exit and verdict == "HALLUCINATION_FAIL":
        sys.exit(2)


def cmd_merge(args):
    ref_pages, ref_names = read_ome_channels(args.ref)
    mov_pages, mov_names = read_ome_channels(args.mov)
    ref_dapi = np.clip(ref_pages[args.ref_dapi], 0, 255).astype(np.uint8)
    mov_dapi = np.clip(mov_pages[args.mov_dapi], 0, 255).astype(np.uint8)
    H, W = ref_dapi.shape

    print("[TrueSlide] Stage 1: Estimating global rigid alignment via CLAHE ECC...", flush=True)
    warp_rigid, cc = estimate_global_rigid_dapi(ref_dapi, mov_dapi)
    mov_s1 = [
        cv2.warpAffine(p.astype(np.float32), warp_rigid, (W, H), flags=cv2.INTER_CUBIC + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        for p in mov_pages
    ]
    print(f"[TrueSlide] Stage 1 ECC={cc:.4f}. Stage 2: Fitting diffeomorphic TPS field...", flush=True)
    _, tps_out, reg_audit = fit_dapi_smooth_tps_field(ref_dapi, np.clip(mov_s1[args.mov_dapi], 0, 255).astype(np.uint8), phys_um_px=args.pixel_size)
    if tps_out is not None and reg_audit.get("diffeomorphic_pass", False):
        mov_aligned = [np.rint(apply_coarse_tps_warp(p, tps_out[0])).astype(ref_pages[0].dtype) for p in mov_s1]
    else:
        mov_aligned = [np.rint(p).astype(ref_pages[0].dtype) for p in mov_s1]

    merged_ch = list(ref_pages) + mov_aligned
    merged_names = list(ref_names) + [f"{n}_R2" for n in mov_names]
    info = write_pyramidal_ome_tiff(args.output, merged_ch, merged_names, phys_um_px=args.pixel_size)
    print(f"[TrueSlide] Merged {len(merged_ch)} channels -> {args.output} ({info['size_mb']} MB)")
    print(f"[TrueSlide] Registration Audit: {json.dumps(reg_audit, ensure_ascii=False)}")


def cmd_analyze(args):
    pages, _ = read_ome_channels(args.input, [args.dapi_idx, args.tumor_idx, args.immune_idx])
    summary, _ = analyze_tumor_immune_spatial(
        pages[0], pages[1], pages[2], phys_um_px=args.pixel_size, out_csv_path=args.out_csv
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="trueslide", description="TrueSlide: Zero-Hallucination mIF Restoration & Spatial Analysis Engine")
    sub = parser.add_subparsers(dest="command", required=True)

    p_res = sub.add_parser("restore", help="Joint multi-channel RND-PhyRestore v2.1 (2x/4x pyramidal OME-TIFF)")
    p_res.add_argument("-i", "--input", required=True, help="Input multi-channel TIFF / OME-TIFF")
    p_res.add_argument("-o", "--output", required=True, help="Output pyramidal OME-TIFF path")
    p_res.add_argument("--channels", default="", help="Comma-separated channel indices (default: all)")
    p_res.add_argument("--sigmas", default="0.76", help="PSF sigma(s) in native px (ignored when --auto-psf is set)")
    p_res.add_argument("--auto-psf", action="store_true", help="Zero-config automatic optical PSF calibration per channel")
    p_res.add_argument("--psf-bounds", default="0.55,1.15", help="Physical safety clamp [min,max] px for --auto-psf")
    p_res.add_argument("--psf-snr-min", type=float, default=8.0, help="Minimum SNR required before auto-PSF falls back safely")
    p_res.add_argument("--psf-spatial-grid", type=int, default=1, choices=[1, 2, 3], help="Spatial PSF calibration grid (1=global, 2/3=tile-varying)")
    p_res.add_argument("--scale", type=int, default=2, choices=[2, 4], help="Upscaling grid factor (2 or 4)")
    p_res.add_argument("--dtype", default="uint16", choices=["uint16", "uint8"], help="Output precision (uint16 HDR recommended)")
    p_res.add_argument("--pixel-size", type=float, default=0.5, help="Native physical pixel size in um/px")
    p_res.add_argument("--tile-size", type=int, default=768, help="Tile core size in native px")
    p_res.add_argument("--margin", type=int, default=40, help="Tile overlap safety margin in native px")
    p_res.add_argument("--outer-iters", type=int, default=6, help="Outer Range-Nullspace iterations")
    p_res.add_argument("--lam-rn", type=float, default=0.035, help="Final Range-Nullspace CG regularization")
    p_res.add_argument("--edge-boost", type=float, default=0.20, help="Null-space edge lift before final range lock")
    p_res.add_argument("--pyramid-levels", type=int, default=5, help="OME-TIFF pyramid resolution levels")
    p_res.add_argument("--device", default=None, help="Torch device ('cuda' or 'cpu'; auto-detected by default)")
    p_res.add_argument("--audit-json", default="", help="Optional path to save SQUIRREL + single-cell JSON audit bundle")
    p_res.set_defaults(func=cmd_restore)

    p_ver = sub.add_parser("verify", help="Independent physical anti-hallucination judge for ANY restored/AI image")
    p_ver.add_argument("--raw", required=True, help="Raw diffraction-limited microscope image (OME-TIFF/TIFF/PNG)")
    p_ver.add_argument("--candidate", required=True, help="Candidate restored or AI-upscaled image to verify")
    p_ver.add_argument("--channels", default="", help="Comma-separated channel indices to verify (default: all)")
    p_ver.add_argument("--sigmas", default="auto", help="PSF sigma(s) in native px or 'auto' for physical calibration")
    p_ver.add_argument("--scale", default="auto", help="Spatial scale factor ('auto', 1, 2, or 4)")
    p_ver.add_argument("--intensity-scale", type=float, default=None, help="Manual intensity divisor (default: auto uint8->uint16 = 256)")
    p_ver.add_argument("--dapi-idx", type=int, default=0, help="Nuclear channel index for single-cell audit (-1 to skip)")
    p_ver.add_argument("--pixel-size", type=float, default=0.5, help="Native physical pixel size in um/px")
    p_ver.add_argument("--device", default=None, help="Torch device ('cuda' or 'cpu')")
    p_ver.add_argument("--out-json", default="", help="Optional path to write verification report JSON")
    p_ver.add_argument("--out-map", default="", help="Optional path to save 4-panel physics lock & residual heatmap PNG")
    p_ver.add_argument("--strict-exit", action="store_true", help="Return exit code 2 if overall verdict is HALLUCINATION_FAIL")
    p_ver.set_defaults(func=cmd_verify)

    p_mrg = sub.add_parser("merge", help="Two-stage DAPI-anchored registration & merge of two mIF slides")
    p_mrg.add_argument("--ref", required=True, help="Reference round OME-TIFF")
    p_mrg.add_argument("--mov", required=True, help="Moving round OME-TIFF")
    p_mrg.add_argument("-o", "--output", required=True, help="Merged pyramidal OME-TIFF output")
    p_mrg.add_argument("--ref-dapi", type=int, default=0, help="DAPI channel index in reference slide")
    p_mrg.add_argument("--mov-dapi", type=int, default=0, help="DAPI channel index in moving slide")
    p_mrg.add_argument("--pixel-size", type=float, default=0.5, help="Physical pixel size in um/px")
    p_mrg.set_defaults(func=cmd_merge)

    p_an = sub.add_parser("analyze", help="Automated tumor-nest delineation + single-cell segmentation + immune spatial stats")
    p_an.add_argument("-i", "--input", required=True, help="Input multi-channel OME-TIFF")
    p_an.add_argument("--dapi-idx", type=int, default=0, help="DAPI nuclear channel index")
    p_an.add_argument("--tumor-idx", type=int, default=2, help="Tumor epithelial marker channel index")
    p_an.add_argument("--immune-idx", type=int, default=3, help="Immune marker channel index")
    p_an.add_argument("--pixel-size", type=float, default=0.25, help="Physical pixel size of input image in um/px")
    p_an.add_argument("--out-csv", default="", help="Optional path to export single-cell spatial table CSV")
    p_an.set_defaults(func=cmd_analyze)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
