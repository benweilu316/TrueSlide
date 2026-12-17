"""
Command-Line Interface for TrueSlide:
  - trueslide restore : Joint multi-channel RND-PhyRestore v2.0 (2x or 4x, 16-bit/8-bit OME-TIFF)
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
from .registration import apply_coarse_tps_warp, estimate_global_rigid_dapi, fit_dapi_smooth_tps_field
from .rnd_restore import restore_slide_rnd


def _parse_int_list(s: str):
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def _parse_float_list(s: str):
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def cmd_restore(args):
    ch_idx = _parse_int_list(args.channels) if args.channels else None
    pages, names = read_ome_channels(args.input, ch_idx)
    C = len(pages)
    if args.sigmas:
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
        build_evidence_bundle(args.audit_json, per_ch, single_cell_audit=cell_st, deliverables={"restored_ome_tiff": info})
        print(f"[TrueSlide] Audit bundle written -> {args.audit_json}")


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

    p_res = sub.add_parser("restore", help="Joint multi-channel RND-PhyRestore v2.0 (2x/4x pyramidal OME-TIFF)")
    p_res.add_argument("-i", "--input", required=True, help="Input multi-channel TIFF / OME-TIFF")
    p_res.add_argument("-o", "--output", required=True, help="Output pyramidal OME-TIFF path")
    p_res.add_argument("--channels", default="", help="Comma-separated channel indices (default: all)")
    p_res.add_argument("--sigmas", default="0.76", help="PSF sigma(s) in native px (single value or comma-separated)")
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
