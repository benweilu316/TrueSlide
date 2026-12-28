"""TrueSlide CLI for TIFF inspection, restoration, display resampling,
co-registration, nuclear labels, spatial analysis and consistency checks."""
import argparse
import json
import os
import sys
import tempfile
from contextlib import ExitStack

from .inspection import inspect_slide

import cv2
import numpy as np

from .audit import audit_channel_restoration, build_evidence_bundle, single_cell_fidelity_audit
from .downstream import analyze_tumor_immune_spatial
from .io_ome import read_ome_channels, write_pyramidal_ome_tiff
from .psf_calib import calibrate_slide_psf
from .registration import align_rounds
from .calibration import pixel_size
from .rnd_restore import restore_slide_rnd, close_restoration_maps
from .verify import verify_slide_restoration, _infer_intensity_scale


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
        arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2RGBA if arr.shape[2] == 4 else cv2.COLOR_BGR2RGB)
        C = arr.shape[2]
        pages = [np.ascontiguousarray(arr[..., i]) for i in range(C)]
        names = ["Red", "Green", "Blue", "Alpha"][:C]
    if ch_indices is not None:
        if not ch_indices or any(i < 0 or i >= len(pages) for i in ch_indices):
            raise ValueError("Expected valid nonnegative image channel indices")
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
    if not C or len(names) != len(set(names)):
        raise ValueError("Provide distinct input channels with unique names")
    psf_report = None
    spatial_grids = None

    if args.audit_json and not -1 <= args.dapi_idx < C:
        raise ValueError("--dapi-idx is relative to selected channels, or -1 to skip")
    if not args.auto_psf and (args.psf_policy != "auto" or args.psf_fallback != .76 or args.psf_spatial_grid != 1):
        raise ValueError("PSF policy, fallback and spatial grid require --auto-psf")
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
            fallback_policy=args.psf_policy,
            fallback_sigma=args.psf_fallback,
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
    with ExitStack() as cleanup:
        work_dir = None
        if args.scratch_dir:
            work_dir = cleanup.enter_context(tempfile.TemporaryDirectory(
                prefix="trueslide-", dir=args.scratch_dir))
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
            output_dir=work_dir,
        )
        cleanup.callback(close_restoration_maps, restored)
        info = write_pyramidal_ome_tiff(
            args.output,
            restored,
            names,
            phys_um_px=args.pixel_size / float(args.scale),
            n_pyr_levels=args.pyramid_levels,
        )
        print(f"[TrueSlide] Wrote {args.output} ({info['size_mb']} MB, {info['n_pyramid_levels']} levels, MD5={info['md5']})")

        if args.audit_json:
            scale_div = _infer_intensity_scale(pages[0], restored[0])
            per_ch = {}
            for i in range(C):
                st, _ = audit_channel_restoration(pages[i], restored[i].astype(np.float32) / scale_div, scale=args.scale)
                per_ch[names[i]] = st
            if args.dapi_idx < 0:
                cell_st = {"skipped": True, "reason": "disabled"}
            else:
                cell_st = single_cell_fidelity_audit(
                    pages, restored, names, dapi_idx=args.dapi_idx, scale=args.scale,
                    phys_um_px=args.pixel_size, intensity_divisor=scale_div)
                cell_st["nuclear_channel"] = names[args.dapi_idx]
            extra = {"output_storage": "disk" if work_dir else "ram",
                     "input_um_per_px": args.pixel_size, "calibration_source": args.calibration_source,
                     "intensity_scale_divisor": scale_div, "psf_sigmas": sigmas}
            if psf_report is not None:
                extra["auto_psf_calibration"] = psf_report
            build_evidence_bundle(
                args.audit_json, per_ch, single_cell_audit=cell_st, deliverables={"restored_ome_tiff": info}, extra=extra
            )
            print(f"[TrueSlide] Audit bundle written -> {args.audit_json}")


def cmd_verify(args):
    ch_idx = _parse_int_list(args.channels) if args.channels else None
    raw_pages, raw_names = _read_any_image_channels(args.raw, ch_idx)
    candidate_idx = _parse_int_list(args.candidate_channels) if args.candidate_channels else ch_idx
    cand_pages, cand_names = _read_any_image_channels(args.candidate, candidate_idx)
    for raw_name, cand_name in zip(raw_names, cand_names):
        if raw_name != cand_name and not any(n.startswith("Channel_") for n in [raw_name,cand_name]):
            raise ValueError("Named channels do not match. Check --channels and --candidate-channels.")
    C = len(raw_pages)

    if args.sigmas and args.sigmas.lower() != "auto":
        sig_list = _parse_float_list(args.sigmas)
        if len(sig_list) == 1:
            sig_list = sig_list * C
    else:
        sig_list = None

    scale_arg = None if (args.scale is None or str(args.scale).lower() == "auto") else int(args.scale)
    if args.dapi_idx < -1:
        raise ValueError("Invalid DAPI index")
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
        calibration_source=args.calibration_source,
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
    mov_aligned, reg_audit = align_rounds(
        ref_pages, mov_pages, args.ref_dapi, args.mov_dapi, args.pixel_size)
    reg_audit["calibration_source"] = args.calibration_source
    merged_ch = list(ref_pages) + mov_aligned
    merged_names = list(ref_names) + [f"{n}_R2" for n in mov_names]
    info = write_pyramidal_ome_tiff(args.output, merged_ch, merged_names, phys_um_px=args.pixel_size)
    print(f"[TrueSlide] Merged {len(merged_ch)} channels -> {args.output} ({info['size_mb']} MB)")
    if args.registration_json:
        _write_json(args.registration_json,reg_audit)
    print(f"[TrueSlide] Registration Audit: {json.dumps(reg_audit, ensure_ascii=False)}")


def _write_json(path, data):
    with open(path,"w",encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)


def cmd_inspect(args):
    info = inspect_slide(args.input, scale=args.scale, out_dtype=args.dtype,
                         ch_indices=_parse_int_list(args.channels) if args.channels else None)
    if args.out_json:
        _write_json(args.out_json,info)
    print(json.dumps(info,ensure_ascii=False,indent=2,allow_nan=False))


def cmd_resize(args):
    """Preserve the mean intensity of the quantized source sample in each display block."""
    from .photometry import photometric_resize
    indices = _parse_int_list(args.channels) if args.channels else None
    images, names = read_ome_channels(args.input, indices)
    output = [photometric_resize(p, args.scale, args.dtype) for p in images]
    report = write_pyramidal_ome_tiff(args.output,output,names,args.pixel_size/args.scale)
    report.update(method="limited_linear_display",scale=args.scale,calibration_source=args.calibration_source)
    print(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))


def cmd_segment(args):
    """Write instance IDs and centroid positions in pixel units only."""
    import csv
    import tifffile
    from scipy.ndimage import find_objects
    from .nuclei import segment_nuclei_px
    pages, names = read_ome_channels(args.input, [args.dapi_idx])
    ids = segment_nuclei_px(pages[0], args.diameter_px)
    tifffile.imwrite(args.output, ids.astype(np.uint32), photometric="minisblack",
                     metadata={"axes":"YX"}, compression="zlib")
    if args.out_csv:
        h, w = ids.shape
        with open(args.out_csv, "w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["nucleus_id","centroid_x_px","centroid_y_px","area_px","touches_border"])
            for k, box in enumerate(find_objects(ids),1):
                if box is None:
                    continue
                rows,cols = np.nonzero(ids[box] == k)
                edge = box[0].start == 0 or box[0].stop == h or box[1].start == 0 or box[1].stop == w
                writer.writerow([k, round(box[1].start+cols.mean(),3),
                                 round(box[0].start+rows.mean(),3), len(rows), edge])
    print(json.dumps(dict(channel=names[0],nuclei=int(ids.max()),diameter_px=args.diameter_px,
                          units="pixels",background_id=0),ensure_ascii=False))


def cmd_analyze(args):
    if len({args.dapi_idx,args.tumor_idx,args.immune_idx}) < 3:
        raise ValueError("Use distinct DAPI, tumor and immune channel indices")
    pages, names = read_ome_channels(args.input, [args.dapi_idx, args.tumor_idx, args.immune_idx])
    summary, _ = analyze_tumor_immune_spatial(
        pages[0], pages[1], pages[2], phys_um_px=args.pixel_size, out_csv_path=args.out_csv or None,
        immune_threshold=args.immune_threshold, tumor_threshold=args.tumor_threshold
    )
    summary["calibration_source"] = args.calibration_source
    summary["channels"] = dict(zip(["nucleus","tumor","immune"],names))
    if args.out_json:
        _write_json(args.out_json,summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="trueslide", description="TrueSlide: Physics-constrained mIF restoration & Spatial Analysis Engine")
    from . import __version__
    parser.add_argument("--version", action="version", version=f"TrueSlide {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("inspect", help="Inspect TIFF metadata and estimate raw array sizes without decoding pixels")
    p_info.add_argument("-i","--input",required=True)
    p_info.add_argument("--channels",default="")
    p_info.add_argument("--dtype",choices=["uint16","uint8"],default="uint16")
    p_info.add_argument("--scale",type=int,choices=[2,4],default=2)
    p_info.add_argument("--out-json",default="")
    p_info.set_defaults(func=cmd_inspect)

    p_display = sub.add_parser("resize", help="Mean-preserving display resampling without deconvolution")
    p_display.add_argument("-i","--input",required=True)
    p_display.add_argument("-o","--output",required=True)
    p_display.add_argument("--pixel-size",type=float)
    p_display.add_argument("--scale",type=int,choices=[2,4],default=2)
    p_display.add_argument("--dtype",choices=["uint16","uint8"],default="uint16")
    p_display.add_argument("--channels",default="")
    p_display.set_defaults(func=cmd_resize)

    p_seg = sub.add_parser("segment", help="Nuclei in pixel units, no physical calibration required")
    p_seg.add_argument("-i","--input",required=True)
    p_seg.add_argument("-o","--output",required=True,help="TIFF of integer labels (background 0)")
    p_seg.add_argument("--dapi-idx",type=int,default=0)
    p_seg.add_argument("--diameter-px",required=True,type=float,help="Estimated nucleus diameter in input pixels")
    p_seg.add_argument("--out-csv",default="")
    p_seg.set_defaults(func=cmd_segment)

    p_res = sub.add_parser("restore", help="Joint multi-channel RND-PhyRestore v2.3 (2x/4x pyramidal OME-TIFF)")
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
    p_res.add_argument("--pixel-size", type=float, default=None, help="Native physical pixel size in um/px")
    p_res.add_argument("--tile-size", type=int, default=768, help="Tile core size in native px")
    p_res.add_argument("--margin", type=int, default=40, help="Tile overlap safety margin in native px")
    p_res.add_argument("--outer-iters", type=int, default=6, help="Outer Range-Nullspace iterations")
    p_res.add_argument("--lam-rn", type=float, default=0.035, help="Final Range-Nullspace CG regularization")
    p_res.add_argument("--edge-boost", type=float, default=0.20, help="Null-space edge lift before final range lock")
    p_res.add_argument("--pyramid-levels", type=int, default=5, help="OME-TIFF pyramid resolution levels")
    p_res.add_argument("--device", default=None, help="Torch device ('cuda' or 'cpu'; auto-detected by default)")
    p_res.add_argument("--audit-json", default="", help="Optional path to save SQUIRREL + single-cell JSON audit bundle")
    p_res.add_argument("--scratch-dir", help="Existing directory for temporary output planes")
    p_res.add_argument("--psf-policy", choices=["auto","strict","legacy"], default="auto",
                       help="Automatic calibration policy, legacy uses the 2.2 estimator")
    p_res.add_argument("--psf-fallback", type=float, default=.76, help="Fallback sigma in native pixels")
    p_res.add_argument("--dapi-idx", type=int, default=0, help="Nuclear channel after selection, -1 disables cell audit")
    p_res.set_defaults(func=cmd_restore)

    p_ver = sub.add_parser("verify", help="Measure consistency of matched raw and restored images")
    p_ver.add_argument("--raw", required=True, help="Raw diffraction-limited microscope image (OME-TIFF/TIFF/PNG)")
    p_ver.add_argument("--candidate", required=True, help="Candidate restored or AI-upscaled image to verify")
    p_ver.add_argument("--channels", default="", help="Comma-separated channel indices to verify (default: all)")
    p_ver.add_argument("--candidate-channels", default="", help="Candidate channel indices in raw selection order")
    p_ver.add_argument("--sigmas", default="auto", help="PSF sigma(s) in native px or 'auto' for physical calibration")
    p_ver.add_argument("--scale", default="auto", help="Spatial scale factor ('auto', 1, 2, or 4)")
    p_ver.add_argument("--intensity-scale", type=float, default=None, help="Manual intensity divisor (default: auto uint8->uint16 = 256)")
    p_ver.add_argument("--dapi-idx", type=int, default=0, help="Nuclear channel index for single-cell audit (-1 to skip)")
    p_ver.add_argument("--pixel-size", type=float, default=None, help="Native physical pixel size in um/px")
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
    p_mrg.add_argument("--pixel-size", type=float, default=None, help="Physical pixel size in um/px")
    p_mrg.add_argument("--registration-json", default="", help="Save the transform summary and quality checks")
    p_mrg.set_defaults(func=cmd_merge)

    p_an = sub.add_parser("analyze", help="Automated tumor-nest delineation + single-cell segmentation + immune spatial stats")
    p_an.add_argument("-i", "--input", required=True, help="Input multi-channel OME-TIFF")
    p_an.add_argument("--dapi-idx", type=int, default=0, help="DAPI nuclear channel index")
    p_an.add_argument("--tumor-idx", type=int, default=2, help="Tumor epithelial marker channel index")
    p_an.add_argument("--immune-idx", type=int, default=3, help="Immune marker channel index")
    p_an.add_argument("--pixel-size", type=float, default=None, help="Physical pixel size of input image in um/px")
    p_an.add_argument("--out-csv", default="", help="Optional path to export single-cell spatial table CSV")
    p_an.add_argument("--out-json", default="", help="Save the spatial summary")
    p_an.add_argument("--immune-threshold", type=float, help="Absolute cutoff in input intensity units")
    p_an.add_argument("--tumor-threshold", type=float, help="Absolute cutoff in input intensity units")
    p_an.set_defaults(func=cmd_analyze)

    args = parser.parse_args(argv)
    inputs = [getattr(args, k, None) for k in ("input", "ref", "mov", "raw", "candidate")]
    outputs = [getattr(args, k, None) for k in ("output", "audit_json", "out_json", "out_map", "out_csv", "registration_json")]
    used = [os.path.realpath(p) for p in inputs if p]
    for dest in filter(None, outputs):
        norm = os.path.realpath(dest)
        if norm in used or (os.path.exists(norm) and any(os.path.exists(p) and os.path.samefile(p,norm) for p in used)):
            parser.error("Input and output paths must be distinct")
        used.append(norm)
    for dest in filter(None, outputs):
        if not os.path.isdir(os.path.dirname(os.path.abspath(dest))) or os.path.isdir(dest):
            parser.error("Each output needs a file name in an existing directory")
    try:
        if args.command not in ("inspect","segment"):
            args.pixel_size, args.calibration_source = pixel_size(args)
            if not np.isfinite(args.pixel_size) or args.pixel_size <= 0:
                parser.error("--pixel-size must be finite and positive")
        args.func(args)
    except (ValueError,OSError) as error:
        if argv is not None:
            raise
        parser.exit(1, f"trueslide {args.command}: {error}\n")


if __name__ == "__main__":
    main()
