"""Compact microscopy plates. R styles microscopy images with aligned diagnostic windows."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import warnings

import cv2
import numpy as np


def _paint(x, palette, lo, hi):
    values = np.clip((x.astype(np.float32) - lo) / (hi - lo), 0, 1)
    anchors = np.asarray([list(bytes.fromhex(c.lstrip("#"))) for c in palette])
    knots = np.linspace(0,1,len(anchors))
    table = np.stack([np.interp(np.linspace(0,1,256), knots, channel)
                      for channel in anchors.T], axis=-1).round().astype(np.uint8)
    rgb = table[np.rint(np.nan_to_num(values)*255).astype(np.uint8)]
    rgb[~np.isfinite(x)] = [225, 225, 225]
    return rgb


def _panel(rgb, title, label, legend=None, rings=(), pixel_size=None):
    bar = None
    if pixel_size:
        limit = 0.22 * rgb.shape[1] * pixel_size
        size = 10 ** np.floor(np.log10(limit))
        size *= 5 if 5*size <= limit else 2 if 2*size <= limit else 1
        bar = dict(width=float(size / pixel_size / rgb.shape[1]), text=f"{size:g} µm")
    return dict(rgb=rgb, title=title, label=label, legend=legend, bar=bar, rings=list(rings))


def diagnostic_panels(raw, restored, metrics, maps, pixel_size=None, mark=False, intensity_divisor=1.0):
    x, y, w, h = metrics["nullspace_eval_roi"]
    s = metrics["spatial_scale"]
    candidate = restored[s*y:s*(y+h), s*x:s*(x+w)]
    if intensity_divisor != 1.0:
        candidate = candidate.astype(np.float32) / intensity_divisor
    z_full = maps["local_blob_zmap_lr"]
    pad = metrics.get("residual_border_lr", (raw.shape[0] - z_full.shape[0]) // 2)
    z = np.full((h,w), np.nan, np.float32)
    left, top = max(x,pad), max(y,pad)
    right, bottom = min(x+w,pad+z_full.shape[1]), min(y+h,pad+z_full.shape[0])
    if right > left and bottom > top:
        z[top-y:bottom-y,left-x:right-x] = z_full[top-pad:bottom-pad,left-pad:right-pad]
    lock = maps["physics_lock_map_hr"]
    null = maps["nullspace_uncertainty_map_hr"]
    # Use a shared scale for comparable panels, and explicitly show clipped limits.
    zpal = ["#285170","#82ACC6","#FCFCFC","#DCA0AA","#772D46"]
    lpal = ["#FAF7F2","#A3C7BF","#245751"]
    npal = ["#FFFFFF","#DFB6BB","#713E50"]
    vmax = max(float(np.percentile(raw[y:y+h,x:x+w],99.8)),1.)
    signal = _paint(candidate, ["#000000","#3D296A","#BA4270","#FD9959","#FFF6C3"],0,vmax)
    rings = []
    if mark:
        for a in metrics["top_anomalies"][:2]:
            cx, cy = a["x_lr"] - x + .5, a["y_lr"] - y + .5
            if 0 <= cx < w and 0 <= cy < h:
                rings.append([float(cx/w), float(cy/h), float(10/w)])
    return [
        _panel(signal,"Candidate",f"RSP = {metrics['squirrel_rsp']:.4f}",rings=rings,
               pixel_size=pixel_size / s if pixel_size else None),
        _panel(_paint(z,zpal,-8,8),"Residual (Z)",str(metrics["n_anomaly_blobs"])+(" hotspot" if metrics["n_anomaly_blobs"] == 1 else " hotspots"),
               (zpal,["-8","0","8"]),rings=rings),
        _panel(_paint(lock,lpal,.5,1),"Physics lock",f"Mean = {metrics['physics_lock_mean']:.3f}",
               (lpal,["0.5","0.75","1"])),
        _panel(_paint(null,npal,0,.2),"Null-space amplitude",f"P99 = {metrics['nullspace_p99_rel']:.3f}",
               (npal,["0","0.1","0.2"])),
    ]


def draw_panels(rows, destination, heading=""):
    """Render at fixed physical type size. No modification of input arrays."""
    backend = os.getenv("TRUESLIDE_PLOT_BACKEND", "auto").lower()
    if backend not in {"auto","r","raster"}:
        raise ValueError("TRUESLIDE_PLOT_BACKEND must be auto, r or raster")
    dest = Path(destination).resolve()
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.suffix.lower() != ".png":
        raise ValueError("Diagnostic figure output needs a .png extension")
    engine = os.getenv("TRUESLIDE_RSCRIPT") or shutil.which("Rscript")
    if backend == "r" and not engine:
        raise RuntimeError("Set TRUESLIDE_RSCRIPT to the path to Rscript")
    with tempfile.TemporaryDirectory(dir=dest.parent) as td:
        tmp = Path(td)
        target = tmp / "image.png"
        if engine and backend != "raster":
            meta = []
            for row in rows:
                line = []
                for p in row:
                    q = {k:v for k,v in p.items() if k != "rgb"}
                    name = f"panel_{len(meta)}_{len(line)}.png"
                    q["file"] = name
                    ok, buf = cv2.imencode(".png",cv2.cvtColor(p["rgb"],cv2.COLOR_RGB2BGR))
                    if not ok:
                        raise OSError("Could not encode display raster")
                    (tmp / name).write_bytes(buf.tobytes())
                    line.append(q)
                meta.append(line)
            (tmp/"plate.json").write_text(json.dumps(dict(rows=meta,heading=heading),
                                                     allow_nan=False),encoding="utf-8")
            run = subprocess.run([engine,"--vanilla",str(Path(__file__).resolve().with_name("plate.R"))],
                                 cwd=tmp,capture_output=True,text=True,errors="replace")
            if run.returncode == 0 and target.is_file():
                os.replace(target,dest)
                return "r"
            if backend == "r" or run.returncode != 42:
                raise RuntimeError(f"R rendering failed: {run.stderr[-1200:]}")
        warnings.warn("Using unlabelled diagnostic pixels only. Set TRUESLIDE_RSCRIPT for the themed plate.",RuntimeWarning)
        # Portable raw preview for environments without an R installation.
        raw_rows = []
        for row in rows:
            height, width = row[0]["rgb"].shape[:2]
            raw_rows.append(np.concatenate([cv2.resize(p["rgb"], (width,height),
                                              interpolation=cv2.INTER_NEAREST) for p in row],axis=1))
        ok, data = cv2.imencode(".png",cv2.cvtColor(np.concatenate(raw_rows),cv2.COLOR_RGB2BGR))
        if not ok:
            raise OSError("Raw diagnostic image encoding failed")
        target.write_bytes(data.tobytes())
        os.replace(target,dest)
        return "raster"
