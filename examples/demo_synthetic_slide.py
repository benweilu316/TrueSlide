"""Generate the synthetic 2× restoration, registration and matched verification examples."""
import math
import os
import sys

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.segmentation import find_boundaries

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from trueslide import (
    analyze_tumor_immune_spatial, calibrate_slide_psf, render_soft_composite,
    run_registration_positive_control, verify_channel_restoration,
)


def make_synthetic_mif_phantom(hr_size: int = 512, seed: int = 2026):
    """Create a realistic high-res ground-truth 4-ch mIF tissue phantom & blurred 1x observation."""
    rng = np.random.default_rng(seed)
    H, W = hr_size, hr_size
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    # Bilobed organic tumor nest mask
    n1 = ((xx - 0.36 * W) / (0.24 * W)) ** 2 + ((yy - 0.44 * H) / (0.28 * H)) ** 2
    n2 = ((xx - 0.65 * W) / (0.20 * W)) ** 2 + ((yy - 0.62 * H) / (0.22 * H)) ** 2
    wobble = 0.14 * np.sin(xx * 0.045) * np.cos(yy * 0.045)
    tumor_gt = (np.minimum(n1, n2) + wobble) < 1.0

    dapi_gt = np.zeros((H, W), dtype=np.float32)
    mem_gt = np.zeros((H, W), dtype=np.float32)
    tum_gt = np.zeros((H, W), dtype=np.float32)
    imm_gt = np.zeros((H, W), dtype=np.float32)

    # Populate ~180 solid nuclei with subtle chromatin texture (no overlapping centers)
    centers = []
    for _ in range(900):
        if len(centers) >= 180:
            break
        cy = float(rng.uniform(22, H - 22))
        cx = float(rng.uniform(22, W - 22))
        if all((cy - y0) ** 2 + (cx - x0) ** 2 >= 21.0 ** 2 for y0, x0 in centers):
            centers.append((cy, cx))

    for cy, cx in centers:
        rx = float(rng.uniform(7.0, 10.5))
        ry = float(rng.uniform(6.0, 9.5))
        ang = float(rng.uniform(0, math.pi))
        y0, y1 = max(0, int(cy - 18)), min(H, int(cy + 19))
        x0, x1 = max(0, int(cx - 18)), min(W, int(cx + 19))
        dy = yy[y0:y1, x0:x1] - cy
        dx = xx[y0:y1, x0:x1] - cx
        u = dx * math.cos(ang) + dy * math.sin(ang)
        v = -dx * math.sin(ang) + dy * math.cos(ang)
        r2 = (u / rx) ** 2 + (v / ry) ** 2

        nuc_amp = float(rng.uniform(90, 235))
        nuc = nuc_amp * np.clip(1.0 - 0.72 * r2, 0.0, 1.0) * (r2 < 1.0)
        for _ in range(2):
            nx = cx + rng.uniform(-rx * 0.4, rx * 0.4)
            ny = cy + rng.uniform(-ry * 0.4, ry * 0.4)
            nuc += 45.0 * np.exp(-((xx[y0:y1, x0:x1] - nx) ** 2 + (yy[y0:y1, x0:x1] - ny) ** 2) / 4.5) * (r2 < 0.85)
        dapi_gt[y0:y1, x0:x1] = np.maximum(dapi_gt[y0:y1, x0:x1], nuc)

        in_t = bool(tumor_gt[int(cy), int(cx)])
        ring = np.exp(-((np.sqrt(np.maximum(r2, 1e-4)) - 1.18) ** 2) / 0.06)
        if in_t:
            tum_gt[y0:y1, x0:x1] = np.maximum(tum_gt[y0:y1, x0:x1], float(rng.uniform(140, 220)) * ring)
            mem_gt[y0:y1, x0:x1] = np.maximum(mem_gt[y0:y1, x0:x1], float(rng.uniform(95, 165)) * ring)
        else:
            if rng.random() < 0.24:
                imm_gt[y0:y1, x0:x1] = np.maximum(imm_gt[y0:y1, x0:x1], float(rng.uniform(170, 235)) * ring)
            else:
                mem_gt[y0:y1, x0:x1] = np.maximum(mem_gt[y0:y1, x0:x1], float(rng.uniform(35, 80)) * ring)

    tum_gt = np.clip(tum_gt + gaussian_filter(tumor_gt.astype(np.float32) * 58.0, 3.5), 0, 255)
    gt_list = [np.clip(c, 0, 255).astype(np.float32) for c in [dapi_gt, mem_gt, tum_gt, imm_gt]]

    sigmas_lr = [0.74, 0.80, 0.85, 0.78]
    lr_list = []
    for ch, sig in zip(gt_list, sigmas_lr):
        bl = gaussian_filter(ch, sigma=2.0 * sig)
        binned = 0.25 * (bl[0::2, 0::2] + bl[0::2, 1::2] + bl[1::2, 0::2] + bl[1::2, 1::2])
        noisy = rng.poisson(np.maximum(binned + 6.0, 0.5) * 2.0) / 2.0
        lr_list.append(np.rint(np.clip(noisy, 0, 255)).astype(np.uint8))

    return gt_list, lr_list, sigmas_lr


def main():
    from trueslide import restore_slide_rnd
    from trueslide.figures import _panel, diagnostic_panels, draw_panels

    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets")
    os.makedirs(out_dir, exist_ok=True)
    _, lr, _ = make_synthetic_mif_phantom(hr_size=512, seed=2026)
    names = ["DAPI", "Membrane", "Tumor", "Immune"]
    sigmas, diag = calibrate_slide_psf(lr, ch_names=names, scale=2)
    for name,sigma in zip(names,sigmas):
        print(name, sigma, diag["per_channel"][name]["method"])
    restored = restore_slide_rnd(lr, sigmas, scale=2, out_dtype="uint16")
    hr = [p.astype(np.float32)/256 for p in restored]
    reg = run_registration_positive_control(lr[0], rot_deg=2.2, shift_xy=(12.,-9.),wave_amp=3.5)
    stats, seg = analyze_tumor_immune_spatial(hr[0],hr[2],hr[3],phys_um_px=.25)
    print("Spatial summary",stats)
    print("Registration",reg["tps_status"],reg["residual_tre_median_px"])
    a = np.repeat(np.repeat(render_soft_composite(lr,lr),2,axis=0),2,axis=1)
    b = render_soft_composite(hr,lr)
    d = b.copy()
    d[find_boundaries(seg["nuc_labels"],mode="inner")] = 245
    d[seg["tumor_border"]] = [0,235,255]
    aligned = reg["mov_aligned"]
    c = np.stack([aligned,lr[0],aligned],axis=-1)
    tre = reg["residual_tre_median_px"]
    offset = f"Median error = {tre:.2f} px" if tre is not None else "Error not evaluable"
    panels = [
        _panel(a[96:352,96:352],"Raw image","0.50 µm per pixel",pixel_size=.25),
        _panel(b[96:352,96:352],"Restored image","0.25 µm per pixel",pixel_size=.25),
        _panel(c,"DAPI registration",offset,pixel_size=.5),
        _panel(d,"Segmentation",f"{stats['total_cells_segmented']} nuclei",pixel_size=.25),
    ]
    backend = draw_panels([panels],os.path.join(out_dir,"trueslide_synthetic_showcase.png"))
    print("Renderer",backend)
    edited = hr[0].copy()
    yy, xx = np.indices(edited.shape,dtype=np.float32)
    for fy, fx in [(105,118),(395,412)]:
        r2 = ((yy-fy)**2+(xx-fx)**2)/(10.5**2)
        edited = np.clip(edited+155*np.exp(-1.4*r2)*(r2<2.2),0,255)
    rows = []
    for i,image in enumerate((hr[0],edited)):
        m, maps = verify_channel_restoration(lr[0], image, scale=2)
        print("Control",i,m["verdict"],m["squirrel_rsp"],m["n_anomaly_blobs"])
        panels = diagnostic_panels(lr[0],image,m,maps,.5,mark=True)[:3]
        title = "Restored" if i==0 else "Two added spots"
        verdict = {"HALLUCINATION_FAIL":"Fail","PASS":"Pass","WARN":"Warn"}[m["verdict"]]
        panels[0]["title"] = f"{title}  /  {verdict}"
        rows.append(panels)
    draw_panels(rows,os.path.join(out_dir,"trueslide_verify_showcase.png"))


if __name__ == "__main__":
    main()
