# TrueSlide 2.3.0

Physics-constrained restoration and quality checks for multiplex immunofluorescence images. [中文说明](README_CN.md) · [Release notes](CHANGELOG.md) · [Offline guide and downloads](https://github.com/benweilu316/TrueSlide/releases/tag/v2.3.0)

![Synthetic restoration, registration and segmentation](assets/trueslide_synthetic_showcase.png)

A and B show a matched crop with common display settings. C shows an independent registration control using the DAPI nuclear stain. D shows the synthetic field with nuclear boundaries in white and the tumor compartment boundary in cyan. A denser output grid cannot prove a gain in optical resolution. Use the unmodified acquisition for quantitative reference.

## Start with your image

Use a dedicated Python environment. Install an appropriate build of PyTorch first if you need GPU support. TrueSlide uses headless OpenCV. Avoid mixing OpenCV packages that share the cv2 namespace. From the source checkout run the following commands.

> ```bash
> python -m pip install .
> trueslide --version
> python -m unittest discover -s tests -v
> python examples/demo_synthetic_slide.py
> ```

The R plate renderer uses ggplot2, grid, jsonlite, png, ragg and systemfonts. Install Arial for the intended appearance. Use TRUESLIDE_RSCRIPT to select the executable and TRUESLIDE_PLOT_BACKEND=r to require themed rendering. With the default auto backend, missing R or missing packages produce a warning and a raw, unlabelled pixel preview. Use raster to request that preview. Reading and processing an image do not require R.

## Seven commands

> ```bash
> trueslide inspect -i raw.ome.tif --out-json metadata.json
> trueslide segment -i raw.ome.tif --dapi-idx 0 --diameter-px 12 -o nuclei.tif --out-csv nuclei.csv
> trueslide resize -i raw.ome.tif --scale 2 -o display.ome.tif
> trueslide restore -i raw.ome.tif -o restored.ome.tif --scale 2 --dtype uint16 --auto-psf --audit-json audit.json
> trueslide verify --raw raw.ome.tif --candidate restored.ome.tif --out-json verify.json --out-map verify.png --strict-exit
> trueslide merge --ref round1.ome.tif --mov round2.ome.tif --ref-dapi 0 --mov-dapi 0 -o merged.ome.tif --registration-json registration.json
> trueslide analyze -i raw.ome.tif --dapi-idx 0 --tumor-idx 2 --immune-idx 3 --out-csv cells.csv --out-json counts.json
> ```

* Segment labels nuclei from a single nuclear stain in pixel units. Supply a typical nuclear diameter on the input grid. The example value is illustrative. Labels start at 1, with 0 for background. Partial nuclei at the frame boundary are flagged in the optional CSV. This is separate from the physically calibrated compartment analysis.
* Resize is an explicit display control. It preserves each quantized input sample's block mean, without deconvolution. Conservation of intensity does not certify the pattern of subpixels.
* Inspect reads first-series metadata without decoding image planes. Array sizes exclude pyramid levels, scratch space, intermediate buffers and compression.
* Indices start at zero. Use --dapi-idx relative to the selected channels in restore and verify, or -1 to skip nuclear checks. For a subset such as 0,2, pass --channels 0,2 --candidate-channels 0,1 during verification. Use distinct channel names.
* Provide a single XY plane per channel. Select a Z/T plane and resample anisotropic images before processing. The CLI uses explicit --pixel-size (micrometres per pixel) first, then OME calibration. Without either, a warning accompanies assumed sizes of 0.25 for analyze or 0.5 otherwise. Check the calibration before interpreting any distance.
* Native uint16 stays in its original units. uint8 to uint16 uses ×256, the reverse divides by 256, rounds and clips. For other encodings use --intensity-scale in verify. Supply an existing --scratch-dir to place restoration output planes in temporary files. This can reduce peak memory at the cost of disk space and I/O. Inputs, audit and export still need memory.
* The default restoration width is 0.76 native pixels. Use --sigmas for measured widths or --auto-psf for image-based estimates. The optional --psf-policy accepts auto, strict or legacy. Strict requires agreement of both probes with high confidence and additional checks. Legacy reproduces the 2.2 estimator. Set --psf-fallback to a calibrated prior. Review the method and warnings per channel, especially for weak or blurred images. A spatial grid is optional.
* Registration fits a rigid transform on contrast-adjusted DAPI previews. The transformation is applied at original precision. The optional local warp is checked for area distortion. Review overlap, rigid fit and fallback status. A failed fit stops the merge.
* Analyze reports marker calls independently of region membership. --immune-threshold and --tumor-threshold set minimum mean signal in an outer ring around each nucleus. These cutoffs use input intensity units, not percentages. A tumor cutoff changes the marker call, not the region mask. In the absence of controls, percentile-based calls are exploratory. Nuclear centroids inside the mask have distance zero. Distances to an absent mask are missing.

## Reproduction limits

In [ten public human tonsil fields](https://doi.org/10.5281/zenodo.22107836), direct 2× automatic restoration triggered at least one verification failure in **every field**. Agreement with a simulated degradation target does not establish native-image fidelity. Use native images for quantitative analysis. [Benchmark details, software versions and adverse results](VALIDATION.md).

## Reading a verification

![Matched controls with two artificial signals](assets/trueslide_verify_showcase.png)

Circles mark detected discrepancies. Gray margins are excluded from residual scoring. Lock values measure consistency with a regularized forward model, not probabilities. For a long side above 1024 pixels, overlapping windows up to 512 native pixels per side cover the field. Scalar scores exclude a rim. The report records actual coverage, extrema and the displayed channel and window. The single-cell check separately samples a central square. Missing statistics are null.

At native sampling, the forward consistency check uses identity. For 2× and 4×, the verifier scales regularization relative to detector binning. If a high-frequency score crosses the failure limit but does not exceed the matched Lanczos control in any failing window, that metric produces a warning. Its observed score and control remain in the report. Other failures are unaffected.

PASS means the evaluated checks stayed within their limits. WARN requires review. HALLUCINATION_FAIL indicates a threshold failure and cannot establish intentional fabrication. With --strict-exit that verdict returns status 2. Use independent annotations and matched controls before interpreting real tissue. This is research software.

## Python

The public functions include inspect_slide, segment_nuclei_px, photometric_resize, read_ome_channels, calibrate_slide_psf, restore_slide_rnd, verify_slide_restoration, align_rounds, analyze_tumor_immune_spatial and write_pyramidal_ome_tiff. When using restore_slide_rnd with output_dir, release all views, call close_restoration_maps on the original output list and manage the files yourself. The CLI handles its own temporary files.
