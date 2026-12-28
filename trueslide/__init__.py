"""
TrueSlide: Physics-Constrained Restoration, DAPI Merge &
Spatial Analysis Engine for Multiplex Immunofluorescence (mIF) Whole-Slide Imaging.
"""

__version__ = "2.3.0"

from .inspection import inspect_slide
from .nuclei import segment_nuclei_px
from .photometry import photometric_resize
from .rnd_restore import (
    make_gaussian_psf,
    psf_to_otf,
    range_nullspace_project,
    gpu_nlm_joint,
    gpu_aniso_coherence,
    restore_tile_rnd,
    restore_slide_rnd,
    close_restoration_maps,
)
from .psf_calib import (
    estimate_channel_snr,
    calibrate_channel_psf,
    calibrate_slide_psf,
)
from .verify import (
    DEFAULT_VERIFY_THRESHOLDS,
    compute_nullspace_decomposition,
    verify_channel_restoration,
    verify_slide_restoration,
    render_verify_diagnostic_figure,
)
from .rl_baseline import restore_channel_rl_tv_hessian
from .preprocessing import (
    detect_scanner_tile_geometry,
    flatfield_correct_channel,
    anscombe_wavelet_denoise,
    lower_envelope_af_unmix,
)
from .registration import (
    align_rounds,
    prepare_dapi_preview,
    estimate_global_rigid_dapi,
    fit_dapi_smooth_tps_field,
    apply_coarse_tps_warp,
    run_registration_positive_control,
)
from .audit import (
    audit_channel_restoration,
    single_cell_fidelity_audit,
    build_evidence_bundle,
)
from .downstream import analyze_tumor_immune_spatial
from .io_ome import (
    rgba_to_ome_int32,
    write_pyramidal_ome_tiff,
    read_ome_channels,
    render_soft_composite,
    md5_file,
)

__all__ = [
    "__version__",
    "make_gaussian_psf",
    "psf_to_otf",
    "range_nullspace_project",
    "gpu_nlm_joint",
    "gpu_aniso_coherence",
    "restore_tile_rnd",
    "restore_slide_rnd",
    "close_restoration_maps",
    "inspect_slide",
    "segment_nuclei_px",
    "photometric_resize",
    "estimate_channel_snr",
    "calibrate_channel_psf",
    "calibrate_slide_psf",
    "DEFAULT_VERIFY_THRESHOLDS",
    "compute_nullspace_decomposition",
    "verify_channel_restoration",
    "verify_slide_restoration",
    "render_verify_diagnostic_figure",
    "restore_channel_rl_tv_hessian",
    "detect_scanner_tile_geometry",
    "flatfield_correct_channel",
    "anscombe_wavelet_denoise",
    "lower_envelope_af_unmix",
    "align_rounds",
    "prepare_dapi_preview",
    "estimate_global_rigid_dapi",
    "fit_dapi_smooth_tps_field",
    "apply_coarse_tps_warp",
    "run_registration_positive_control",
    "audit_channel_restoration",
    "single_cell_fidelity_audit",
    "build_evidence_bundle",
    "analyze_tumor_immune_spatial",
    "rgba_to_ome_int32",
    "write_pyramidal_ome_tiff",
    "read_ome_channels",
    "render_soft_composite",
    "md5_file",
]
