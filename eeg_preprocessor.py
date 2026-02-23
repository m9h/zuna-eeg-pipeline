"""
eeg_preprocessor.py — ds000117 EEG preprocessing handoff for Zuna MAE.

Pipeline stages
---------------
1. Modality filtering    – pick EEG channels only, drop all MEG (grad+mag),
                           STIM, and MISC channels.
2. Segregation           – split scalp EEG (EEG001-EEG060, EEG064-EEG074)
                           from the three physiological channels that were
                           recorded as EEG in this dataset:
                               EEG061 = HEOG (horizontal EOG)
                               EEG062 = VEOG (vertical EOG)
                               EEG063 = ECG
                           Physiological channels bypass Zuna's 3-D bounding
                           box calculation but are returned as auxiliary
                           reference tokens.
3. PSD / 1-f check       – HAPPI-style spectral quality flag: each scalp
                           channel's PSD is fitted to a 1/f line in log-log
                           space; channels whose residual z-score exceeds
                           `psd_z_thresh` are flagged.
4. RANSAC                – PyPREP NoisyChannels.find_bad_by_ransac() flags
                           sensors that have poor spatial correlation with
                           spherical-spline predictions from their neighbors.
5. MAE handoff           – bad channels are zeroed in the encoder_input
                           tensor; a binary target_mask tensor tells Zuna
                           exactly which rows to impute.
"""

from __future__ import annotations

import logging
import numpy as np
import mne
import torch
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)

# ds000117-specific: these three channels are typed 'eeg' by MNE but are
# physiological signals confirmed in sub-01_ses-meg_task-facerecognition_channels.tsv
PHYSIO_CHANNELS: Tuple[str, ...] = ("EEG061", "EEG062", "EEG063")


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class PreprocessResult:
    """All outputs from the preprocessing pipeline."""
    raw_scalp: mne.io.Raw
    """Scalp EEG only (bad channels zeroed in data; listed in raw.info['bads'])."""
    raw_physio: Optional[mne.io.Raw]
    """EEG061/062/063 retained as auxiliary reference tokens; None if absent."""
    bad_channels: List[str]
    """Union of PSD-flagged and RANSAC-flagged channel names."""
    bad_by_psd: List[str]
    """Channels flagged by the 1/f spectral deviation check."""
    bad_by_ransac: List[str]
    """Channels flagged by PyPREP RANSAC spatial coherence check."""
    encoder_input: torch.Tensor
    """float32 tensor [n_scalp_channels, n_times]; bad channel rows are zeros."""
    target_mask: torch.Tensor
    """bool tensor [n_scalp_channels]; True = channel needs MAE imputation."""
    channel_names: List[str]
    """Ordered channel names corresponding to encoder_input / target_mask rows."""


# ---------------------------------------------------------------------------
# Stage 1 + 2: Modality filtering and physiological channel segregation
# ---------------------------------------------------------------------------

def _filter_and_segregate(raw: mne.io.Raw) -> Tuple[mne.io.Raw, Optional[mne.io.Raw]]:
    """
    Drop all MEG (grad + mag), STIM, and MISC channels.  Then split the
    remaining EEG channels into scalp EEG and physiological channels.

    Returns
    -------
    raw_scalp : mne.io.Raw
        Scalp EEG channels (all EEG except PHYSIO_CHANNELS), data loaded.
    raw_physio : mne.io.Raw or None
        Physiological channels (EEG061/062/063).  None if none are present.
    """
    # Keep only EEG channels (this drops grad, mag, stim, misc in one call)
    all_eeg = raw.copy().pick_types(
        meg=False, eeg=True, stim=False, misc=False, verbose=False
    )
    all_eeg.load_data()

    physio_present = [ch for ch in PHYSIO_CHANNELS if ch in all_eeg.ch_names]
    scalp_names = [ch for ch in all_eeg.ch_names if ch not in physio_present]

    raw_scalp = all_eeg.copy().pick_channels(scalp_names, ordered=True)
    raw_physio = (
        all_eeg.copy().pick_channels(physio_present)
        if physio_present
        else None
    )
    return raw_scalp, raw_physio


# ---------------------------------------------------------------------------
# Stage 2b: Drop EEG channels with no valid 3-D electrode position
# ---------------------------------------------------------------------------

def _drop_missing_positions(raw_scalp: mne.io.Raw) -> List[str]:
    """
    Identify and drop any EEG channel whose 3-D electrode position (loc[:3])
    is entirely zeros or contains any NaN values.

    PyPREP's ``find_bad_by_ransac`` internally calls ``_get_channel_positions``
    which silently skips channels without valid coordinates.  The resulting
    position array is then shorter than ``raw.ch_names``, and the boolean index
    built from the full channel list causes::

        IndexError: boolean index did not match indexed array along axis 0;
        size of axis is N-1 but size of corresponding boolean axis is N

    The raw object is modified **in-place**; no copy is made.

    Parameters
    ----------
    raw_scalp : mne.io.Raw
        Scalp EEG object (data already loaded).

    Returns
    -------
    dropped : list of str
        Names of channels removed from ``raw_scalp``.  Empty list if all
        channels had valid positions.
    """
    to_drop: List[str] = []
    for ch in raw_scalp.info["chs"]:
        pos = ch["loc"][:3]
        if np.any(np.isnan(pos)) or np.all(pos == 0.0):
            to_drop.append(ch["ch_name"])

    if to_drop:
        logger.warning(
            "Dropping %d EEG channel(s) with missing/zero 3-D electrode "
            "position — would cause IndexError inside PyPREP RANSAC: %s",
            len(to_drop),
            to_drop,
        )
        raw_scalp.drop_channels(to_drop)
    else:
        logger.debug("All %d scalp EEG channels have valid 3-D positions.",
                     len(raw_scalp.ch_names))

    return to_drop


# ---------------------------------------------------------------------------
# Stage 3: HAPPI-style 1/f spectral deviation check
# ---------------------------------------------------------------------------

def _flag_bad_by_psd(
    raw_scalp: mne.io.Raw,
    fmin: float = 1.0,
    fmax: float = 40.0,
    z_thresh: float = 3.0,
) -> List[str]:
    """
    Flag scalp channels whose power spectrum deviates substantially from the
    expected 1/f (pink noise) curve.

    Algorithm
    ---------
    For each channel:
      1. Compute PSD via Welch's method in [fmin, fmax] Hz.
      2. In log10-log10 space, fit a degree-1 polynomial (the 1/f line has
         slope ≈ -1).
      3. Compute the RMS of the fit residuals as the "flatness score".

    Channels whose residual z-score across the array exceeds `z_thresh` are
    returned as bad.

    Parameters
    ----------
    raw_scalp : mne.io.Raw
        Scalp EEG only, data loaded.
    fmin, fmax : float
        Frequency band for PSD estimation.
    z_thresh : float
        Z-score threshold; typical value 3.0 catches only severe outliers.
    """
    n_fft = int(raw_scalp.info["sfreq"] * 2)   # 2-second window → 0.5 Hz resolution
    spectrum = raw_scalp.compute_psd(
        method="welch",
        fmin=fmin,
        fmax=fmax,
        n_fft=n_fft,
        verbose=False,
    )
    psds, freqs = spectrum.get_data(return_freqs=True)   # [n_ch, n_freq]

    log_f = np.log10(freqs)
    log_p = np.log10(np.maximum(psds, 1e-30))            # guard against log(0)

    # Per-channel: fit 1/f line and measure RMS residual from it
    residuals = np.empty(psds.shape[0])
    for i in range(psds.shape[0]):
        coeffs = np.polyfit(log_f, log_p[i], 1)
        fitted = np.polyval(coeffs, log_f)
        residuals[i] = float(np.sqrt(np.mean((log_p[i] - fitted) ** 2)))

    # Z-score across channels; flag those with anomalously high residual
    std = residuals.std() + 1e-12
    z_scores = (residuals - residuals.mean()) / std
    bad_idx = np.where(z_scores > z_thresh)[0]
    return [raw_scalp.ch_names[i] for i in bad_idx]


# ---------------------------------------------------------------------------
# Stage 4: PyPREP RANSAC spatial coherence check
# ---------------------------------------------------------------------------

def _flag_bad_by_ransac(
    raw_scalp: mne.io.Raw,
    random_state: int = 42,
) -> List[str]:
    """
    Use PyPREP's NoisyChannels RANSAC algorithm to find sensors that have
    poor spatial correlation with spherical-spline predictions built from
    their neighbors.

    Channels already in raw_scalp.info['bads'] are excluded from the
    prediction pool (they won't corrupt neighbor estimates).

    Parameters
    ----------
    raw_scalp : mne.io.Raw
        Scalp EEG with data loaded; info['bads'] may already list PSD bads.
    random_state : int
        Seed for reproducible RANSAC subsampling.
    """
    from pyprep import NoisyChannels   # lazy import: only required for this stage

    # PyPREP's _get_channel_positions() honours MNE's exclude='bads', so it
    # returns a position array that is shorter than raw.ch_names when any
    # channel is already listed in info['bads'].  PyPREP then tries to index
    # that shorter array with a boolean mask sized to the full channel count,
    # causing an IndexError.  Clear bads before constructing NoisyChannels so
    # the position array is always the same length as the channel list, then
    # restore bads after the results have been extracted.
    _saved_bads = list(raw_scalp.info["bads"])
    raw_scalp.info["bads"] = []
    try:
        nc = NoisyChannels(
            raw_scalp,
            do_detrend=True,
            random_state=random_state,
            ransac=True,
        )
        nc.find_bad_by_ransac()
        result = list(nc.bad_by_ransac)
    finally:
        raw_scalp.info["bads"] = _saved_bads
    return result


# ---------------------------------------------------------------------------
# Stage 5: Build MAE encoder_input and target_mask tensors
# ---------------------------------------------------------------------------

def _build_mae_tensors(
    raw_scalp: mne.io.Raw,
    bad_channels: List[str],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Zero out the rows corresponding to bad channels and build the binary
    imputation target mask.

    Parameters
    ----------
    raw_scalp : mne.io.Raw
        Scalp EEG with data loaded.
    bad_channels : list of str
        Channel names that should be masked for imputation.

    Returns
    -------
    encoder_input : torch.Tensor  [n_channels, n_times]  float32
        Raw signal array with bad-channel rows set to 0.0.
    target_mask : torch.Tensor  [n_channels]  bool
        True for every channel that was zeroed and must be imputed by Zuna.
    """
    data = raw_scalp.get_data()                           # [n_ch, n_times] float64
    encoder_input = torch.from_numpy(data.astype(np.float32))
    target_mask = torch.zeros(len(raw_scalp.ch_names), dtype=torch.bool)

    ch_name_to_idx = {ch: i for i, ch in enumerate(raw_scalp.ch_names)}
    for ch in bad_channels:
        idx = ch_name_to_idx.get(ch)
        if idx is not None:
            encoder_input[idx] = 0.0
            target_mask[idx] = True

    return encoder_input, target_mask


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def preprocess_for_zuna(
    raw: mne.io.Raw,
    psd_fmin: float = 1.0,
    psd_fmax: float = 40.0,
    psd_z_thresh: float = 3.0,
    ransac_random_state: int = 42,
) -> PreprocessResult:
    """
    Run the full ds000117 EEG preprocessing pipeline and produce a
    Zuna-ready encoder_input / target_mask pair.

    Parameters
    ----------
    raw : mne.io.Raw
        Raw recording loaded from ds000117 (MEG + EEG combined is fine; this
        function will drop all non-EEG channels internally).
    psd_fmin, psd_fmax : float
        Frequency band for the HAPPI-style 1/f deviation check.
    psd_z_thresh : float
        Z-score threshold for the PSD outlier flag (default 3.0 = ±3 σ).
    ransac_random_state : int
        Random seed passed to PyPREP's RANSAC for reproducibility.

    Returns
    -------
    PreprocessResult
        Contains raw_scalp, raw_physio, bad-channel lists, and the
        encoder_input / target_mask tensors ready for Zuna's MAE.

    Notes
    -----
    Physiological channels (EEG061 HEOG, EEG062 VEOG, EEG063 ECG) are
    extracted into raw_physio and intentionally excluded from the
    encoder_input tensor so they never touch Zuna's 3-D spatial bounding
    box.  They are retained as raw_physio for downstream use (e.g. as
    auxiliary reference tokens or for ICA artifact regression).

    The two bad-channel detectors are run in sequence:
      * PSD check first (fast, catches broadband noise / flat channels).
      * RANSAC second (PSD bads are placed in raw_scalp.info['bads'] before
        RANSAC runs, so they are excluded from the spline-prediction pool
        and cannot corrupt neighbor estimates).
    """
    # Stage 1+2 ---------------------------------------------------------------
    raw_scalp, raw_physio = _filter_and_segregate(raw)

    # Stage 2b ----------------------------------------------------------------
    # Drop any scalp channel whose 3-D electrode position is missing (all-zero
    # or NaN).  PyPREP RANSAC needs one valid coordinate per channel; a single
    # gap causes an IndexError.  Must run before PSD so the dropped names never
    # appear in bad_psd and the z-scores are computed over a consistent set.
    _drop_missing_positions(raw_scalp)

    # Stage 3 -----------------------------------------------------------------
    bad_psd = _flag_bad_by_psd(
        raw_scalp, fmin=psd_fmin, fmax=psd_fmax, z_thresh=psd_z_thresh
    )

    # Stage 4 -----------------------------------------------------------------
    # Mark PSD bads before RANSAC so they are excluded from the spline pool.
    raw_scalp.info["bads"] = list(bad_psd)
    bad_ransac = _flag_bad_by_ransac(raw_scalp, random_state=ransac_random_state)

    # Union: a channel is bad if either detector flagged it
    bad_all = sorted(set(bad_psd) | set(bad_ransac))

    # Stage 5 -----------------------------------------------------------------
    encoder_input, target_mask = _build_mae_tensors(raw_scalp, bad_all)

    # Persist the final bad list in raw_scalp for downstream MNE compatibility
    raw_scalp.info["bads"] = bad_all

    # Stage 5b: Proportionally scale montage so no coordinate exceeds 0.1199 m.
    # Zuna's spatial embedding uses a 3-D bounding box; any electrode that falls
    # outside clips to the boundary and distorts the positional encoding for the
    # whole array.  Scaling preserves relative geometry and the coordinate frame.
    montage = raw_scalp.get_montage()
    if montage is not None:
        positions = montage.get_positions()
        ch_pos = positions["ch_pos"]          # dict: ch_name -> ndarray [x, y, z]
        coord_frame = positions["coord_frame"]
        if ch_pos:
            all_coords = np.array(list(ch_pos.values()))   # [n_ch, 3]
            max_val = float(np.abs(all_coords).max())
            if max_val > 0.1199:
                scale = 0.1199 / max_val
                logger.info(
                    "Montage out-of-bounds (max |coord| = %.4f m); scaling by "
                    "%.6f to fit within 0.1199 m bounding box.",
                    max_val,
                    scale,
                )
                scaled_ch_pos = {
                    ch: coords * scale for ch, coords in ch_pos.items()
                }
                new_montage = mne.channels.make_dig_montage(
                    ch_pos=scaled_ch_pos,
                    coord_frame=coord_frame,
                )
                raw_scalp.set_montage(
                    new_montage, on_missing="ignore", verbose=False
                )

    return PreprocessResult(
        raw_scalp=raw_scalp,
        raw_physio=raw_physio,
        bad_channels=bad_all,
        bad_by_psd=bad_psd,
        bad_by_ransac=bad_ransac,
        encoder_input=encoder_input,
        target_mask=target_mask,
        channel_names=list(raw_scalp.ch_names),
    )
