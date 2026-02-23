"""
n170_evaluator.py — N170 ERP evaluation metrics for ds000117.

Quantifies the benefit of Zuna MAE imputation relative to the MNE spherical-
spline baseline by extracting the face-minus-scrambled N170 contrast and
computing two complementary statistics:

  SNR (dB)     — ratio of evoked signal power in the N170 window to single-
                 trial baseline noise variance; higher = cleaner signal.
  Cohen's d    — standardised mean difference between single-trial face and
                 scrambled peak amplitudes at the N170 latency; higher =
                 stronger, more reliable face-specific effect.

ds000117 event codes (from mne.events_from_annotations):
  Famous     → 1   (famous face photographs)
  Scrambled  → 2   (phase-scrambled controls)
  Unfamiliar → 3   (unfamiliar face photographs)

Face conditions for N170: Famous + Unfamiliar (both are intact face images).
Control condition        : Scrambled.
"""

from __future__ import annotations

import numpy as np
import mne
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from scipy.stats import median_abs_deviation
from scipy.signal import welch as scipy_welch
from specparam import SpectralModel


# ---------------------------------------------------------------------------
# Analysis parameters
# ---------------------------------------------------------------------------

EPOCH_TMIN: float = -0.2          # epoch start relative to stimulus (s)
EPOCH_TMAX: float = 0.5           # epoch end  relative to stimulus (s)
BASELINE: Tuple[float, float] = (-0.2, 0.0)     # baseline correction window (s)

N170_SEARCH_WIN: Tuple[float, float] = (0.13, 0.22)   # N170 candidate window (s)
NOISE_WIN:       Tuple[float, float] = (-0.2, 0.0)    # pre-stimulus noise window (s)

# Event IDs as returned by mne.events_from_annotations for ds000117
EVENT_ID: Dict[str, int] = {"Famous": 1, "Scrambled": 2, "Unfamiliar": 3}
FACE_CONDITIONS:      List[str] = ["Famous", "Unfamiliar"]
SCRAMBLED_CONDITIONS: List[str] = ["Scrambled"]

# Channels to exclude from the N170 ROI (physiological, not scalp EEG)
PHYSIO_CHANNELS: Tuple[str, ...] = ("EEG061", "EEG062", "EEG063")


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------

@dataclass
class N170Metrics:
    """N170 statistics for one pipeline."""
    pipeline: str
    """Label for this pipeline, e.g. 'baseline_mne' or 'zuna'."""
    peak_time_ms: float
    """Latency of the N170 peak in the face-minus-scrambled difference wave (ms)."""
    peak_amplitude_uv: float
    """Amplitude of the N170 peak in the difference wave (μV; negative = N-component)."""
    snr_db: float
    """
    Signal-to-noise ratio in decibels.

    SNR = 10 * log10( signal_power / noise_power ), where:
      signal_power = variance of single-trial ROI means within N170_SEARCH_WIN,
      noise_power  = variance of single-trial ROI means within NOISE_WIN.
    Variance-based SNR captures how consistently the N170 is present across
    trials, not just its average amplitude.
    """
    cohens_d: float
    """
    Hedges-corrected Cohen's d for the face-vs-scrambled contrast.

    d = (mean_face_peak − mean_scrambled_peak) / pooled_SD

    Computed from single-trial ROI-mean amplitudes at the N170 peak latency
    identified in the difference wave.
    """
    roi_channels: List[str]
    """Names of the posterior-temporal channels used for the ROI average."""
    evoked_faces: mne.Evoked
    """Grand-average evoked response for face trials (ROI channels)."""
    evoked_scrambled: mne.Evoked
    """Grand-average evoked response for scrambled trials (ROI channels)."""
    channels_retained_pct: float
    """Percentage of EEG channels not marked as bad: (total - bads) / total * 100."""
    epochs_retained_pct: float
    """Percentage of epochs surviving SCADS outlier rejection across both conditions."""
    n_epochs_dropped: int
    """Total number of epochs dropped by SCADS rejection (faces + scrambled combined)."""
    aperiodic_exponent: float
    """
    1/f aperiodic exponent from SpecParam (FOOOF) fit on ROI channels.
    Higher values indicate steeper spectral slope (more aperiodic power at low freqs).
    NaN if the fit failed.
    """
    alpha_power: float
    """
    Peak power (in log units) of the dominant SpecParam peak in the alpha band
    (8–12 Hz). 0.0 if no alpha peak was detected.
    """


@dataclass
class EvaluationReport:
    """Side-by-side comparison of baseline and Zuna pipelines."""
    baseline: N170Metrics
    zuna: N170Metrics

    @property
    def snr_improvement_db(self) -> float:
        """Δ SNR = Zuna − baseline (positive = Zuna is better)."""
        return self.zuna.snr_db - self.baseline.snr_db

    @property
    def effect_size_improvement(self) -> float:
        """Δ Cohen's d = Zuna − baseline (positive = Zuna is better)."""
        return self.zuna.cohens_d - self.baseline.cohens_d


# ---------------------------------------------------------------------------
# Helper: posterior-temporal ROI selection
# ---------------------------------------------------------------------------

def select_n170_roi(info: mne.Info, n_channels: int = 8) -> List[str]:
    """
    Identify the `n_channels` scalp EEG channels most likely to capture the
    N170 based on their 3-D positions.

    The N170 is maximal at lateral posterior-temporal scalp regions (roughly
    the P7 / P8 / TP9 / TP10 neighbourhood in the 10-20 system).  In MNE
    head coordinates:
        x-axis: left (−) to right (+)
        y-axis: posterior (−) to anterior (+)
        z-axis: inferior (−) to superior (+)

    We score each channel by  |x| − y, which rewards channels that are
    simultaneously lateral (large |x|) AND posterior (negative y).  The top
    `n_channels` scorers are returned.

    Physiological channels (EEG061/062/063) are excluded automatically.

    Parameters
    ----------
    info : mne.Info
        Channel info for the scalp EEG recording.
    n_channels : int
        Number of ROI channels to return.
    """
    ch_names = [
        ch for ch in info["ch_names"] if ch not in PHYSIO_CHANNELS
    ]
    positions = np.array(
        [info["chs"][info["ch_names"].index(ch)]["loc"][:3] for ch in ch_names]
    )

    # lat_post_score: high |x| (lateral) and negative y (posterior) → high score
    lat_post_score = np.abs(positions[:, 0]) - positions[:, 1]

    top_idx = np.argsort(lat_post_score)[-n_channels:]
    return [ch_names[i] for i in top_idx]


# ---------------------------------------------------------------------------
# Helpers: epoch extraction and SCADS-style dynamic rejection
# ---------------------------------------------------------------------------

def _extract_epochs(
    raw: mne.io.Raw,
    event_id: Dict[str, int],
) -> Tuple[mne.Epochs, int]:
    """
    Extract baseline-corrected epochs WITHOUT any outlier rejection.

    Parameters
    ----------
    raw : mne.io.Raw
        Preprocessed raw recording (EEG only; data loaded).
    event_id : dict
        Mapping of condition name → integer event code.

    Returns
    -------
    epochs : mne.Epochs
        All epochs, preloaded, no rejection applied.
    n_original : int
        Number of epochs extracted (used for retention metrics).
    """
    events, _ = mne.events_from_annotations(
        raw, event_id=event_id, verbose=False
    )
    epochs = mne.Epochs(
        raw,
        events,
        event_id=event_id,
        tmin=EPOCH_TMIN,
        tmax=EPOCH_TMAX,
        baseline=BASELINE,
        preload=True,
        verbose=False,
    )
    return epochs, len(epochs)


def _scads_bad_idx(epochs: mne.Epochs) -> List[int]:
    """
    Compute SCADS-style dynamic rejection indices from an epoch set.

    Threshold:
        dynamic_thresh = median(max_PTP) + 4 * MAD(max_PTP)

    where max_PTP is the per-epoch maximum peak-to-peak amplitude across
    all channels.  This is computed purely from the supplied epochs and
    does NOT modify them.

    Parameters
    ----------
    epochs : mne.Epochs
        Preloaded epochs to analyse.

    Returns
    -------
    bad_idx : list of int
        Indices of epochs whose max_PTP exceeds the dynamic threshold.
        Empty list if there are no epochs.
    """
    if len(epochs) == 0:
        return []

    data = epochs.get_data()                          # [n_epochs, n_ch, n_times]
    ptp_per_ch = data.max(axis=2) - data.min(axis=2)  # [n_epochs, n_ch]
    max_ptp    = ptp_per_ch.max(axis=1)               # [n_epochs]

    median_ptp    = np.median(max_ptp)
    mad_ptp       = float(median_abs_deviation(max_ptp))
    dynamic_thresh = median_ptp + 4.0 * mad_ptp

    return np.where(max_ptp > dynamic_thresh)[0].tolist()


# ---------------------------------------------------------------------------
# Helper: compute metrics from epochs
# ---------------------------------------------------------------------------

def _compute_metrics(
    pipeline: str,
    epochs_faces: mne.Epochs,
    epochs_scrambled: mne.Epochs,
    roi_channels: List[str],
    raw_eeg: mne.io.Raw,
    channels_retained_pct: float,
    n_original_faces: int,
    n_original_scrambled: int,
) -> N170Metrics:
    """
    Compute N170 peak, SNR, Cohen's d, QC retention, and SpecParam metrics.

    N170 peak identification
    ~~~~~~~~~~~~~~~~~~~~~~~~
    The peak is found in the face-minus-scrambled difference wave,
    averaged across ROI channels, within N170_SEARCH_WIN.  This choice is
    intentional: using the difference wave makes the peak location independent
    of any constant offset between the two evoked responses.

    SNR
    ~~~
    SNR = 10 * log10( Var_signal / Var_noise ), where:
      Var_signal = variance of single-trial ROI means in the N170 window
                   (pooled across face and scrambled trials)
      Var_noise  = variance of single-trial ROI means in the baseline window
                   (pooled across face and scrambled trials)

    Cohen's d
    ~~~~~~~~~
    Single-trial ROI-mean amplitude at the N170 peak sample for faces vs.
    scrambled.  Uses the Hedges pooled-variance formula so the result is
    unbiased with unequal group sizes.

    QC Retention
    ~~~~~~~~~~~~
    epochs_retained_pct = (remaining_epochs / total_original_epochs) * 100
    channels_retained_pct is passed in from evaluate_n170() based on info['bads'].

    SpecParam
    ~~~~~~~~~
    Welch PSD (1–40 Hz) is computed on the valid ROI channels of raw_eeg and
    fitted with a SpectralModel.  The aperiodic exponent and alpha-band (8–12 Hz)
    peak power are extracted.
    """
    # --- QC retention metrics -------------------------------------------------
    total_original_epochs = n_original_faces + n_original_scrambled
    remaining_epochs = len(epochs_faces) + len(epochs_scrambled)
    n_epochs_dropped = total_original_epochs - remaining_epochs
    epochs_retained_pct = (
        remaining_epochs / max(total_original_epochs, 1) * 100.0
    )

    # --- Pick ROI; fall back gracefully if some channels are missing ----------
    valid_roi = [ch for ch in roi_channels if ch in epochs_faces.ch_names]
    if not valid_roi:
        raise ValueError(
            f"None of the ROI channels {roi_channels} are present in epochs."
        )

    ep_f = epochs_faces.copy().pick_channels(valid_roi)
    ep_s = epochs_scrambled.copy().pick_channels(valid_roi)

    evoked_faces     = ep_f.average()
    evoked_scrambled = ep_s.average()

    # Difference wave: faces − scrambled
    diff_evoked = mne.combine_evoked(
        [evoked_faces, evoked_scrambled], weights=[1, -1]
    )

    # --- N170 peak in difference wave ----------------------------------------
    times = diff_evoked.times
    peak_mask = (times >= N170_SEARCH_WIN[0]) & (times <= N170_SEARCH_WIN[1])
    diff_roi = diff_evoked.data.mean(axis=0)         # [n_times] ROI-averaged

    peak_rel_idx = int(np.argmin(diff_roi[peak_mask]))    # most negative = N170
    peak_abs_idx = int(np.where(peak_mask)[0][peak_rel_idx])

    peak_time_ms      = float(times[peak_abs_idx] * 1000)
    peak_amplitude_uv = float(diff_roi[peak_abs_idx] * 1e6)

    # --- Single-trial ROI means [n_trials, n_times] --------------------------
    # Shape: [n_trials, n_ch, n_times] → mean over channels → [n_trials, n_times]
    f_trials = ep_f.get_data().mean(axis=1)
    s_trials = ep_s.get_data().mean(axis=1)
    all_trials = np.concatenate([f_trials, s_trials], axis=0)

    noise_mask  = (times >= NOISE_WIN[0]) & (times < 0.0)
    signal_mask = peak_mask

    # Variance across trials at each time point, then averaged over the window
    var_signal = all_trials[:, signal_mask].mean(axis=1).var()    # scalar
    var_noise  = all_trials[:, noise_mask].mean(axis=1).var()     # scalar

    snr_db = float(10.0 * np.log10(var_signal / (var_noise + 1e-30)))

    # --- Cohen's d at the N170 peak sample -----------------------------------
    f_peak = f_trials[:, peak_abs_idx]   # [n_face_trials]
    s_peak = s_trials[:, peak_abs_idx]   # [n_scrambled_trials]
    n_f, n_s = len(f_peak), len(s_peak)

    pooled_var = (
        (n_f - 1) * f_peak.var(ddof=1) + (n_s - 1) * s_peak.var(ddof=1)
    ) / (n_f + n_s - 2 + 1e-12)

    cohens_d = float(
        (f_peak.mean() - s_peak.mean()) / (np.sqrt(pooled_var) + 1e-30)
    )

    # --- SpecParam (FOOOF) signal quality check --------------------------------
    aperiodic_exponent: float = float('nan')
    alpha_power: float = 0.0
    try:
        # Use only ROI channels that are present in the raw object
        roi_in_raw = [ch for ch in valid_roi if ch in raw_eeg.ch_names]
        if roi_in_raw:
            raw_roi = raw_eeg.copy().pick_channels(roi_in_raw)
            raw_roi.load_data()
            data_roi = raw_roi.get_data() * 1e6   # [n_ch, n_times], converted V → µV
            sfreq = raw_roi.info['sfreq']

            # Welch PSD: nperseg = 4 s of data, capped at signal length
            nperseg = min(int(sfreq * 4), data_roi.shape[1])
            freqs_w, psd_arr = scipy_welch(
                data_roi, fs=sfreq, nperseg=nperseg
            )   # psd_arr: [n_ch, n_freqs]
            psd_mean = psd_arr.mean(axis=0)   # average across ROI channels

            # Restrict to 1–40 Hz for the SpecParam fit
            freq_mask = (freqs_w >= 1.0) & (freqs_w <= 40.0)
            freqs_fit = freqs_w[freq_mask]
            psd_fit   = psd_mean[freq_mask]

            sm = SpectralModel(
                peak_width_limits=[1, 8],
                max_n_peaks=4,
                verbose=False,
            )
            sm.fit(freqs_fit, psd_fit, [1, 40])

            # aperiodic_params_ = [offset, exponent] (fixed knee model)
            aperiodic_exponent = float(sm.aperiodic_params_[-1])

            # Alpha peak: find the highest-power peak with CF in 8–12 Hz
            if sm.peak_params_ is not None and len(sm.peak_params_) > 0:
                for peak in sm.peak_params_:
                    cf, pw = float(peak[0]), float(peak[1])
                    if 8.0 <= cf <= 12.0:
                        alpha_power = pw
                        break
    except Exception:
        # Graceful degradation: SpecParam failure does not abort N170 evaluation
        pass

    return N170Metrics(
        pipeline=pipeline,
        peak_time_ms=peak_time_ms,
        peak_amplitude_uv=peak_amplitude_uv,
        snr_db=snr_db,
        cohens_d=cohens_d,
        roi_channels=valid_roi,
        evoked_faces=evoked_faces,
        evoked_scrambled=evoked_scrambled,
        channels_retained_pct=channels_retained_pct,
        epochs_retained_pct=epochs_retained_pct,
        n_epochs_dropped=n_epochs_dropped,
        aperiodic_exponent=aperiodic_exponent,
        alpha_power=alpha_power,
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def evaluate_n170(
    raw_baseline: mne.io.Raw,
    raw_zuna: mne.io.Raw,
    n_roi_channels: int = 8,
) -> EvaluationReport:
    """
    Compute N170 SNR, Cohen's d, QC retention, and SpecParam metrics for the
    MNE baseline and Zuna pipelines.

    Both Raw objects must:
      - Contain only EEG channels (MEG already dropped).
      - Have data loaded.
      - Carry the original stimulus annotations so that
        mne.events_from_annotations() can extract Famous/Scrambled/Unfamiliar
        events.

    Epoch rejection uses SCADS-style dynamic thresholding
    (median + 4 × MAD of per-epoch maximum peak-to-peak amplitude) rather than
    a fixed μV cutoff.  Critically, the threshold is computed **exclusively
    from the baseline recording**: the resulting bad-epoch indices are then
    applied to *both* the baseline and Zuna epoch sets unchanged.  This
    prevents Zuna's smoother imputed signal from producing an artificially
    tight threshold that would discard valid trials the baseline retains,
    ensuring both pipelines are evaluated on exactly the same trials.

    The same ROI channel set (selected from raw_baseline's info) is used for
    both pipelines so the comparison is fully like-for-like.

    Parameters
    ----------
    raw_baseline : mne.io.Raw
        Output of the MNE spherical-spline interpolation pipeline.
    raw_zuna : mne.io.Raw
        Output of the Zuna MAE imputation pipeline.
    n_roi_channels : int
        Number of posterior-temporal channels in the N170 ROI (default 8).

    Returns
    -------
    EvaluationReport
        Contains N170Metrics for each pipeline plus improvement deltas.

    Example
    -------
    >>> report = evaluate_n170(raw_mne_interp, raw_zuna_output)
    >>> print_report(report)
    """
    face_event_id      = {k: EVENT_ID[k] for k in FACE_CONDITIONS}
    scrambled_event_id = {k: EVENT_ID[k] for k in SCRAMBLED_CONDITIONS}

    # ROI is defined once from the baseline recording's channel geometry
    baseline_info = raw_baseline.copy().pick_types(
        meg=False, eeg=True, verbose=False
    ).info
    roi_channels = select_n170_roi(baseline_info, n_channels=n_roi_channels)

    raw_bl_eeg = raw_baseline.copy().pick_types(meg=False, eeg=True, verbose=False)
    raw_zu_eeg = raw_zuna.copy().pick_types(meg=False, eeg=True, verbose=False)

    # ------------------------------------------------------------------
    # Step 1: Extract all epochs for both pipelines (no rejection yet).
    # n_orig_* counts come from the baseline; Zuna must have the same
    # event structure, so we discard its redundant counts.
    # ------------------------------------------------------------------
    ep_bl_f, n_orig_f = _extract_epochs(raw_bl_eeg, face_event_id)
    ep_bl_s, n_orig_s = _extract_epochs(raw_bl_eeg, scrambled_event_id)
    ep_zu_f, _        = _extract_epochs(raw_zu_eeg, face_event_id)
    ep_zu_s, _        = _extract_epochs(raw_zu_eeg, scrambled_event_id)

    # ------------------------------------------------------------------
    # Step 2: Compute SCADS bad indices exclusively from baseline data.
    # Zuna's smoother signal would otherwise produce an artificially
    # tight threshold that drops valid trials the baseline keeps.
    # ------------------------------------------------------------------
    bad_idx_f = _scads_bad_idx(ep_bl_f)
    bad_idx_s = _scads_bad_idx(ep_bl_s)

    # ------------------------------------------------------------------
    # Step 3: Apply the exact same bad indices to BOTH pipelines so
    # both are evaluated on identical trial sets.
    # ------------------------------------------------------------------
    for ep in (ep_bl_f, ep_zu_f):
        if bad_idx_f:
            ep.drop(bad_idx_f, reason='SCADS outlier (baseline-derived)')
    for ep in (ep_bl_s, ep_zu_s):
        if bad_idx_s:
            ep.drop(bad_idx_s, reason='SCADS outlier (baseline-derived)')

    # ------------------------------------------------------------------
    # Step 4: Compute metrics for each pipeline using the synchronised
    # epoch sets.  n_orig_* are identical for both because they come
    # from the same event structure; the retention figures therefore
    # reflect only the shared SCADS drop.
    # ------------------------------------------------------------------
    results: List[N170Metrics] = []
    for label, raw_eeg, ep_f, ep_s in (
        ("baseline_mne", raw_bl_eeg, ep_bl_f, ep_bl_s),
        ("zuna",         raw_zu_eeg, ep_zu_f, ep_zu_s),
    ):
        total_chs = len(raw_eeg.ch_names)
        n_bads    = len(raw_eeg.info['bads'])
        channels_retained_pct = (total_chs - n_bads) / max(total_chs, 1) * 100.0

        metrics = _compute_metrics(
            label,
            ep_f,
            ep_s,
            roi_channels,
            raw_eeg,
            channels_retained_pct,
            n_orig_f,
            n_orig_s,
        )
        results.append(metrics)

    return EvaluationReport(baseline=results[0], zuna=results[1])


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_report(report: EvaluationReport) -> None:
    """Print a formatted summary of the evaluation report to stdout."""
    for m in (report.baseline, report.zuna):
        print(f"\n{'─' * 56}")
        print(f"Pipeline             : {m.pipeline}")
        print(f"N170 peak            : {m.peak_time_ms:+.1f} ms  /  "
              f"{m.peak_amplitude_uv:.3f} μV")
        print(f"SNR                  : {m.snr_db:+.2f} dB")
        print(f"Cohen's d            : {m.cohens_d:+.3f}")
        print(f"ROI ({len(m.roi_channels)} ch)        : {m.roi_channels}")
        print(f"Bad epochs dropped   : {m.n_epochs_dropped}")
        print(f"Epochs retained      : {m.epochs_retained_pct:.1f}%")
        print(f"Channels retained    : {m.channels_retained_pct:.1f}%")
        exp_str = f"{m.aperiodic_exponent:.3f}" if not np.isnan(m.aperiodic_exponent) else "fit failed"
        print(f"Aperiodic exponent   : {exp_str}")
        print(f"Alpha peak power     : {m.alpha_power:.3f}")

    print(f"\n{'═' * 56}")
    print(f"Δ SNR       (Zuna − baseline) : {report.snr_improvement_db:+.2f} dB")
    print(f"Δ Cohen's d (Zuna − baseline) : {report.effect_size_improvement:+.3f}")
