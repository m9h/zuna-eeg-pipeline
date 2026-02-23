import os
# Disable torch.compile/inductor — the installed PyTorch (sm_80-90) can't
# JIT-compile for the GB10 GPU (sm_121); eager mode works fine.
os.environ.setdefault('TORCHDYNAMO_DISABLE', '1')
# Propagate to every subprocess spawned below (eeg_eval.py via pipeline.py).
os.environ['TORCHDYNAMO_DISABLE'] = '1'

import matplotlib
matplotlib.use('Agg')  # headless — must be set before importing pyplot

import mne
import zuna
import numpy as np

# --- Zuna DataLoader patch: prevent OOM from copy-on-read multiprocessing leak ---
# Force num_workers=0 so all data loading runs in the main process, eliminating
# the per-worker CoW duplication of the memmap_paths list and loaded tensors.
# EEGDataset_v2.__init__ already stores only file paths (no torch.load there);
# EEG arrays are loaded lazily inside __iter__, so single-process loading is safe.
#
# IMPORTANT: `import zuna.inference.AY2l...` causes Python's import system to
# replace the zuna.inference function attribute with the zuna.inference subpackage
# module.  Save the callable first and restore it after the import.
_zuna_inference_fn = zuna.inference  # save before subpackage import shadows it

import zuna.inference.AY2l.lingua.apps.AY2latent_bci.eeg_data as _zuna_eeg_data

zuna.inference = _zuna_inference_fn  # restore: prevent 'module is not callable'

_orig_create_dataloader_v2 = _zuna_eeg_data.create_dataloader_v2

def _patched_create_dataloader_v2(args, seed, rank, timeout=200):
    # Belt-and-suspenders cap for any in-process call path.
    # NOTE: zuna.inference() spawns eeg_eval.py as a subprocess via
    # subprocess.run(), so this patch does NOT reach that subprocess.
    # The actual eeg_data.py file has been patched directly (in_order=False
    # removed; num_workers capped at 4) to fix the subprocess code path.
    args.num_workers = min(getattr(args, 'num_workers', 4), 4)
    if args.num_workers == 0:
        args.pin_memory = False
        args.persistent_workers = False
        args.prefetch_factor = None
    return _orig_create_dataloader_v2(args, seed, rank, timeout)

_zuna_eeg_data.create_dataloader_v2 = _patched_create_dataloader_v2
# --- end patch ---

import matplotlib.pyplot as plt
from mne_bids import BIDSPath, read_raw_bids
import traceback
import gc
import shutil
from pathlib import Path
import torch

from eeg_preprocessor import preprocess_for_zuna
from n170_evaluator import evaluate_n170, print_report

bids_root = Path("/data/ds000117")
workdir = "/tmp/zuna_work"

# Discover all sub-* subject directories in the BIDS root.
subjects = sorted(p.name[4:] for p in bids_root.glob("sub-*") if p.is_dir())
print(f"Found {len(subjects)} subject(s): {subjects}")
print(f"Beginning full-dataset run...")

for sub in subjects:
    print(f"\n{'='*40}")
    print(f"Processing Subject: {sub}")
    print(f"{'='*40}")

    # Per-subject working directories (pipeline: 0→2→3→4)
    sub_work     = os.path.join(workdir, f"sub-{sub}")
    fif_input_dir  = os.path.join(sub_work, "0_fif_input")
    pt_input_dir   = os.path.join(sub_work, "2_pt_input")
    pt_output_dir  = os.path.join(sub_work, "3_pt_output")
    fif_output_dir = os.path.join(sub_work, "4_fif_output")

    try:
        for d in [fif_input_dir, pt_input_dir, pt_output_dir, fif_output_dir]:
            os.makedirs(d, exist_ok=True)

        # 1. Load raw from BIDS — keep lazy (no load_data).  The MEG channels
        #    are still present here; preprocess_for_zuna() strips them internally.
        bids_path = BIDSPath(
            subject=sub,
            session='meg',
            task='facerecognition',
            run='01',
            datatype='meg',
            extension='.fif',
            root=bids_root,
        )
        raw = read_raw_bids(bids_path=bids_path, verbose=False)

        # 2. Run the full preprocessing pipeline.
        #
        #    preprocess_for_zuna() handles every stage internally:
        #      • Drops all MEG (grad+mag), STIM, and MISC channels.
        #      • Segregates EEG061/062/063 (HEOG/VEOG/ECG) into result.raw_physio
        #        so they bypass Zuna's 3-D bounding box.
        #      • Runs a HAPPI-style 1/f PSD deviation check on the 71 scalp channels.
        #      • Runs PyPREP RANSAC spatial coherence check.
        #      • Builds result.encoder_input ([71, n_times] float32, bad rows zeroed)
        #        and result.target_mask ([71] bool, True = needs MAE imputation).
        #
        #    After this call:
        #      result.raw_scalp  — scalp EEG, data loaded, info['bads'] set
        #      result.bad_channels — union of PSD + RANSAC flagged names
        print("   -> Running preprocessing (PSD 1/f check + RANSAC)...")
        result = preprocess_for_zuna(raw)

        # Free the original combined MEG+EEG raw — result.raw_scalp is the
        # EEG-only object we need from here on.
        del raw
        gc.collect()

        n_bad = len(result.bad_channels)
        n_scalp = len(result.channel_names)
        print(f"   -> Bad channels detected: {n_bad}/{n_scalp} scalp channels")
        print(f"      PSD flagged  : {result.bad_by_psd   or 'none'}")
        print(f"      RANSAC flagged: {result.bad_by_ransac or 'none'}")
        print(f"      Combined mask : {result.target_mask.sum().item()} channels "
              f"set to impute in encoder_input")

        # 3. MNE Spherical Spline baseline — time-windowed to cap peak RAM.
        #
        #    result.raw_scalp already has:
        #      • Data loaded in memory (preprocess_for_zuna calls load_data()).
        #      • info['bads'] set to the detected bad channels.
        #      • Only the 71 scalp EEG channels (no MEG, no physio).
        #
        #    We therefore skip a second load_data() call.  The chunked approach
        #    is retained because interpolate_bads() on the full raw would require
        #    a temporary copy, putting 2× scalp EEG in RAM simultaneously.
        #    Chunking keeps peak RAM at 1 chunk + the growing _chunks list.
        #
        #    interpolate_bads() is purely spatial (spherical-spline weights come
        #    from channel geometry, not adjacent time samples), so chunking is
        #    lossless.
        print("   -> Running MNE Spherical Spline baseline (windowed)...")
        _CHUNK_S = 60.0
        _sfreq   = result.raw_scalp.info['sfreq']
        _n_times = result.raw_scalp.n_times
        _step    = max(1, int(_CHUNK_S * _sfreq))
        _chunks  = []

        for _s0 in range(0, _n_times, _step):
            _s1  = min(_s0 + _step, _n_times)
            _t0  = float(result.raw_scalp.times[_s0])
            _t1  = float(result.raw_scalp.times[_s1 - 1])   # inclusive upper bound
            _win = result.raw_scalp.copy().crop(tmin=_t0, tmax=_t1)
            # load_data() is a no-op here (raw_scalp is already loaded), but kept
            # to make this loop robust if the data-loading state ever changes.
            _win.load_data()
            _win.interpolate_bads(reset_bads=True)
            _chunks.append(_win)
            del _win
            gc.collect()

        raw_baseline = mne.concatenate_raws(_chunks, preload=True)
        del _chunks
        gc.collect()

        # 4. Save the scalp-EEG-only fif for Zuna's preprocessing stage.
        #    result.raw_scalp contains 71 channels with original (unzeroed) signal
        #    and the bad-channel list in info['bads'].  zuna.preprocessing() will
        #    read this file, zero the bad channels, and write the .pt tensors.
        eeg_fif_path = os.path.join(fif_input_dir, f"sub-{sub}_eeg.fif")
        result.raw_scalp.save(eeg_fif_path, overwrite=True)

        # 5. Zuna preprocessing — zero out the detected bad channels.
        #    result.bad_channels drives the same zeroing that result.encoder_input
        #    already represents; passing it here hands that decision into Zuna's
        #    .pt file writer so the inference subprocess sees consistent input.
        print("   -> Running Zuna preprocessing...")
        zuna.preprocessing(
            input_dir=fif_input_dir,
            output_dir=pt_input_dir,
            bad_channels=result.bad_channels,
        )

        # 6. Zuna model inference — DO NOT MODIFY THIS BLOCK.
        #    The per-sample chunked GPU transfer and TORCHDYNAMO_DISABLE guard
        #    in eeg_eval.py are essential for the Blackwell (sm_121) hardware.
        print("   -> Running Zuna 380M Imputation on GPU 0...")
        zuna.inference(
            input_dir=pt_input_dir,
            output_dir=pt_output_dir,
            gpu_device=0,
        )

        # 7. Convert model output back to .fif
        print("   -> Converting Zuna output to .fif...")
        zuna.pt_to_fif(
            input_dir=pt_output_dir,
            output_dir=fif_output_dir,
        )

        # 8. Load Zuna output .fif.
        #    Keep preload=False — the Zuna output can be large; mne.Epochs inside
        #    evaluate_n170 will stream only the epoch windows it needs.
        #    We must copy the event annotations from raw_baseline onto raw_zuna
        #    before epoching: the Zuna .fif carries only imputed signal, not the
        #    original BIDS stimulus markers.
        zuna_fif_files = sorted(
            f for f in os.listdir(fif_output_dir) if f.endswith('.fif')
        )
        if not zuna_fif_files:
            raise RuntimeError("No .fif files found in Zuna output directory.")
        raw_zuna = mne.io.read_raw_fif(
            os.path.join(fif_output_dir, zuna_fif_files[0]),
            preload=False,
            verbose=False,
        )
        # Transfer the Famous/Scrambled/Unfamiliar stimulus annotations so that
        # mne.events_from_annotations works identically on both raws.
        raw_zuna.set_meas_date(raw_baseline.info['meas_date'])
        raw_zuna.set_annotations(raw_baseline.annotations)

        # 9. N170 evaluation — quantify Zuna's benefit vs the MNE baseline.
        print("   -> Evaluating N170 SNR and Cohen's d...")
        report = evaluate_n170(raw_baseline, raw_zuna)
        print_report(report)

        # Print the new QC and signal-quality metrics explicitly so they
        # are easy to grep from the terminal log independently of print_report.
        print(f"\n   QC / Signal-Quality Summary:")
        for _m in (report.baseline, report.zuna):
            _exp = (f"{_m.aperiodic_exponent:.3f}"
                    if not np.isnan(_m.aperiodic_exponent) else "fit failed")
            print(f"   [{_m.pipeline}]")
            print(f"     Bad epochs dropped : {_m.n_epochs_dropped}")
            print(f"     Epochs retained    : {_m.epochs_retained_pct:.1f}%")
            print(f"     Channels retained  : {_m.channels_retained_pct:.1f}%")
            print(f"     Aperiodic exponent : {_exp}")
            print(f"     Alpha peak power   : {_m.alpha_power:.3f}")

        # 10. Generate topomap comparison.
        #     Ground truth is result.raw_scalp (original, unzeroed scalp signal).
        #     All three panels share the same 71-channel layout.
        print("   -> Generating topomap comparison...")

        # Stable time reference: sample 2000 ≈ ~1.8 s at 1100 Hz
        t_idx = min(2000, result.raw_scalp.n_times - 1)
        t_sec = float(result.raw_scalp.times[t_idx])

        def data_at_time(r, t):
            """Return (data_1d, info) for the sample nearest to t seconds."""
            idx = min(r.time_as_index(t)[0], r.n_times - 1)
            return r.get_data(start=idx, stop=idx + 1)[:, 0], r.info

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        d_orig, info_orig = data_at_time(result.raw_scalp, t_sec)
        mne.viz.plot_topomap(d_orig, info_orig, axes=axes[0], show=False)
        axes[0].set_title("Ground Truth (Original)")

        d_mne, info_mne = data_at_time(raw_baseline, t_sec)
        mne.viz.plot_topomap(d_mne, info_mne, axes=axes[1], show=False)
        axes[1].set_title("Spherical Spline (MNE)")

        # Align Zuna channels to the scalp-EEG channel order
        common_chs = [ch for ch in result.raw_scalp.ch_names
                      if ch in raw_zuna.ch_names]
        raw_zuna_aligned = raw_zuna.reorder_channels(common_chs)
        t_zuna = min(t_sec, float(raw_zuna_aligned.times[-1]))
        d_zuna, info_zuna = data_at_time(raw_zuna_aligned, t_zuna)
        mne.viz.plot_topomap(d_zuna, info_zuna, axes=axes[2], show=False)
        axes[2].set_title("Zuna Imputation")

        plt.suptitle(f"Zuna Imputation Benchmark - ds000117 Sub-{sub}")
        plt.tight_layout()

        output_file = f"zuna_results_sub-{sub}.png"
        plt.savefig(output_file, dpi=150)
        print(f"SUCCESS: {output_file} saved.")

        # Clean up memory and temp working files
        plt.close(fig)
        del result, raw_baseline, raw_zuna, raw_zuna_aligned
        gc.collect()
        shutil.rmtree(sub_work, ignore_errors=True)  # free disk between subjects

    except Exception as e:
        print(f"FAILED on Subject {sub}. Error details:")
        traceback.print_exc()
    finally:
        torch.cuda.empty_cache()

print("\nBenchmark run complete!")
