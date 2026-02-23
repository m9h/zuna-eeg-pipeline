import os
import glob
import numpy as np
import mne
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from zuna_sklearn_wrapper import ZunaEncoder

def run_benchmark():
    # 1. Locate the downloaded ERP CORE .set files
    dataset_dir = "/datasets/erp-core"
    print(f"Scanning {dataset_dir} for EEG data...")
    set_files = glob.glob(os.path.join(dataset_dir, "**", "*.set"), recursive=True)
    
    if not set_files:
        raise FileNotFoundError(
            f"No .set files found in {dataset_dir}. Ensure the OSF clone finished successfully."
        )
        
    # Grab the first subject to prove the pipeline works
    target_file = set_files[0]
    print(f"Found data! Loading subject: {os.path.basename(target_file)}")

    # 2. Load the Raw Data
    mne.set_log_level('WARNING') # Silence MNE's verbose loading text
    raw = mne.io.read_raw_eeglab(target_file, preload=True)

    # 3. Extract and Map the Events using integer trigger code ranges
    events, event_dict = mne.events_from_annotations(raw)

    face_events = [val for key, val in event_dict.items() if key.isdigit() and 1 <= int(key) <= 40]
    car_events  = [val for key, val in event_dict.items() if key.isdigit() and 41 <= int(key) <= 80]

    for ev in events:
        if ev[2] in face_events:
            ev[2] = 1
        elif ev[2] in car_events:
            ev[2] = 2

    clean_events = events[np.isin(events[:, 2], [1, 2])]
    clean_event_dict = {'Face': 1, 'Car': 2}

    # 4. Epoch the Data (-0.2s to 0.8s around the stimulus)
    print(f"Epoching data for Faces vs. Cars...")
    epochs = mne.Epochs(
        raw, 
        clean_events, 
        clean_event_dict, 
        tmin=-0.2, 
        tmax=0.8, 
        preload=True, 
        baseline=(-0.2, 0)
    )

    # 5. Extract Scikit-Learn compatible matrices
    X = epochs.get_data()  # Shape: (n_epochs, n_channels, n_times)
    y = epochs.events[:, 2] # Shape: (n_epochs,)

    # 6. Build the Unified Zuna Pipeline
    # Pass epochs.info so the wrapper can read 3D electrode positions for
    # the 4D-RoPE positional encoding (tok_idx_type="{x,y,z,tc}").
    print(f"Building pipeline and running 5-Fold Cross Validation on {len(X)} epochs...")
    pipeline = Pipeline([
        ('zuna_features', ZunaEncoder(device='cpu', info=epochs.info)),
        ('classifier', LogisticRegression(max_iter=1000))
    ])

    # 7. Evaluate
    scores = cross_val_score(pipeline, X, y, cv=5)
    
    print("\n" + "="*40)
    print(" ERP CORE N170 DECODING RESULTS ")
    print("="*40)
    print(f" Fold Scores  : {np.round(scores, 3)}")
    print(f" Mean Accuracy: {scores.mean():.2f} (+/- {scores.std() * 2:.2f})")
    print("="*40 + "\n")

if __name__ == "__main__":
    run_benchmark()
