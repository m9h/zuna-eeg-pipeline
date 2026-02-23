import os
import numpy as np
import torch
from sklearn.base import BaseEstimator, TransformerMixin

# Blackwell (sm_121) GPUs are not yet supported by PyTorch's LLVM JIT compiler.
# Disable TorchDynamo to prevent SIGKILL during Zuna inference.
os.environ["TORCHDYNAMO_DISABLE"] = "1"

# Zuna data utilities — discretize continuous XYZ positions into integer bins,
# and chop [n_channels, n_times] signals into [seqlen, tf] token sequences.
from zuna.inference.AY2l.lingua.apps.AY2latent_bci.eeg_data import (
    discretize_chan_pos,
    chop_and_reshape_signals,
)

# ── constants matching mhough/zuna-base checkpoint defaults ──────────────────
# tok_idx_type="{x,y,z,tc}", rope_dim=4, num_fine_time_pts=32
_TF = 32           # fine time points (== input_dim of the model)
_NUM_BINS = 50     # bins per spatial axis; matches pre-trained checkpoint (freq_cis size=50)
_XYZ_EXTREMES = torch.tensor([[-0.13, -0.13, -0.13],   # "thirteens" extremes
                               [ 0.13,  0.13,  0.13]])


class ZunaEncoder(BaseEstimator, TransformerMixin):
    """
    Scikit-Learn compatible wrapper for the Zuna Masked Autoencoder.
    Takes raw EEG epochs (numpy arrays) and extracts deep latent embeddings.

    Parameters
    ----------
    device : str
        PyTorch device string ('cuda', 'cpu', etc.).
    batch_size : int
        Number of epochs to pre-process at once in the outer loop.  Each
        epoch is encoded individually by the model (Zuna uses batch-size 1
        internally with sequence packing).
    info : mne.Info or None
        MNE Info object for the recording.  Used to read 3D electrode
        positions (metres, head frame) for the 4D-RoPE spatial encoding.
        If None, all positions default to zero (valid but loses spatial
        information).
    """

    def __init__(self, device='cuda', batch_size=16, info=None):
        self.device = device
        self.batch_size = batch_size
        self.info = info
        self.model = None

    def fit(self, X, y=None):
        """
        Scikit-Learn requires a fit method. Since Zuna is a pre-trained
        foundation model, we just use this to load the weights into VRAM.
        """
        if self.model is None:
            print(f"Loading pre-trained Zuna MAE to {self.device}...")
            from transformers import AutoModel
            self.model = AutoModel.from_pretrained(
                "mhough/zuna-base", trust_remote_code=True
            ).to(self.device)
            self.model.eval()
        return self

    # ── internal helpers ──────────────────────────────────────────────────────

    def _get_chan_pos(self, n_channels: int) -> torch.Tensor:
        """
        Return float32 tensor of shape [n_channels, 3] with 3D electrode
        positions (metres, MNE head frame).  Falls back to zeros when info
        is absent or the channel counts don't match.
        """
        if self.info is not None and len(self.info['chs']) == n_channels:
            pos = np.array(
                [ch['loc'][:3] for ch in self.info['chs']], dtype=np.float32
            )
        else:
            pos = np.zeros((n_channels, 3), dtype=np.float32)
        return torch.from_numpy(pos)   # [n_channels, 3]

    # ── transform ────────────────────────────────────────────────────────────

    def transform(self, X):
        """
        Passes the numpy epochs through Zuna's encoder and returns
        the compressed 1D feature vectors for the classifier.

        Parameters
        ----------
        X : ndarray of shape (n_epochs, n_channels, n_times)

        Returns
        -------
        embeddings : ndarray of shape (n_epochs, encoder_output_dim)
        """
        if self.model is None:
            self.fit(X)

        n_epochs, n_channels, n_times = X.shape

        # Zuna tokens are fixed-width windows of _TF samples.  Truncate any
        # trailing samples that don't fill a complete window.
        n_times_trunc = (n_times // _TF) * _TF
        if n_times_trunc == 0:
            raise ValueError(
                f"Epoch length {n_times} samples is shorter than tf={_TF}. "
                "Increase tmax-tmin or check the recording sample rate."
            )

        # Channel positions are identical across all epochs — compute once.
        chan_pos = self._get_chan_pos(n_channels)              # [n_ch, 3] float32
        chan_pos_discrete = discretize_chan_pos(               # [n_ch, 3] int64
            chan_pos, _XYZ_EXTREMES, _NUM_BINS
        )

        print(f"Extracting Zuna embeddings for {n_epochs} epochs...")
        all_embeddings = []

        with torch.no_grad():
            for i in range(0, n_epochs, self.batch_size):
                batch_np = X[i : i + self.batch_size, :, :n_times_trunc]

                for ep in range(len(batch_np)):
                    sig = torch.from_numpy(
                        batch_np[ep].astype(np.float32)
                    ) * 1e6  # convert Volts → microvolts  [n_ch, n_times_trunc]
                    sig = (sig - sig.mean(dim=-1, keepdim=True)) / (sig.std(dim=-1, keepdim=True) + 1e-6)

                    # Chop [n_ch, n_times] → [seqlen, tf] tokens and build
                    # the matching positional tensors.
                    # Return order: eeg_r, chan_pos_r, cpd_r, chan_id_r, tc_r, seqlen
                    eeg_r, _, cpd_r, _, tc_r, seqlen = chop_and_reshape_signals(
                        eeg_signal=sig,
                        chan_pos=chan_pos,
                        chan_pos_discrete=chan_pos_discrete,
                        chan_dropout=None,
                        tf=_TF,
                        use_coarse_time="B",
                    )
                    # eeg_r  : [seqlen, tf]
                    # cpd_r  : [seqlen, 3]  int64  (discrete xyz bin indices)
                    # tc_r   : [seqlen, 1]  int64  (coarse time index per token)

                    # Add batch dim (model expects [B, seqlen, ...] with B=1)
                    encoder_input = eeg_r.unsqueeze(0).to(self.device)   # [1, sl, tf]
                    cpd_t = cpd_r.unsqueeze(0).to(self.device)           # [1, sl, 3]
                    tc_t = tc_r.unsqueeze(0).to(self.device)             # [1, sl, 1]
                    seq_lens = torch.tensor(
                        [seqlen], dtype=torch.long, device=self.device
                    )

                    # encode() builds tok_idx = cat(cpd, tc, dim=2) → [1, sl, 4]
                    # for the 4D-RoPE positional encoding.
                    latent = self.model.encode(
                        encoder_input,
                        seq_lens=seq_lens,
                        chan_pos_discrete=cpd_t,
                        t_coarse=tc_t,
                    )
                    # latent: [1, seqlen // downsample_factor, encoder_output_dim]
                    latent_vector = latent.reshape(latent.size(0), -1)   # [1, seqlen * encoder_output_dim]
                    all_embeddings.append(latent_vector.cpu().numpy())

        return np.vstack(all_embeddings)


# --- Quick Test Block ---
if __name__ == "__main__":
    from sklearn.pipeline import Pipeline
    from sklearn.linear_model import LogisticRegression

    # Simulate 100 epochs of 71-channel EEG data (1 second at 256 Hz → 256 pts,
    # divisible by tf=32).  No MNE info → electrode positions default to zeros.
    dummy_epochs = np.random.randn(100, 71, 256).astype(np.float32)
    dummy_labels = np.random.choice(['Face', 'Car'], size=100)

    pipeline = Pipeline([
        ('zuna_features', ZunaEncoder(device='cpu')),
        ('classifier', LogisticRegression(max_iter=1000))
    ])

    print("Testing pipeline fit...")
    pipeline.fit(dummy_epochs, dummy_labels)
    print("Testing pipeline score...")
    score = pipeline.score(dummy_epochs, dummy_labels)
    print(f"Dummy Classification Score: {score:.2f}")
