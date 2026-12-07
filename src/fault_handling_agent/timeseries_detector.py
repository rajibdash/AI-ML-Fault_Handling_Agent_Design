#!/usr/bin/env python3

"""
Author: Rajib Dash
PyTorch LSTM Autoencoder condition detection for noisy time-series Observation Points.

Why this module exists
----------------------
The simplest guard criterion of a condition detection function is a threshold
("temperature > max allowed", Section 5.4.1, Table 1). That is not enough for an
Observation Point whose healthy behaviour is a *pattern over time*, e.g. the drain
current of a power amplifier or the temperature of an optical transceiver: a faulty
waveform can stay within the normal minimum and maximum and still be clearly wrong.

How it works
------------
An autoencoder is a neural network that is trained to reproduce its input through a
narrow "bottleneck". Trained only on normal data, it learns to reproduce normal
sequences well and anything else badly. The reconstruction error (mean squared error
between a window of recent samples and its reproduction) is therefore a measure of how
abnormal the recent behaviour is.

    samples -> sliding window -> normalize -> LSTM encoder -> latent vector
            -> LSTM decoder -> reproduced window -> reconstruction error
            -> guard criterion: error > learned threshold  => Abnormal Condition

`LSTMAutoencoderConditionDetection` is a `ConditionDetection`, so it plugs into the FH
Agent like any other detector; only its guard criterion differs. Its parameters (the
network weights and the threshold) are learned from normal telemetry in the Knowledge
Base by `AIParameterizationFramework.calibrate_timeseries_detectors` (Section 5.5.5).

Because such a detector works on noisy data it occasionally flickers. It should be
combined with a filter (Section 5.4.2) that decides when the Abnormal Condition is
permanent, e.g. `CompositeFilter(LeakyBucketFilter(...), TimeFilter(...))`.
"""

from collections import deque
from typing import Deque, List
import torch  # type: ignore[import-not-found]
import torch.nn as nn  # type: ignore[import-not-found]
from torch.utils.data import DataLoader, TensorDataset  # type: ignore[import-not-found]

from .stereotypes import ConditionDetection


# --- PyTorch LSTM Autoencoder Architecture ---
class LSTMAutoencoder(nn.Module):
    """
    Sequence-to-sequence LSTM Autoencoder for multivariate or univariate
    sensor telemetry reconstruction.

    Structure:
        encoder LSTM   reads the window sample by sample and summarizes it in its last
                       hidden state;
        to_latent      compresses that summary to the latent vector (the bottleneck);
        from_latent    expands the latent vector again;
        decoder LSTM   unrolls the expanded vector over the window length;
        output_layer   maps each decoder state back to a sample.
    """
    def __init__(self, n_features: int = 1, hidden_dim: int = 16, latent_dim: int = 8):
        """
        Args:
            n_features: number of values per sample (1 for a single sensor).
            hidden_dim: size of the LSTM hidden state.
            latent_dim: size of the bottleneck. The smaller it is, the more the
                network must generalize instead of copying its input.
        """
        super().__init__()
        self.encoder = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_dim,
            batch_first=True
        )
        self.to_latent = nn.Linear(hidden_dim, latent_dim)
        self.from_latent = nn.Linear(latent_dim, hidden_dim)
        self.decoder = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )
        self.output_layer = nn.Linear(hidden_dim, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Reproduces a batch of windows.

        Args:
            x: windows of shape (batch, window length, n_features).

        Returns:
            The reproduced windows, of the same shape as `x`.
        """
        # x shape: (batch, seq_len, n_features)
        _, (h_n, _) = self.encoder(x)
        latent = torch.relu(self.to_latent(h_n[-1]))  # (batch, latent_dim)

        # Repeat latent vector across sequence length for reconstruction
        seq_len = x.size(1)
        repeated = torch.relu(self.from_latent(latent)).unsqueeze(1).repeat(1, seq_len, 1)
        decoded, _ = self.decoder(repeated)
        return self.output_layer(decoded)


# --- Specialized ConditionDetection Stereotype (Section 5.4.1) ---
class LSTMAutoencoderConditionDetection(ConditionDetection):
    """
    Replaces static threshold guards with an LSTM Autoencoder reconstruction error
    guard criterion for noisy, fluctuating Observation Points.

    The detector keeps the most recent `window_size` samples. Every new sample shifts
    the window by one; once the window is full and the model is trained, the guard
    criterion is "reconstruction error of the window > `reconstruction_threshold`".
    Until then the value is judged as normal.

    Attributes:
        window_size: number of samples in the sliding window.
        n_features: number of values per sample.
        buffer: the most recent samples.
        mean, std: normalization statistics learned from the normal telemetry.
        reconstruction_threshold: the guard criterion parameter; the AI Framework sets
            it when it trains the detector.
        last_reconstruction_error: the reconstruction error of the latest full window.
        is_trained: True once `train_baseline` has run.
        model: the LSTM Autoencoder.
    """
    def __init__(
        self,
        op_id: str,
        condition_type: str,
        window_size: int = 12,
        n_features: int = 1,
        hidden_dim: int = 16,
        latent_dim: int = 8,
        initial_threshold: float = 0.05
    ):
        """
        Args:
            op_id: the Observation Point this detector observes.
            condition_type: name of the Abnormal Condition it generates.
            window_size: number of consecutive samples judged together. It should
                cover a characteristic part of the normal pattern.
            n_features: number of values per sample.
            hidden_dim: size of the LSTM hidden state.
            latent_dim: size of the autoencoder bottleneck.
            initial_threshold: reconstruction error threshold used until the detector
                is trained (an untrained detector never reports an Abnormal Condition).
        """
        self.window_size = window_size
        self.n_features = n_features
        self.buffer: Deque[List[float]] = deque(maxlen=window_size)

        # Normalization stats learned during training
        self.mean = torch.zeros(n_features, dtype=torch.float32)
        self.std = torch.ones(n_features, dtype=torch.float32)

        # Guard criterion parameter (updatable by AI Framework)
        self.reconstruction_threshold: float = initial_threshold
        self.last_reconstruction_error: float = 0.0
        self.is_trained: bool = False

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = LSTMAutoencoder(n_features, hidden_dim, latent_dim).to(self.device)

        # Pass dynamic guard method into parent ConditionDetection
        super().__init__(op_id=op_id, condition_type=condition_type, guard_fn=self._evaluate_sequence_guard)

    def _to_vector(self, value) -> List[float]:
        """Converts one observed sample (a number, a list/tuple or a tensor) to a list of floats."""
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().reshape(-1).tolist()
        if isinstance(value, (list, tuple)):
            return [float(v) for v in value]
        return [float(value)]

    def _create_sliding_windows(self, data: torch.Tensor) -> torch.Tensor:
        """
        Cuts a series into all windows of `window_size` consecutive samples.

        Args:
            data: the series, of shape (samples, n_features).

        Returns:
            The windows, of shape (samples - window_size + 1, window_size, n_features).
        """
        return torch.stack([
            data[i : i + self.window_size]
            for i in range(len(data) - self.window_size + 1)
        ])

    def train_baseline(
        self,
        normal_telemetry,
        epochs: int = 35,
        batch_size: int = 32,
        lr: float = 1e-3,
        threshold_percentile: float = 98.5
    ) -> float:
        """
        Trains the LSTM Autoencoder on normal operational telemetry and sets
        the guard criterion threshold from the reconstruction error distribution.

        Steps:
            1. normalize the telemetry to zero mean and unit variance (the statistics
               are kept for use at run time);
            2. cut it into sliding windows;
            3. train the autoencoder to reproduce the windows;
            4. compute the reconstruction error of every training window and set the
               threshold at the given percentile, so that only the most unusual
               `100 - threshold_percentile` percent of normal windows exceed it.

        Args:
            normal_telemetry: samples recorded during normal operation, as a sequence
                of numbers (one sensor) or of vectors (several features). It must hold
                at least `window_size` samples.
            epochs: number of passes over the training windows.
            batch_size: number of windows per training step.
            lr: learning rate of the Adam optimizer.
            threshold_percentile: percentile (0..100) of the training reconstruction
                errors that becomes the guard threshold.

        Returns:
            The learned reconstruction error threshold.
        """
        arr = torch.as_tensor(normal_telemetry, dtype=torch.float32)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)

        self.mean = arr.mean(dim=0)
        data_std = arr.std(dim=0, unbiased=False)
        self.std = torch.where(data_std < 1e-6, 1.0, data_std)
        norm_arr = (arr - self.mean) / self.std

        windows = self._create_sliding_windows(norm_arr)
        dataset = TensorDataset(windows)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        criterion = nn.MSELoss()

        self.model.train()
        for _ in range(epochs):
            for (batch_x,) in loader:
                batch_x = batch_x.to(self.device)
                optimizer.zero_grad()
                recon = self.model(batch_x)
                loss = criterion(recon, batch_x)
                loss.backward()
                optimizer.step()

        # Compute baseline reconstruction errors to set dynamic guard threshold
        self.model.eval()
        with torch.no_grad():
            all_x = windows.to(self.device)
            all_recon = self.model(all_x)
            mse_per_window = torch.mean((all_x - all_recon) ** 2, dim=(1, 2))

        quantile = min(max(threshold_percentile / 100.0, 0.0), 1.0)
        self.reconstruction_threshold = float(torch.quantile(mse_per_window, quantile).item())
        self.is_trained = True
        return self.reconstruction_threshold

    def _evaluate_sequence_guard(self, current_value) -> bool:
        """
        Appends incoming sensor sample to the sliding window and checks if
        LSTM reconstruction MSE exceeds the learned guard criterion.

        This is the guard criterion of the detector. Note that it has a side effect:
        every call consumes one sample, so it must be called exactly once per sample.

        Args:
            current_value: the newly observed sample.

        Returns:
            True if the recent window is abnormal; False if it is normal, if the
            window is not yet full, or if the detector is not trained.
        """
        vec = self._to_vector(current_value)
        self.buffer.append(vec)

        # Wait until sliding window buffer is full before evaluating
        if len(self.buffer) < self.window_size or not self.is_trained:
            return False

        seq = torch.tensor(list(self.buffer), dtype=torch.float32)
        norm_seq = (seq - self.mean) / self.std
        tensor_in = norm_seq.unsqueeze(0).to(self.device)

        self.model.eval()
        with torch.no_grad():
            recon = self.model(tensor_in)
            mse = float(torch.mean((tensor_in - recon) ** 2).item())

        self.last_reconstruction_error = mse
        return mse > self.reconstruction_threshold
