#!/usr/bin/env python3

from collections import deque
from typing import Deque, List, Optional
import torch  # type: ignore[import-not-found]
import torch.nn as nn  # type: ignore[import-not-found]
from torch.utils.data import DataLoader, TensorDataset  # type: ignore[import-not-found]

from models import ObservationPoint
from stereotypes import ConditionDetection

# --- PyTorch LSTM Autoencoder Architecture ---
class LSTMAutoencoder(nn.Module):
    """
    Sequence-to-sequence LSTM Autoencoder for multivariate or univariate
    sensor telemetry reconstruction.
    """
    def __init__(self, n_features: int = 1, hidden_dim: int = 16, latent_dim: int = 8):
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
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().reshape(-1).tolist()
        if isinstance(value, (list, tuple)):
            return [float(v) for v in value]
        return [float(value)]

    def _create_sliding_windows(self, data: torch.Tensor) -> torch.Tensor:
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