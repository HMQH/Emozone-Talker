"""CIT-AE main_scalar temporal AU encoder and ablation modes."""
import torch
from torch import nn
from torch.nn import functional as F


class TemporalAUEncoder(nn.Module):
    architecture = 'main_scalar'

    def __init__(self, window=8, d_model=64, mode='shared', hidden=128,
                 shared_dim=64):
        super().__init__()
        if window < 2 or window % 2:
            raise ValueError('window must be even and >=2')
        if mode not in ('mean', 'filter', 'shared'):
            raise ValueError('Unknown temporal mode')
        self.window, self.mode = int(window), mode
        if mode != 'mean':
            self.temporal = nn.Conv1d(5, 5, self.window, groups=5, bias=True)
            self.reset_temporal_identity()
        if mode == 'shared':
            self.shared_encoder = nn.Sequential(
                nn.Linear(5, hidden), nn.ReLU(), nn.LayerNorm(hidden),
                nn.Linear(hidden, shared_dim), nn.ReLU(), nn.LayerNorm(shared_dim))
            self.token_adapter = nn.Linear(shared_dim, 5 * d_model)
            self.d_model = d_model

    @torch.no_grad()
    def reset_temporal_identity(self):
        if self.mode == 'mean':
            return
        self.temporal.weight.zero_()
        self.temporal.bias.zero_()
        self.temporal.weight[:, 0, self.window // 2] = 1.0

    def features(self, window):
        if window.ndim != 3 or tuple(window.shape[1:]) != (self.window, 5):
            raise ValueError('Expected AU window[B,T,5] with configured T')
        if self.mode == 'mean':
            return window.mean(dim=1)
        x = window.transpose(1, 2)
        left = self.window // 2
        padded = F.pad(x, (left, self.window - 1 - left), mode='replicate')
        response = self.temporal(padded)
        return response[:, :, self.window // 2]

    def forward(self, window):
        if self.mode != 'shared':
            raise RuntimeError('Use features() for mean/filter modes')
        filtered = self.features(window)
        shared = self.shared_encoder(filtered)
        slots = self.token_adapter(shared).reshape(window.shape[0], 5, self.d_model)
        return slots, shared, filtered
