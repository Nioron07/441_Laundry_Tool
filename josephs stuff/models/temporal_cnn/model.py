"""The temporal CNN itself: the network, built by hand from torch modules.

Everything around it (data, loss, training loop, validation, search) is in
src/josephs_stuff/cnn.py; train.py and search.py build this class through cnn.build().

Design (the plan's "Temporal CNN" section; residual blocks as in Bai, Kolter and Koltun (2018),
"An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling",
arXiv:1803.01271, section 3.4):

  1. History encoder: convolutions over the 9 history steps (2 channels: washers, dryers). The
     history vector is the stack's output at the last step, the origin: the one position that has
     seen all 9 values.
  2. Forecast timeline: a 143-step sequence in which every step holds its own `future` features,
     the history vector and the hall embedding. Convolutions along it give 2 values per step.
  3. Each stack is made of residual blocks. One block: two convolutions with weight normalisation,
     each followed by ReLU and spatial dropout, plus a residual connection: the block's input x is
     added to the convolutions' output F(x) (through a 1x1 convolution when the channel counts
     differ) and the block returns ReLU(x + F(x)), the paper's equation 3. Block i uses dilation
     2**i. These are residual connections, not skip connections: the paper has "no skip
     connections across layers", and neither has this network.
  4. Padding is on the left only, with the right end trimmed, so no step sees later steps
     (the paper's causal convolutions, section 3.2).
  5. On the timeline the history vector and the hall embedding are repeated along the 143 steps
     and concatenated with `future` along the channel axis.
  6. The output layer is a 1x1 convolution with no activation.
"""
import torch
from torch import nn
from torch.nn.utils.parametrizations import weight_norm
from collections import OrderedDict

class ResidualBlock(nn.Module):
    def __init__(self, in_, out, kernel_size, dilation, dropout):
        super().__init__()

        self.padding = (kernel_size - 1) * dilation

        self.wn_dcc_1 = weight_norm(nn.Conv1d(in_, out, kernel_size, dilation=dilation, padding=self.padding))
        self.wn_dcc_2 = weight_norm(nn.Conv1d(out, out, kernel_size, dilation=dilation, padding=self.padding))

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout1d(dropout)
        
        self.conv1x1 = nn.Conv1d(in_, out, 1) if in_ != out else None

    def forward(self, x):
        y = self.wn_dcc_1(x)[:, :, :-self.padding]
        y = self.relu(y)
        y = self.dropout(y)

        y = self.wn_dcc_2(y)[:, :, :-self.padding]
        y = self.relu(y)
        y = self.dropout(y)

        res = x if self.conv1x1 is None else self.conv1x1(x)
    
        return self.relu(res + y)

class TemporalCNN(nn.Module):
    def __init__(self, n_halls: int, n_future: int, channels: int, kernel_size: int, dropout: float,
                 hall_embedding: int, history_levels: int, timeline_levels: int):
        """
        n_halls           number of hall codes (the size of the hall embedding table)
        n_future          number of rows in `future` (23)
        channels          filters per convolution                      (searched)
        kernel_size       time steps one filter covers                 (searched)
        dropout           share of activations zeroed in training      (searched)
        hall_embedding    length of the learned vector per hall        (searched)
        history_levels    residual blocks in the history encoder; enough for it to see all 9 steps
        timeline_levels   residual blocks in the forecast timeline; enough for it to see all 143 steps
        """
        super().__init__()

        history_stack = []
        for i in range(history_levels):
            c_0 = channels if i != 0 else 2
            dialation = 2**i
            
            history_stack.append(ResidualBlock(c_0, channels, kernel_size, dialation, dropout))

        timeline_stack = []
        for i in range(timeline_levels):
            c_0 = channels if i != 0 else 23 + channels + hall_embedding
            dialation = 2**i
            
            timeline_stack.append(ResidualBlock(c_0, channels, kernel_size, dialation, dropout))
            
        self.history_stack = nn.ModuleList(history_stack)
        self.hall_embedding = nn.Embedding(n_halls, hall_embedding)
        self.timeline_stack = nn.ModuleList(timeline_stack)
        self.conv1x1 = nn.Conv1d(channels, 2, 1)

    def forward(self, history: torch.Tensor, hall: torch.Tensor, future: torch.Tensor) -> torch.Tensor:
        """
        history  [B, 2, 9]     fraction of washers / dryers free at the 9 marks ending at the origin, oldest first
        hall     [B] int64     hall code
        future   [B, 23, 143]  known-in-advance features of each forecast step
        returns  [B, 2, 143]   forecast fraction of washers / dryers free at each step (no activation)
        """

        history = self.history_stack(history)[:, :, -1][:, :, None].expand(-1, -1, 143)
        hall = self.hall_embedding(hall)[:, :, None].expand(-1, -1, 143)
        joined = torch.cat([history, hall, future], dim=1)

        joined = self.timeline_stack(joined)
        joined = self.conv1x1(joined)
        
        raise joined
