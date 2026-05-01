from Power_GCN import PowerGCN
import math
import torch
from torch import nn
from torch import Tensor
from einops.layers.torch import Rearrange
from einops import rearrange
import torch.nn.functional as F
import numpy as np


class GCWNet(nn.Module):
    def __init__(self, n_classes=4, in_filters=1, in_chans=22, in_samples=1125, out_channels=22, groups=2, dropout=0.3,
                 C_filters=32, T_filters=32, head=4, depth=14):
        super(GCWNet, self).__init__()

        # Define the first block: Channel convolutional block
        self.block1 = ChanConvBlock(in_channels=in_filters, out_channels=out_channels, groups=groups, dropout=dropout)

        # Define the second block: Temporal convolution block
        self.block2 = TemporalConv(out_filters=out_channels, C_filters=C_filters, T_filters=T_filters, head=head, depth=depth)

        # Define the multi-layer perceptron (MLP) for classification after feature extraction
        self.mlp = nn.Sequential(
            LinearWithConstraint(3200, 1280, max_norm=0.6),
            nn.ReLU(),
            nn.Dropout(0.3),
            LinearWithConstraint(1280, 256, max_norm=0.6),
            nn.ReLU(),
            nn.Dropout(0.3),
            LinearWithConstraint(256, n_classes, max_norm=0.6)
        )

    def forward(self, x):
        # Apply the first convolution block (channel feature extraction)
        x = self.block1(x)
        # x = [ B, D, C, T ] to x = [ B, D, T ]
        x = x[:, :, -1, :]
        # Apply the second convolution block (temporal feature extraction)
        x = self.block2(x)

        # Reshape the output to prepare for MLP
        batch_size = x.shape[0]
        out = x.reshape(batch_size, -1)

        # Convert the output from NumPy array to a tensor if necessary (though typically the input is a tensor)
        if isinstance(out, np.ndarray):
            out = torch.from_numpy(out).float().cuda()  # Ensure tensor is on GPU

        # Pass through the MLP for classification
        out = self.mlp(out)

        # Apply softmax for probability distribution over the classes
        y_out = F.softmax(out, dim=1)

        return y_out, out


class ChanConvBlock(nn.Module):
    def __init__(self, in_channels=1, out_channels=22, groups=2, dropout=0.3):
        super(ChanConvBlock, self).__init__()

        # Convolutional layer for feature extraction with kernel (3,1) and padding (1,0), out_channels = EEG_channels
        self.conv = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=(3, 1), padding=(1, 0))

        # Batch normalization layer for stabilizing learning after the first convolution
        self.bn1 = nn.BatchNorm2d(out_channels)

        # PowerGCN layer (could involve graph-based feature transformation) For EEG_channels
        self.PowerGCN = PowerGCN(units=out_channels, activation='elu')

        self.dropout = nn.Dropout(dropout)

        # Depthwise convolution layer for applying convolutions separately to each channel (22 channels in this case)
        self.depthwise_conv = nn.Conv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=(22, 1), groups=groups, bias=False)

        self.bn2 = nn.BatchNorm2d(out_channels)

        self.elu = nn.ELU()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn1(x)
        x = self.PowerGCN(x)
        x = self.dropout(x)
        x = self.depthwise_conv(x)
        x = self.bn2(x)
        x = self.elu(x)
        return x


class TemporalConv(nn.Module):
    def __init__(self, out_filters=22, C_filters=32, T_filters=32, GSWConv_filter=64, head=4, depth=14):
        super(TemporalConv, self).__init__()

        # Number of input filters (output from the previous layer)
        self.in_ch = out_filters

        # Filters for Channel and Temporal convolutions
        self.C_filters = C_filters
        self.T_filters = T_filters

        # Size of the GSWConv filter
        self.filter_size = GSWConv_filter

        # Number of attention heads and depth for the transformer encoder, Embedding size for temporal features
        self.head = head
        self.depth = depth
        self.emb_size = T_filters * 5

        # Define the frequency ranges for each frequency band
        self.len_freq = {
            "delta": [0, 4],
            "theta": [4, 8],
            "alpha": [8, 14],
            "beta": [14, 30],
            "gamma": [30, 45]
        }

        # Initialize a separate GSWConv module for each frequency band
        self.GSWConv_delta = GSWConv(self.len_freq["delta"][0], self.len_freq["delta"][1],
                                     self.len_freq["delta"][1] - self.len_freq["delta"][0], self.filter_size)
        self.GSWConv_theta = GSWConv(self.len_freq["theta"][0], self.len_freq["theta"][1],
                                     self.len_freq["theta"][1] - self.len_freq["theta"][0], self.filter_size)
        self.GSWConv_alpha = GSWConv(self.len_freq["alpha"][0], self.len_freq["alpha"][1],
                                     self.len_freq["alpha"][1] - self.len_freq["alpha"][0], self.filter_size)
        self.GSWConv_beta = GSWConv(self.len_freq["beta"][0], self.len_freq["beta"][1],
                                    self.len_freq["beta"][1] - self.len_freq["beta"][0], self.filter_size)
        self.GSWConv_gamma = GSWConv(self.len_freq["gamma"][0], self.len_freq["gamma"][1],
                                     self.len_freq["gamma"][1] - self.len_freq["gamma"][0], self.filter_size)

        # List of TimeConvs for each frequency band
        self.TimeConv = nn.ModuleList([
            TimeConv(self.in_ch, self.C_filters, self.T_filters, self.len_freq[band][1] - self.len_freq[band][0])
            for band in ["delta", "theta", "alpha", "beta", "gamma"]
        ])

        # Rearranging the output into a suitable format for the transformer encoder
        self.projection = nn.Sequential(Rearrange('b e (h) (w) -> b (h w) e'))

        # Transformer encoder to process temporal information with multi-head attention
        self.trans = TransformerEncoder(self.head, self.depth, self.emb_size)

    def forward(self, x):
        # Get the shape of the input: (batch_size, channels, time_steps, features)
        batch_size, ch_ft, tp = x.shape
        out = torch.reshape(x, (batch_size * ch_ft, 1, -1))  # (batch_size * ch_ft, 1, -1)
        delta_feat = self.GSWConv_delta(out).view(batch_size, ch_ft, self.len_freq["delta"][1] - self.len_freq["delta"][0], -1)
        delta_feat = self.TimeConv[0](delta_feat)

        theta_feat = self.GSWConv_theta(out).view(batch_size, ch_ft, self.len_freq["theta"][1] - self.len_freq["theta"][0], -1)
        theta_feat = self.TimeConv[1](theta_feat)

        alpha_feat = self.GSWConv_alpha(out).view(batch_size, ch_ft, self.len_freq["alpha"][1] - self.len_freq["alpha"][0], -1)
        alpha_feat = self.TimeConv[2](alpha_feat)

        beta_feat = self.GSWConv_beta(out).view(batch_size, ch_ft, self.len_freq["beta"][1] - self.len_freq["beta"][0], -1)
        beta_feat = self.TimeConv[3](beta_feat)

        gamma_feat = self.GSWConv_gamma(out).view(batch_size, ch_ft,self.len_freq["gamma"][1] - self.len_freq["gamma"][0], -1)
        gamma_feat = self.TimeConv[4](gamma_feat)

        # Concatenate the features from all frequency bands
        local_feat = torch.cat([delta_feat, theta_feat, alpha_feat, beta_feat, gamma_feat], dim=1)

        # Rearrange the concatenated features for transformer processing
        x = self.projection(local_feat)
        out = self.trans(x)

        return out


class GSWConv(nn.Module):
    def __init__(self, first_freq, last_freq, filter_n, kernel_size, in_channels=1):
        super(GSWConv, self).__init__()
        # Initialize frequency range, filter parameters, and kernel size
        self.first_freq = first_freq
        self.last_freq = last_freq
        self.kernel_size = kernel_size
        self.num_kernels = filter_n  # Number of kernels (equivalent to N in the paper)

        # Generate a frequency range from first_freq to last_freq (scaled)
        freq_range = [float(x / 100) for x in range(first_freq + 1, last_freq + 1)]
        self.frequency_range = nn.parameter.Parameter(
            torch.tensor(freq_range).view(-1, 1))
        self.scale_param = nn.Parameter(torch.tensor(5.00))
        self.wavelet_scale = nn.Parameter(
            torch.ones(self.num_kernels, 1))  # Parameter for scaling the wavelet filter (a)

        # Batch normalization for the filter outputs
        self.batch_norm = nn.BatchNorm1d(self.num_kernels)

    def forward(self, electrode_signal):
        device = electrode_signal.device
        M = self.kernel_size

        time_steps = (torch.arange(0, M) - (M - 1.0) / 2).to(device)
        sigma = self.wavelet_scale * (2.5 * self.scale_param) / (
                    torch.clamp(self.frequency_range, min=1e-7) * 2 * math.pi)

        gaussian_wavelet = torch.cos(self.scale_param * time_steps / sigma) * (
                    1 / torch.sqrt(2 * torch.tensor(math.pi))) * torch.exp(-0.5 * (time_steps / sigma) ** 2)

        normalized_wavelet = (torch.sqrt(1 / sigma) * gaussian_wavelet)

        wavelet_filter = normalized_wavelet
        self.filters = wavelet_filter.view(self.num_kernels, 1, self.kernel_size)

        convolved_output = F.conv1d(electrode_signal, self.filters, stride=1, padding=(self.kernel_size - 1) // 2,
                                    dilation=1, bias=None, groups=1)

        output = self.batch_norm(convolved_output)

        return output

class TimeConv(nn.Module):
    def __init__(self, in_ch, C_filters, T_filters, n_freq):
        super(TimeConv, self).__init__()
        self.Conv_0 = nn.Sequential(
            nn.Conv2d(in_ch, C_filters, kernel_size=(n_freq, 1), stride=(1, 1)),  # Frequency domain filter
            nn.BatchNorm2d(C_filters),
            nn.ELU(),
            nn.Dropout(0.25)
        )
        self.Conv_1 = nn.Sequential(
            nn.Conv2d(C_filters, T_filters, kernel_size=(1, 32), padding=(0, 16)),  # Temporal filter
            nn.BatchNorm2d(T_filters),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(0.25)
        )

        self.Conv_2 = nn.Sequential(
            nn.Conv2d(T_filters, T_filters, kernel_size=(1, 16), padding=(0, 8)),  # Temporal filter
            nn.BatchNorm2d(T_filters),
            nn.ELU(),
            nn.AvgPool2d((1, 7)),
            nn.Dropout(0.25)
        )

    def forward(self, x):
        # Pass the input through the sequence of convolutional blocks
        out = self.Conv_0(x)
        out = self.Conv_1(out)
        out = self.Conv_2(out)
        return out

class MultiHeadAttention(nn.Module):
    def __init__(self, emb_size, num_heads, dropout):
        super().__init__()
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.keys = nn.Linear(emb_size, emb_size)
        self.queries = nn.Linear(emb_size, emb_size)
        self.values = nn.Linear(emb_size, emb_size)
        self.att_drop = nn.Dropout(dropout)
        self.projection = nn.Linear(emb_size, emb_size)

    def forward(self, x: Tensor, mask: Tensor = None) -> Tensor:
        queries = rearrange(self.queries(x), "b n (h d) -> b h n d", h=self.num_heads)
        keys = rearrange(self.keys(x), "b n (h d) -> b h n d", h=self.num_heads)
        values = rearrange(self.values(x), "b n (h d) -> b h n d", h=self.num_heads)

        energy = torch.einsum('bhqd, bhkd -> bhqk', queries, keys)  # Attention energy
        if mask is not None:
            fill_value = torch.finfo(torch.float32).min
            energy.mask_fill(~mask, fill_value)

        scaling = self.emb_size ** (1 / 2)
        att = F.softmax(energy / scaling, dim=-1)
        att = self.att_drop(att)

        out = torch.einsum('bhal, bhlv -> bhav ', att, values)
        out = rearrange(out, "b h n d -> b n (h d)")
        out = self.projection(out)
        return out


class ResidualAdd(nn.Module):
    def __init__(self, fn, emb_size, drop_p):
        super().__init__()
        self.fn = fn
        self.drop = nn.Dropout(drop_p)
        self.layernorm = nn.LayerNorm(emb_size)

    def forward(self, x, **kwargs):
        x_input = x
        res = self.fn(x, **kwargs)
        out = self.layernorm(self.drop(res) + x_input)  # Residual connection with LayerNorm
        return out
class TransformerEncoderBlock(nn.Sequential):
    def __init__(self, emb_size, num_heads=2, drop_p=0.5):
        super().__init__(
            ResidualAdd(nn.Sequential(
                MultiHeadAttention(emb_size, num_heads, drop_p),
            ), emb_size, drop_p),
        )

class TransformerEncoder(nn.Sequential):
    def __init__(self, heads, depth, emb_size):
        super().__init__(*[TransformerEncoderBlock(emb_size, heads) for _ in range(depth)])


class LinearWithConstraint(nn.Linear):
    def __init__(self, *config, max_norm=0.6, **kwconfig):
        self.max_norm = max_norm
        super(LinearWithConstraint, self).__init__(*config, **kwconfig)

    def forward(self, x):
        self.weight.data = torch.renorm(
            self.weight.data, p=2, dim=0, maxnorm=self.max_norm
        )
        return super(LinearWithConstraint, self).forward(x)
