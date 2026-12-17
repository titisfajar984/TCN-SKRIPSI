"""
Arsitektur model TCN (Temporal Convolutional Network) untuk prediksi harga komoditas.
Diekspor otomatis dari notebook skripsi.
"""
import torch
import torch.nn as nn


class CausalConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size,
                               padding=self.padding, dilation=dilation)

    def forward(self, x):
        out = self.conv(x)
        return out[:, :, :x.size(2)]


class TCNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation, dropout=0.2):
        super().__init__()
        self.conv1 = CausalConv1d(in_channels, out_channels, kernel_size, dilation)
        self.conv2 = CausalConv1d(out_channels, out_channels, kernel_size, dilation)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.residual = (nn.Conv1d(in_channels, out_channels, 1)
                          if in_channels != out_channels else nn.Identity())

    def forward(self, x):
        res = self.residual(x)
        out = self.dropout(self.relu(self.bn1(self.conv1(x))))
        out = self.dropout(self.relu(self.bn2(self.conv2(out))))
        return self.relu(out + res)


class TCNModel(nn.Module):
    def __init__(self, num_features, output_window, num_filters=64, kernel_size=3,
                 num_layers=3, dropout=0.2, dilation_base=2):
        super().__init__()
        layers, in_ch = [], num_features
        for i in range(num_layers):
            layers.append(TCNBlock(in_ch, num_filters, kernel_size, dilation_base ** i, dropout))
            in_ch = num_filters
        self.tcn = nn.Sequential(*layers)
        self.fc = nn.Linear(num_filters, output_window)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        out = self.tcn(x)
        return self.fc(out[:, :, -1])
