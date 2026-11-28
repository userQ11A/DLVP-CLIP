"""High-low frequency decomposition (HFD) used by the released model."""
import torch
from torch import nn
from torch.nn import functional as F
from .wavelet import DWT_2D, IDWT_2D


class HighLowFusionBlock(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()

        # 低频分支
        self.low_branch = nn.Sequential(
            # nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(embed_dim, embed_dim, 1),
            # nn.ReLU(),
            # nn.Conv2d(embed_dim // 16, embed_dim, 1),
            # nn.Sigmoid()
        )

        # 高频分支
        self.high_branch = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, 3, padding=1)
            # nn.ReLU(),
            # nn.Conv2d(embed_dim, embed_dim, 3, padding=1)
        )

        # 动态权重
        # self.alpha = nn.Parameter(torch.tensor(1.0))
        # self.beta = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        # 低频路径
        low = F.avg_pool2d(x, x.shape[2:])
        low_up = F.interpolate(low, size=x.shape[2:], mode='bilinear')
        low_attn = self.low_branch(x)

        # 高频路径
        high = x - low_up
        high_feat = self.high_branch(high)

        # 动态融合
        return high_feat + low_attn

class HighLowFrequencyDecomposition(nn.Module):
    def __init__(self):
        super().__init__()
        self.high_low_blocks = nn.ModuleList([
            HighLowFusionBlock(embed_dim=768) for _ in range(4)
        ])
        self.input_projection = nn.Linear(1024, 768)
        self.frequency_processor = WaveletFrequencyProcessor(768, 'haar')

    def forward(self, patch_tokens):
        outputs = []
        for tokens in patch_tokens:
            features = self.input_projection(tokens[:, 1:, :])
            batch, length, channels = features.shape
            side = int(length ** 0.5)
            if side * side != length:
                raise ValueError('HFD requires a square patch grid.')
            spatial = features.reshape(batch, side, side, channels).permute(0, 3, 1, 2)
            fused = self.frequency_processor(spatial) + spatial
            fused = fused.permute(0, 2, 3, 1).reshape(batch, length, channels)
            outputs.append(fused / fused.norm(dim=-1, keepdim=True))
        return outputs

class WaveletFrequencyProcessor(nn.Module):
    def __init__(self, in_channels, wave):
        super(WaveletFrequencyProcessor, self).__init__()
        self.dwt = DWT_2D(wave)
        self.convh1 = nn.Conv2d(in_channels * 3, in_channels, kernel_size=1, stride=1, padding=0, bias=True)
        self.convh2 = nn.Conv2d(in_channels, in_channels* 3, kernel_size=1, stride=1, padding=0, bias=True)
        self.convl = nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0, bias=True)

        self.idwt = IDWT_2D(wave)

    def forward(self, x1):
        orig_h, orig_w = x1.shape[2:]

        pad_h = (2 - orig_h % 2) % 2  # 保证是0或1
        pad_w = (2 - orig_w % 2) % 2

        x_pad = F.pad(x1, (0, pad_w, 0, pad_h), mode='replicate')  # (left, right, top, bottom)

        x_dwt = self.dwt(x_pad)
        c = x1.shape[1]
        ll, lh, hl, hh = x_dwt.split(c, 1)

        high = torch.cat([lh, hl, hh], 1)
        high1 = self.convh2(self.convh1(high))

        low = self.convl(ll)

        out = torch.cat((low, high1), 1)
        out_idwt = self.idwt(out)

        result = out_idwt[:, :, :orig_h, :orig_w]

        return result
