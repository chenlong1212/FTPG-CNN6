import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.transforms as T

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super(InvertedResidual, self).__init__()

        hidden_dim = int(in_channels * expand_ratio)  # 扩展后的通道数

        # 倒残差模块的结构
        self.use_res_connect = stride == 1 and in_channels == out_channels

        # 定义模块中的层
        self.conv = nn.Sequential(
            # 1x1卷积，扩展通道数
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),

            # 3x3深度可分离卷积
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),

            # 1x1卷积，压缩通道数
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)  # 残差连接
        else:
            return self.conv(x)

class MobileNetV2(nn.Module):
    def __init__(self,feature, num_classes, sr, n_fft, hop_length, n_mels, n_mfcc):
        super(MobileNetV2, self).__init__()

        if feature == 'spec':
            self.feature = T.Spectrogram(n_fft=n_fft, win_length=n_fft, hop_length=hop_length, power=None)
        elif feature == 'mel':
            self.feature = T.MelSpectrogram(sample_rate=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels, f_min=0,
                                            f_max=None)
        elif feature == 'mfcc':
            self.feature = T.MFCC(sample_rate=sr, n_mfcc=n_mfcc, log_mels=True,
                                  melkwargs={'n_fft': n_fft, 'hop_length': hop_length, 'n_mels': n_mels})
        else:
            raise ValueError("Invalid feature type")

        # 初始卷积层
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )


        # 定义倒残差模块
        self.block1 = InvertedResidual(32, 16, stride=1, expand_ratio=1)
        self.block2 = InvertedResidual(16, 24, stride=2, expand_ratio=6)
        self.block3 = InvertedResidual(24, 24, stride=1, expand_ratio=6)
        self.block4 = InvertedResidual(24, 32, stride=2, expand_ratio=6)
        self.block5 = InvertedResidual(32, 32, stride=1, expand_ratio=6)
        self.block6 = InvertedResidual(32, 64, stride=2, expand_ratio=6)
        self.block7 = InvertedResidual(64, 64, stride=1, expand_ratio=6)
        self.block8 = InvertedResidual(64, 96, stride=1, expand_ratio=6)
        self.block9 = InvertedResidual(96, 96, stride=1, expand_ratio=6)
        self.block10 = InvertedResidual(96, 160, stride=2, expand_ratio=6)
        self.block11 = InvertedResidual(160, 160, stride=1, expand_ratio=6)
        self.block12 = InvertedResidual(160, 320, stride=1, expand_ratio=6)

        # 最后的卷积层
        self.conv2 = nn.Sequential(
            nn.Conv2d(320, 320, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(320),
            nn.ReLU(inplace=True)
        )

        # 分类层
        self.fc = nn.Sequential(
            nn.Linear(320, 16),
            nn.Dropout(0.5),  # 添加 Dropout
            nn.ReLU(),
            nn.Linear(16, num_classes)
        )

    def forward(self, x):
        x = self.feature(x)
        if x.is_complex():
            x = x.abs()
        x = x.float()

        x = self.conv(x)

        # 前向传播通过倒残差块
        x = self.block1(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.block2(x)
        x = self.block3(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.block4(x)
        x = self.block5(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.block6(x)
        x = self.block7(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.block8(x)
        x = self.block9(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.block10(x)
        x = self.block11(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.block12(x)

        x = self.conv2(x)
        x = F.adaptive_avg_pool2d(x, (1, 1))

        # 展平并分类
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x