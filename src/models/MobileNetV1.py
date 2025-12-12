import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.transforms as T


class MobileNetV1(nn.Module):
    def __init__(self,feature, num_classes, sr, n_fft, hop_length, n_mels, n_mfcc):
        super(MobileNetV1, self).__init__()

        if feature == 'spec':
            self.feature = T.Spectrogram(n_fft=n_fft, win_length=n_fft, hop_length=hop_length, power=None)
        elif feature == 'mel':
            self.feature = T.MelSpectrogram(sample_rate=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels, f_min=0, f_max=None)
        elif feature == 'mfcc':
            self.feature = T.MFCC(sample_rate=sr, n_mfcc=n_mfcc, log_mels=True,melkwargs={'n_fft': n_fft, 'hop_length': hop_length, 'n_mels': n_mels})
        else:
            raise ValueError("Invalid feature type")

        # 初始卷积层
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        # 深度可分离卷积层
        self.dwconv2 = self._make_dwconv(32, 64)
        self.dwconv3 = self._make_dwconv(64, 128)
        self.dwconv4 = self._make_dwconv(128, 128)
        self.dwconv5 = self._make_dwconv(128, 256)
        self.dwconv6 = self._make_dwconv(256, 256)
        self.dwconv7 = self._make_dwconv(256, 512)

        # 逐步卷积，每个方向有 2 个输出通道
        self.dwconv8 = self._make_dwconv(512, 512)
        self.dwconv9 = self._make_dwconv(512, 512)
        self.dwconv10 = self._make_dwconv(512, 1024)
        self.dwconv11 = self._make_dwconv(1024, 1024)


        # 最后的全连接层
        self.fc = nn.Linear(1024, num_classes)

    def _make_dwconv(self, in_channels, out_channels, stride=2):
        return nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=stride, padding=1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x = self.feature(x)
        if x.is_complex():
            x = x.abs()
        x = x.float()

        x = self.conv(x)

        x = self.dwconv2(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.dwconv3(x)
        x = self.dwconv4(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.dwconv5(x)
        x = self.dwconv6(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.dwconv7(x)
        x = self.dwconv8(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.dwconv9(x)
        x = self.dwconv10(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.dwconv11(x)
        # 平均池化
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = x.view(x.size(0), -1)  # 展平

        x = self.fc(x)  # 最后的全连接层
        return x
