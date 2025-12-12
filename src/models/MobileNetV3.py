import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.transforms as T

class HSwish(nn.Module):
    def forward(self, x):
        return x * F.relu6(x + 3) / 6

# 定义SE模块（Squeeze-and-Excitation）
class SEBlock(nn.Module):
    def __init__(self, in_channels, reduction=4):
        super(SEBlock, self).__init__()
        self.fc1 = nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1)
        self.fc2 = nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1)

    def forward(self, x):
        # Squeeze阶段：全局平均池化
        z = F.adaptive_avg_pool2d(x, 1)
        z = F.relu(self.fc1(z))
        z = torch.sigmoid(self.fc2(z))
        return x * z

# 定义倒残差模块（Inverted Residual Block with SE and H-Swish）
class InvertedResidualV3(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio, use_se):
        super(InvertedResidualV3, self).__init__()

        hidden_dim = int(in_channels * expand_ratio)  # 扩展后的通道数
        self.use_res_connect = stride == 1 and in_channels == out_channels

        # 定义倒残差模块的层
        self.conv = nn.Sequential(
            # 1x1卷积，扩展通道数
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            HSwish(),

            # 3x3深度可分离卷积
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            HSwish(),

            # 1x1卷积，压缩通道数
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(out_channels),

            # 可选的SE模块
            SEBlock(out_channels) if use_se else nn.Identity()
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)  # 残差连接
        else:
            return self.conv(x)

class MobileNetV3L(nn.Module):
    def __init__(self,feature, num_classes, sr, n_fft, hop_length, n_mels, n_mfcc):
        super(MobileNetV3L, self).__init__()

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

        # 第一个卷积层
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)

        # 定义倒残差模块
        self.block1 = InvertedResidualV3(16, 16, stride=1, expand_ratio=1, use_se=False)
        self.block2 = InvertedResidualV3(16, 24, stride=2, expand_ratio=4, use_se=False)
        self.block3 = InvertedResidualV3(24, 24, stride=1, expand_ratio=3, use_se=False)
        self.block4 = InvertedResidualV3(24, 40, stride=2, expand_ratio=3, use_se=True)
        self.block5 = InvertedResidualV3(40, 40, stride=1, expand_ratio=3, use_se=True)
        self.block6 = InvertedResidualV3(40, 80, stride=2, expand_ratio=6, use_se=False)
        self.block7 = InvertedResidualV3(80, 80, stride=1, expand_ratio=2.5, use_se=False)
        self.block8 = InvertedResidualV3(80, 112, stride=1, expand_ratio=6, use_se=True)
        self.block9 = InvertedResidualV3(112, 112, stride=1, expand_ratio=6, use_se=True)
        self.block10 = InvertedResidualV3(112, 160, stride=2, expand_ratio=6, use_se=True)
        self.block11 = InvertedResidualV3(160, 160, stride=1, expand_ratio=6, use_se=True)

        # 最后的卷积层
        self.conv2 = nn.Conv2d(160, 320, kernel_size=1, stride=1, bias=False)
        self.bn2 = nn.BatchNorm2d(320)

        # 分类层
        self.fc = nn.Linear(320, num_classes)

    def forward(self, x):
        x = self.feature(x)
        if x.is_complex():
            x = x.abs()
        x = x.float()
        x = F.relu6(self.bn1(self.conv1(x)))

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

        # 最后的卷积层和池化
        x = F.relu6(self.bn2(self.conv2(x)))
        x = F.adaptive_avg_pool2d(x, (1, 1))
        # 展平并分类
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x
class MobileNetV3S(nn.Module):
    def __init__(self, feature, num_classes, sr, n_fft, hop_length, n_mels, n_mfcc):
        super(MobileNetV3S, self).__init__()

        if feature == 'spec':
            self.feature = T.Spectrogram(n_fft=n_fft, win_length=n_fft, hop_length=hop_length, power=None)
        elif feature == 'mel':
            self.feature = T.MelSpectrogram(sample_rate=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels, f_min=0, f_max=None)
        elif feature == 'mfcc':
            self.feature = T.MFCC(sample_rate=sr, n_mfcc=n_mfcc, log_mels=True,melkwargs={'n_fft': n_fft, 'hop_length': hop_length, 'n_mels': n_mels})
        else:
            raise ValueError("Invalid feature type")

        # 第一个卷积层
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)

        # 定义倒残差模块
        self.block1 = InvertedResidualV3(16, 16, stride=1, expand_ratio=1, use_se=False)
        self.block2 = InvertedResidualV3(16, 24, stride=2, expand_ratio=4, use_se=False)
        self.block3 = InvertedResidualV3(24, 24, stride=1, expand_ratio=3, use_se=False)
        self.block4 = InvertedResidualV3(24, 40, stride=2, expand_ratio=3, use_se=True)
        self.block5 = InvertedResidualV3(40, 40, stride=1, expand_ratio=3, use_se=True)
        self.block6 = InvertedResidualV3(40, 80, stride=2, expand_ratio=6, use_se=False)
        self.block7 = InvertedResidualV3(80, 80, stride=1, expand_ratio=2.5, use_se=False)
        self.block8 = InvertedResidualV3(80, 112, stride=1, expand_ratio=6, use_se=True)
        self.block9 = InvertedResidualV3(112, 112, stride=1, expand_ratio=6, use_se=True)
        self.block10 = InvertedResidualV3(112, 160, stride=2, expand_ratio=6, use_se=True)

        # 最后的卷积层
        self.conv2 = nn.Conv2d(160, 320, kernel_size=1, stride=1, bias=False)
        self.bn2 = nn.BatchNorm2d(320)

        # 全局平均池化
        self.avgpool = nn.AdaptiveAvgPool2d(1)

        # 分类层
        self.fc = nn.Linear(320, num_classes)

    def forward(self, x):
        x = self.feature(x)
        if x.is_complex():
            x = x.abs()
        x = x.float()

        x = F.relu6(self.bn1(self.conv1(x)))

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

        # 最后的卷积层和池化
        x = F.relu6(self.bn2(self.conv2(x)))
        x = self.avgpool(x)

        # 展平并分类
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x