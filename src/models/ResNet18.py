import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.transforms as T

# 定义 BasicBlock
class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # Shortcut connection (identity or projection)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)  # Add the residual connection
        out = self.relu(out)
        return out

# 定义 ResNet18
class ResNet18(nn.Module):
    def __init__(self,feature, num_classes, sr, n_fft, hop_length, n_mels, n_mfcc):
        super(ResNet18, self).__init__()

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

        self.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(64, 64, 2, stride=1)  # 2 blocks
        self.layer2 = self._make_layer(64, 128, 2, stride=2)  # 2 blocks
        self.layer3 = self._make_layer(128, 256, 2, stride=2)  # 2 blocks
        self.layer4 = self._make_layer(256, 512, 2, stride=2)  # 2 blocks

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))  # 池化
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(512, num_classes)  # 输出类别数

    def _make_layer(self, in_channels, out_channels, num_blocks, stride):
        layers = []
        layers.append(BasicBlock(in_channels, out_channels, stride))
        for _ in range(1, num_blocks):
            layers.append(BasicBlock(out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):

        x = self.feature(x)
        if x.is_complex():
            x = x.abs()
        x = x.float()

        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = F.adaptive_avg_pool2d(x, (1, 1))

        x = torch.flatten(x, 1)  # 展平

        x= self.dropout(x)
        x = self.fc(x)  # 全连接层
        return x



