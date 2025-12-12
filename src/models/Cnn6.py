import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.transforms as T
class TemporalAttention(nn.Module):
    def __init__(self):
        super(TemporalAttention, self).__init__()

    def forward(self, x):
        # 沿时间维度进行池化操作
        avg_out = torch.mean(x, dim=3, keepdim=True)  # 平均池化
        max_out, _ = torch.max(x, dim=3, keepdim=True)  # 最大池化
        out = avg_out + max_out  # 合并池化结果
        attention_map = torch.sigmoid(out)  # Sigmoid 归一化
        return x * attention_map  # 将注意力图与输入特征相乘

class FrequencyAttention(nn.Module):
    def __init__(self):
        super(FrequencyAttention, self).__init__()

    def forward(self, x):
        # 沿频率维度进行池化操作
        avg_out = torch.mean(x, dim=2, keepdim=True)  # 平均池化
        max_out, _ = torch.max(x, dim=2, keepdim=True)  # 最大池化
        out = avg_out + max_out  # 合并池化结果
        attention_map = torch.sigmoid(out)  # Sigmoid 归一化
        return x * attention_map  # 将注意力图与输入特征相乘

class TimeFrequencyAttention(nn.Module):
    def __init__(self):
        super(TimeFrequencyAttention, self).__init__()
        self.temporal_attention = TemporalAttention()
        self.frequency_attention = FrequencyAttention()

    def forward(self, x):
        x = self.temporal_attention(x)  # 先应用时间注意力
        x = self.frequency_attention(x)  # 然后应用频率注意力
        return x

class GhostModule(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super(GhostModule, self).__init__()
        # 主卷积：输出通道数为 out_channels // ratio
        self.primary_conv = nn.Conv2d(in_channels, out_channels // 2, kernel_size, stride, padding, bias=False)
        # 便捷卷积：输出通道数为 out_channels // ratio
        self.cheap_conv = nn.Conv2d(out_channels // 2, out_channels // 2, kernel_size=1, stride=1, padding=0, bias=False)
        # BatchNorm：应归一化最终输出通道数 out_channels
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        # 执行主卷积和便捷卷积
        primary = self.primary_conv(x)
        cheap = self.cheap_conv(primary)
        # 输出是 primary + cheap，通道数为 out_channels
        out = torch.cat([primary, cheap], dim=1)
        out = self.bn(out)
        out = F.relu(out)
        return out

class CnnModel(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super(CnnModel, self).__init__()
        self.conv = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = F.relu(x)
        return x


class Cnn6(nn.Module):
    def __init__(self, feature, num_classes, sr, n_fft, hop_length, n_mels, n_mfcc):
        super(Cnn6, self).__init__()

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

        self.conv1 = CnnModel(1, 64, kernel_size=5, stride=2, padding=2)
        self.conv2 = CnnModel(64, 128, kernel_size=5, stride=2, padding=2)
        self.conv3 = CnnModel(128, 256, kernel_size=5, stride=2, padding=2)
        self.conv4 = CnnModel(256, 512, kernel_size=5, stride=2, padding=2)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.feature(x)
        if x.is_complex():
            x = x.abs()
        x = x.float()

        x = self.conv1(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv2(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv3(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv4(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

class Cnn6_Gh(nn.Module):
    def __init__(self, feature, num_classes, sr, n_fft, hop_length, n_mels, n_mfcc):
        super(Cnn6_Gh, self).__init__()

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

        self.conv1 = GhostModule(1, 64, kernel_size=5, stride=2, padding=2)
        self.conv2 = GhostModule(64, 128, kernel_size=5, stride=2, padding=2)
        self.conv3 = GhostModule(128, 256, kernel_size=5, stride=2, padding=2)
        self.conv4 = GhostModule(256, 512, kernel_size=5, stride=2, padding=2)

        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.feature(x)
        if x.is_complex():
            x = x.abs()
        x = x.float()

        x = self.conv1(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv2(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv3(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv4(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

class Cnn6_Rect(nn.Module):
    def __init__(self, feature, num_classes, sr, n_fft, hop_length, n_mels, n_mfcc):
        super(Cnn6_Rect, self).__init__()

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

        self.conv1 = CnnModel(1, 64, kernel_size=(5, 3), stride=2, padding=(2,1))
        self.conv2 = CnnModel(64, 128, kernel_size=(5, 3), stride=2, padding=(2,1))
        self.conv3 = CnnModel(128, 256, kernel_size=(5, 3), stride=2, padding=(2,1))
        self.conv4 = CnnModel(256, 512, kernel_size=(5, 3), stride=2, padding=(2,1))
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.feature(x)
        if x.is_complex():
            x = x.abs()
        x = x.float()

        x = self.conv1(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv2(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv3(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv4(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

class Cnn6_FT(nn.Module):
    def __init__(self, feature, num_classes, sr, n_fft, hop_length, n_mels, n_mfcc):
        super(Cnn6_FT, self).__init__()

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

        self.conv1 = nn.Sequential(
            CnnModel(1, 64, kernel_size=5, stride=2, padding=2),
            TimeFrequencyAttention()
        )
        self.conv2 = CnnModel(64, 128, kernel_size=5, stride=2, padding=2)
        self.conv3 = CnnModel(128, 256, kernel_size=5, stride=2, padding=2)
        self.conv4 = CnnModel(256, 512, kernel_size=5, stride=2, padding=2)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.feature(x)
        if x.is_complex():
            x = x.abs()
        x = x.float()

        x = self.conv1(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv2(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv3(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv4(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


    def __init__(self, feature, num_classes, sr, n_fft, hop_length, n_mels, n_mfcc):
        super(Cnn6_Gh_Rect, self).__init__()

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

        self.conv1 = GhostModule(1, 64, kernel_size=(5, 3), stride=2, padding=(2,1)),
        self.conv2 = GhostModule(64, 128, kernel_size=(5, 3), stride=2, padding=(2,1))
        self.conv3 = GhostModule(128, 256, kernel_size=(5, 3), stride=2, padding=(2,1))
        self.conv4 = GhostModule(256, 512, kernel_size=(5, 3), stride=2, padding=(2,1))

        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.feature(x)
        if x.is_complex():
            x = x.abs()
        x = x.float()

        x = self.conv1(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv2(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv3(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv4(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

class Cnn6_Gh_Rect(nn.Module):
    def __init__(self, feature, num_classes, sr, n_fft, hop_length, n_mels, n_mfcc):
        super(Cnn6_Gh_Rect, self).__init__()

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

        self.conv1 = nn.Sequential(
            GhostModule(1, 64, kernel_size=(5, 3), stride=2, padding=(2,1)),
        )
        self.conv2 = GhostModule(64, 128, kernel_size=(5, 3), stride=2, padding=(2,1))
        self.conv3 = GhostModule(128, 256, kernel_size=(5, 3), stride=2, padding=(2,1))
        self.conv4 = GhostModule(256, 512, kernel_size=(5, 3), stride=2, padding=(2,1))

        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.feature(x)
        if x.is_complex():
            x = x.abs()
        x = x.float()

        x = self.conv1(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv2(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv3(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv4(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

class Cnn6_Gh_Rect_FT(nn.Module):
    def __init__(self, feature, num_classes, sr, n_fft, hop_length, n_mels, n_mfcc):
        super(Cnn6_Gh_Rect_FT, self).__init__()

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

        self.conv1 = nn.Sequential(
            GhostModule(1, 64, kernel_size=(5, 3), stride=2, padding=(2,1)),
            TimeFrequencyAttention()
        )
        self.conv2 = GhostModule(64, 128, kernel_size=(5, 3), stride=2, padding=(2,1))
        self.conv3 = GhostModule(128, 256, kernel_size=(5, 3), stride=2, padding=(2,1))
        self.conv4 = GhostModule(256, 512, kernel_size=(5, 3), stride=2, padding=(2,1))

        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.feature(x)
        if x.is_complex():
            x = x.abs()
        x = x.float()

        x = self.conv1(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv2(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv3(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv4(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


class Cnn6_Gh_Rect_FT33(nn.Module):
    def __init__(self, feature, num_classes, sr, n_fft, hop_length, n_mels, n_mfcc):
        super(Cnn6_Gh_Rect_FT33, self).__init__()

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

        self.conv1 = nn.Sequential(
            GhostModule(1, 64, kernel_size=(3, 3), stride=2, padding=(1,1)),
            TimeFrequencyAttention()
        )
        self.conv2 = GhostModule(64, 128, kernel_size=(3, 3), stride=2, padding=(1,1))
        self.conv3 = GhostModule(128, 256, kernel_size=(3, 3), stride=2, padding=(1,1))
        self.conv4 = GhostModule(256, 512, kernel_size=(3, 3), stride=2, padding=(1,1))

        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.feature(x)
        if x.is_complex():
            x = x.abs()
        x = x.float()

        x = self.conv1(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv2(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv3(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv4(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

class Cnn6_Gh_Rect_FT35(nn.Module):
    def __init__(self, feature, num_classes, sr, n_fft, hop_length, n_mels, n_mfcc):
        super(Cnn6_Gh_Rect_FT35, self).__init__()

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

        self.conv1 = nn.Sequential(
            GhostModule(1, 64, kernel_size=(3, 5), stride=2, padding=(1,2)),
            TimeFrequencyAttention()
        )
        self.conv2 = GhostModule(64, 128, kernel_size=(3, 5), stride=2, padding=(1,2))
        self.conv3 = GhostModule(128, 256, kernel_size=(3, 5), stride=2, padding=(1,2))
        self.conv4 = GhostModule(256, 512, kernel_size=(3, 5), stride=2, padding=(1,2))

        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.feature(x)
        if x.is_complex():
            x = x.abs()
        x = x.float()

        x = self.conv1(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv2(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv3(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv4(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

class Cnn6_Gh_Rect_FT37(nn.Module):
    def __init__(self, feature, num_classes, sr, n_fft, hop_length, n_mels, n_mfcc):
        super(Cnn6_Gh_Rect_FT37, self).__init__()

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

        self.conv1 = nn.Sequential(
            GhostModule(1, 64, kernel_size=(3, 7), stride=2, padding=(1,3)),
            TimeFrequencyAttention()
        )
        self.conv2 = GhostModule(64, 128, kernel_size=(3, 7), stride=2, padding=(1,3))
        self.conv3 = GhostModule(128, 256, kernel_size=(3, 7), stride=2, padding=(1,3))
        self.conv4 = GhostModule(256, 512, kernel_size=(3, 7), stride=2, padding=(1,3))

        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.feature(x)
        if x.is_complex():
            x = x.abs()
        x = x.float()

        x = self.conv1(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv2(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv3(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv4(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

class Cnn6_Gh_Rect_FT55(nn.Module):
    def __init__(self, feature, num_classes, sr, n_fft, hop_length, n_mels, n_mfcc):
        super(Cnn6_Gh_Rect_FT55, self).__init__()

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

        self.conv1 = nn.Sequential(
            GhostModule(1, 64, kernel_size=(5, 5), stride=2, padding=(2,2)),
            TimeFrequencyAttention()
        )
        self.conv2 = GhostModule(64, 128, kernel_size=(5, 5), stride=2, padding=(2,2))
        self.conv3 = GhostModule(128, 256,kernel_size=(5, 5), stride=2, padding=(2,2))
        self.conv4 = GhostModule(256, 512, kernel_size=(5, 5), stride=2, padding=(2,2))

        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.feature(x)
        if x.is_complex():
            x = x.abs()
        x = x.float()

        x = self.conv1(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv2(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv3(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv4(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

class Cnn6_Gh_Rect_FT73(nn.Module):

    
    def __init__(self, feature, num_classes, sr, n_fft, hop_length, n_mels, n_mfcc):
        super(Cnn6_Gh_Rect_FT73, self).__init__()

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

        self.conv1 = nn.Sequential(
            GhostModule(1, 64, kernel_size=(7, 3), stride=2, padding=(3,1)),
            TimeFrequencyAttention()
        )
        self.conv2 = GhostModule(64, 128, kernel_size=(7, 3), stride=2, padding=(3,1))
        self.conv3 = GhostModule(128, 256, kernel_size=(7, 3), stride=2, padding=(3,1))
        self.conv4 = GhostModule(256, 512, kernel_size=(7, 3), stride=2, padding=(3,1))

        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.feature(x)
        if x.is_complex():
            x = x.abs()
        x = x.float()

        x = self.conv1(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv2(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv3(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv4(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x
