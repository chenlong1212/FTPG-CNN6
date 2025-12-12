from torch.utils.data import Dataset
import os
import torchaudio

class AudioDataset(Dataset):
    def __init__(self, dataset):
        """
        初始化数据集类
        :param dataset: 数据及所在位置
        """
        self.feature_dir = dataset
        self.classes = os.listdir(dataset)
        self.files = []
        self.class_counts = {class_name: 0 for class_name in self.classes}  # 记录各类别大小

        for class_name in self.classes:
            class_path = os.path.join(dataset, class_name)
            if os.path.isdir(class_path):
                for audio_file in os.listdir(class_path):
                    if audio_file.endswith('.wav'):  # 只处理.wav文件
                        self.files.append((os.path.join(class_path, audio_file),class_name ))
                        self.class_counts[class_name] += 1  # 统计每个类别的文件数量

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file_path, class_name = self.files[idx]
        waveform, _ = torchaudio.load(file_path)
        label = self.classes.index(class_name)
        return waveform, label, class_name
