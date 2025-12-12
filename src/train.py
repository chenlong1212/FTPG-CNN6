import time
import torch.optim as optim
import argparse
import os
import csv
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import lr_scheduler
import pandas as pd

from torch.utils.data import DataLoader, random_split
from AudioDataset import AudioDataset

from torchsummary import summary
from fvcore.nn import FlopCountAnalysis
from sklearn.metrics import precision_score, recall_score, f1_score
from collections import Counter
from sklearn.model_selection import train_test_split
from torch.utils.data import Subset

from models.Cnn6 import *
from models.Test import *
if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="audio classification")
    parser.add_argument('--dataset', type=str, default='/data/data0/lichenlong/Datasets/172jinli/dataset3')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--model', type=str, default='Test')
    parser.add_argument('--save', type=str, default='512_256_64')
    parser.add_argument('--feature', type=str, default='mfcc')
    parser.add_argument('--loss_f', type=str, default='CrossEntropyLoss') # CrossEntropyLoss FocalLoss

    parser.add_argument('--sr', type=int, default=22050)
    parser.add_argument('--n_fft', type=int, default=512)      #1024
    parser.add_argument('--hop_length', type=int, default=256)  #512
    parser.add_argument('--n_mels', type=int, default=64)
    parser.add_argument('--n_mfcc', type=int, default=64)       #32

    args = parser.parse_args()

    torch.manual_seed(77)
    torch.cuda.manual_seed(77)

    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = AudioDataset(dataset=args.dataset)

    # 划分训练集和测试集
    labels = [dataset[i][1] for i in range(len(dataset))]
    # 按类别划分数据集
    train_idx, test_val_idx = train_test_split(range(len(dataset)), test_size=0.2, stratify=labels, random_state=77)
    test_idx, val_idx = train_test_split(test_val_idx, test_size=0.5, stratify=[labels[i] for i in test_val_idx],
                                         random_state=77)

    # 创建子集
    train_dataset = Subset(dataset, train_idx)
    test_dataset = Subset(dataset, test_idx)
    val_dataset = Subset(dataset, val_idx)

    # 创建 DataLoader
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)


    # 获取划分后的类别分布

    train_labels = [dataset[i][1] for i in train_dataset.indices]
    test_labels = [dataset[i][1] for i in test_dataset.indices]
    val_labels = [dataset[i][1] for i in val_dataset.indices]
    print("原始数据集类别分布:", Counter(labels))
    print("训练集类别分布:", Counter(train_labels))
    print("测试集类别分布:", Counter(test_labels))
    print("验证集类别分布:", Counter(val_labels))
    num_classes = len(dataset.classes)


    # 使用globals()直接获取模型类
    model_class = globals().get(args.model)

    # 检查模型是否存在
    if model_class:
        model = model_class(feature=args.feature,
                            num_classes=num_classes,
                            sr=args.sr,
                            n_fft=args.n_fft,
                            hop_length=args.hop_length,
                            n_mels=args.n_mels,
                            n_mfcc=args.n_mfcc).to(device)
    else:
        raise ValueError(f"Model {args.model} is not supported.")

    # print(model)
    summary(model, input_size=(1, 132000))


    class FocalLoss(nn.Module):
        def __init__(self, alpha=0.25, gamma=2.0, num_classes=3):
            super(FocalLoss, self).__init__()
            self.alpha = alpha
            self.gamma = gamma
            self.num_classes = num_classes

        def forward(self, inputs, targets):
            # 计算每个类的预测概率
            logits = inputs
            targets = F.one_hot(targets, num_classes=self.num_classes).float()

            # 使用 softmax 将 logits 转换为概率分布
            probs = F.softmax(logits, dim=-1)
            p_t = (probs * targets).sum(dim=-1)  # 选择正确类别的概率

            # 计算焦点损失
            loss = -self.alpha * (1 - p_t) ** self.gamma * torch.log(p_t + 1e-8)  # 防止 log(0)
            return loss.mean()

    if args.loss_f == 'CrossEntropyLoss' :
    # 设置损失函数和优化器 CrossEntropyLoss是一个标准的损失函数
        criterion = torch.nn.CrossEntropyLoss()
    elif args.loss_f == 'FocalLoss' :
        criterion = FocalLoss(alpha=0.25, gamma=2.0, num_classes=num_classes)
    else:
        raise ValueError(f"Loss function {args.loss_f} is not supported.")


    # medium 是 0  none 是 1   strong 是 2

    optimizer = optim.Adam(model.parameters(), lr=0.001, betas=(0.9, 0.999))

    print(f"总数据集大小: {len(dataset)}")
    print(f'共分类：{num_classes}类,{dataset.class_counts}')
    print(f"训练集大小: {len(train_dataset)}")
    print(f"测试集大小: {len(test_dataset)}")
    print(f"验证集大小: {len(val_dataset)}")
    print(f'使用的设备: {device}')
    print(f'使用的模型: {args.model}')
    print(f'使用的损失函数: {criterion}')
    print(f'使用的随机种子: {77}')
    print(f'训练轮次: {args.epochs}')
    print(f'每个批次的大小: {args.batch_size}')
    print(f'window_size和n_fft: {args.n_fft}')
    print(f'hop_length:{args.hop_length}')
    print(f'n_mels:{args.n_mels}')
    print(f'n_mfcc:{args.n_mfcc}')

    print(f'特征文件夹路径: {args.dataset}')

    input_tensor = torch.randn(64, 1, 132000).to(device)

    # 计算 FLOPs
    flops = FlopCountAnalysis(model, input_tensor)
    print("FLOPs:", flops.total())
    print("Number of parameters:", sum(p.numel() for p in model.parameters()))
    # 用于保存结果
    all_results = []

    # 训练模型
    for epoch in range(args.epochs):
        start_time = time.time()  # 记录当前时间，开始训练
        model.train()
        training_loss = 0.0
        correct = 0
        total = 0
        all_train_preds = []
        all_train_labels = []

        # 训练过程
        for feature, label, _ in train_loader:
            feature, label = feature.to(device), label.to(device)

            optimizer.zero_grad()

            # 前向传播
            outputs = model(feature)
            loss = criterion(outputs, label)

            # 反向传播和优化
            loss.backward()
            optimizer.step()
            training_loss += loss.item()

            # 计算准确率
            _, predicted = torch.max(outputs, 1)
            total += label.size(0)
            correct += (predicted == label).sum().item()

            all_train_preds.extend(predicted.cpu().numpy())
            all_train_labels.extend(label.cpu().numpy())

        train_accuracy = 100 * correct / total
        train_precision = precision_score(all_train_labels, all_train_preds, average=None)
        train_recall = recall_score(all_train_labels, all_train_preds, average=None)
        train_f1 = f1_score(all_train_labels, all_train_preds, average=None)

        # 测试模型
        model.eval()
        correct = 0
        total = 0
        testing_loss = 0.0
        all_test_preds = []
        all_test_labels = []

        with torch.no_grad():
            for feature, label, _ in test_loader:
                feature, label = feature.to(device), label.to(device)

                outputs = model(feature)
                loss = criterion(outputs, label)

                testing_loss += loss.item()

                # 计算准确率
                _, predicted = torch.max(outputs, 1)
                total += label.size(0)
                correct += (predicted == label).sum().item()

                all_test_preds.extend(predicted.cpu().numpy())
                all_test_labels.extend(label.cpu().numpy())

        test_accuracy = 100 * correct / total
        test_precision = precision_score(all_test_labels, all_test_preds, average=None)
        test_recall = recall_score(all_test_labels, all_test_preds, average=None)
        test_f1 = f1_score(all_test_labels, all_test_preds,average=None)

        # 记录当前 epoch 所用的时间
        epoch_time = time.time() - start_time  # 计算时间差，得到每个 epoch 的耗时

        # 保存每个epoch的结果，保留四位小数
        all_results.append([
            round(epoch + 1, 4),
            round(training_loss / len(train_loader), 4),
            round(train_accuracy, 4),
            round(testing_loss / len(test_loader), 4),
            round(test_accuracy, 4),
            *[round(x, 4) for x in train_precision],
            *[round(x, 4) for x in train_recall],
            *[round(x, 4) for x in train_f1],
            *[round(x, 4) for x in test_precision],
            *[round(x, 4) for x in test_recall],
            *[round(x, 4) for x in test_f1],
            round(epoch_time, 2)
        ])

        # 输出训练和测试结果
        print(f"Epoch {epoch + 1}/{args.epochs}, "
              f"Train Loss: {training_loss / len(train_loader):.4f}, "
              f"Train Accuracy: {train_accuracy:.2f}%, "
              f"Test Loss: {testing_loss / len(test_loader):.4f}, "
              f"Test Accuracy: {test_accuracy:.2f}%, "
              f"Epoch Time: {epoch_time:.2f} seconds")


    if not os.path.exists('save_csv'):
        os.makedirs('save_csv')

    # 保存结果到CSV文件
    file_path = os.path.join('save_csv', f"{args.save}.csv")
    header = ['Epoch',
              'Train Loss', 'Train Accuracy',
              'Test Loss', 'Test Accuracy',
              'Train Precision Class 0', 'Train Precision Class 1', 'Train Precision Class 2',
              'Train Recall Class 0', 'Train Recall Class 1', 'Train Recall Class 2',
              'Train F1 Score Class 0', 'Train F1 Score Class 1', 'Train F1 Score Class 2',
              'Test Precision Class 0', 'Test Precision Class 1', 'Test Precision Class 2',
              'Test Recall Class 0', 'Test Recall Class 1', 'Test Recall Class 2',
              'Test F1 Score Class 0', 'Test F1 Score Class 1', 'Test F1 Score Class 2',
              'epoch time']

    df_results = pd.DataFrame(all_results, columns=header)
    if not os.path.exists('save_csv'):
        os.makedirs('save_csv')
    file_path = os.path.join('save_csv', f"{args.save}.csv")
    # 检查文件是否存在，如果存在则删除
    if os.path.exists(file_path):
        os.remove(file_path)
        print(f"文件 {file_path} 已存在，已删除。")
    # 保存DataFrame到CSV文件
    df_results.to_csv(file_path, index=False)
    print(f"结果已保存到 {file_path}")

    # 保存模型权重
    if not os.path.exists('save_pth'):
        os.makedirs('save_pth')
    model_save_path = os.path.join('save_pth', f"{args.save}.pth")
    # 检查文件是否存在，如果存在则删除
    if os.path.exists(model_save_path):
        os.remove(model_save_path)
        print(f"文件 {model_save_path} 已存在，已删除。")
    torch.save(model.state_dict(), model_save_path)
    print(f"模型权重已保存到 {model_save_path}")

