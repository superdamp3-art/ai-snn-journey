"""第一个类脑脉冲神经网络（CSNN）MNIST 手写数字分类程序。

核心特性：
1. 脉冲神经元：LIFNode（Leaky Integrate-and-Fire，漏电积分发放神经元）
2. 输入编码：直接编码（Direct Coding），将静态图像沿时间维复制 T 个时间步输入首层卷积脉冲编码器
3. 反向传播：替代梯度（Surrogate Gradient, ATan）解决脉冲阶跃函数不可导问题
4. 读出解码：速率编码（Rate Coding），统计输出层在 T 个时间步内的平均脉冲发放率作为分类依据
5. 状态重置：每个 batch 后调用 functional.reset_net(net) 清空神经元膜电位
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from spikingjelly.activation_based import functional, layer, neuron, surrogate
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm


def set_seed(seed: int) -> None:
    """固定随机种子，保证实验可复现。"""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ConvSNN(nn.Module):
    """基于 LIF 神经元的卷积脉冲神经网络（CSNN）。

    输入张量形状: [N, 1, 28, 28]
    内部序列形状: [T, N, C, H, W]（SpikingJelly 多步模式约定时间维 T 在最前）
    输出张量形状: [N, 10]（10 个输出类别在 T 个时间步上的平均发放率，取值范围 [0, 1]）
    """

    def __init__(self, T: int = 4, tau: float = 2.0) -> None:
        super().__init__()
        self.T = T

        # 使用 spikingjelly.activation_based.layer 中的层，使其支持 [T, N, ...] 多步前向
        self.features = nn.Sequential(
            # 第 1 个卷积脉冲块：同时承担“直接编码器”角色，将连续像素电流转化为 0/1 脉冲特征图
            layer.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            layer.BatchNorm2d(32),
            neuron.LIFNode(tau=tau, surrogate_function=surrogate.ATan()),
            layer.MaxPool2d(2, 2),  # 28x28 -> 14x14
            # 第 2 个卷积脉冲块：在脉冲域进一步提取高级空间特征
            layer.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            layer.BatchNorm2d(64),
            neuron.LIFNode(tau=tau, surrogate_function=surrogate.ATan()),
            layer.MaxPool2d(2, 2),  # 14x14 -> 7x7
        )

        self.classifier = nn.Sequential(
            layer.Flatten(),  # [T, N, 64, 7, 7] -> [T, N, 3136]
            layer.Linear(64 * 7 * 7, 256, bias=False),
            neuron.LIFNode(tau=tau, surrogate_function=surrogate.ATan()),
            layer.Linear(256, 10, bias=False),
            neuron.LIFNode(tau=tau, surrogate_function=surrogate.ATan()),
        )

        # 将整个网络切换为多步模式（multi-step）：一次接收完整的 [T, N, ...] 序列，GPU 并行效率更高
        functional.set_step_mode(self, step_mode="m")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N, 1, 28, 28] -> x_seq: [T, N, 1, 28, 28]（expand 不额外拷贝显存）
        x_seq = x.unsqueeze(0).expand(self.T, -1, -1, -1, -1)
        feat_seq = self.features(x_seq)
        out_spikes = self.classifier(feat_seq)  # [T, N, 10]，每个元素是 0 或 1 的脉冲
        out_fr = out_spikes.mean(dim=0)  # 沿时间维 T 求均值，得到平均发放率 [N, 10]
        return out_fr


def build_dataloaders(
    data_dir: Path, batch_size: int
) -> tuple[DataLoader, DataLoader]:
    """构建 MNIST 训练与测试 DataLoader。"""
    transform = transforms.Compose(
        [
            transforms.ToTensor(),  # 像素值归一化到 [0.0, 1.0]
        ]
    )
    train_set = datasets.MNIST(
        root=str(data_dir), train=True, transform=transform, download=True
    )
    test_set = datasets.MNIST(
        root=str(data_dir), train=False, transform=transform, download=True
    )

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=0,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        pin_memory=pin_memory,
    )
    return train_loader, test_loader


def train_one_epoch(
    net: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    total_epochs: int,
) -> tuple[float, float]:
    """训练单个 epoch，返回 (平均损失, 准确率)。"""
    net.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [Train]", leave=False)
    for images, labels in pbar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        # 速率编码目标：正确类别期望发放率为 1.0，其余类别期望发放率为 0.0
        labels_onehot = F.one_hot(labels, num_classes=10).float()

        optimizer.zero_grad()
        out_fr = net(images)
        loss = F.mse_loss(out_fr, labels_onehot)
        loss.backward()
        optimizer.step()

        # 关键一步：SNN 是有状态（膜电位 v）的动态网络，处理完一个 batch 必须重置状态
        functional.reset_net(net)

        batch_n = labels.size(0)
        total_samples += batch_n
        total_loss += loss.item() * batch_n
        total_correct += (out_fr.argmax(dim=1) == labels).sum().item()
        pbar.set_postfix(
            loss=f"{total_loss / total_samples:.4f}",
            acc=f"{100.0 * total_correct / total_samples:.2f}%",
        )

    return total_loss / total_samples, total_correct / total_samples


@torch.no_grad()
def evaluate(
    net: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[float, float, float]:
    """在测试集上评估模型，返回 (平均损失, 准确率, 输出层平均脉冲发放率)。"""
    net.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    total_fr_sum = 0.0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        labels_onehot = F.one_hot(labels, num_classes=10).float()

        out_fr = net(images)
        loss = F.mse_loss(out_fr, labels_onehot)

        # 评估阶段同样必须重置膜电位，避免样本间历史状态串扰
        functional.reset_net(net)

        batch_n = labels.size(0)
        total_samples += batch_n
        total_loss += loss.item() * batch_n
        total_correct += (out_fr.argmax(dim=1) == labels).sum().item()
        total_fr_sum += out_fr.mean().item() * batch_n

    return (
        total_loss / total_samples,
        total_correct / total_samples,
        total_fr_sum / total_samples,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a ConvSNN on MNIST")
    parser.add_argument("--T", type=int, default=4, help="仿真时间步数 (default: 4)")
    parser.add_argument(
        "--tau", type=float, default=2.0, help="LIF 膜时间常数 tau (default: 2.0)"
    )
    parser.add_argument("--epochs", type=int, default=5, help="训练轮数 (default: 5)")
    parser.add_argument(
        "--batch-size", type=int, default=128, help="批大小 (default: 128)"
    )
    parser.add_argument("--lr", type=float, default=1e-3, help="学习率 (default: 1e-3)")
    parser.add_argument("--seed", type=int, default=42, help="随机种子 (default: 42)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = (
        torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    )
    print(f"Device: {device} ({device_name})")
    print(
        f"Config: T={args.T}, tau={args.tau}, epochs={args.epochs}, "
        f"batch_size={args.batch_size}, lr={args.lr}"
    )

    repo_root = Path(__file__).resolve().parent.parent
    data_dir = repo_root / "data"
    ckpt_path = Path(__file__).resolve().parent / "best_mnist_snn.pth"

    train_loader, test_loader = build_dataloaders(data_dir, args.batch_size)
    net = ConvSNN(T=args.T, tau=args.tau).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)

    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        train_loss, train_acc = train_one_epoch(
            net, train_loader, optimizer, device, epoch, args.epochs
        )
        test_loss, test_acc, avg_out_fr = evaluate(net, test_loader, device)
        elapsed = time.perf_counter() - t0

        marker = ""
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": net.state_dict(),
                    "best_acc": best_acc,
                    "T": args.T,
                    "tau": args.tau,
                },
                ckpt_path,
            )
            marker = " *saved*"

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} ({elapsed:5.2f}s) | "
            f"Train Loss: {train_loss:.4f}, Acc: {100.0 * train_acc:6.2f}% | "
            f"Test Loss: {test_loss:.4f}, Acc: {100.0 * test_acc:6.2f}% | "
            f"Out Avg FR: {avg_out_fr:.3f}{marker}"
        )

    print(f"\nTraining complete! Best Test Acc: {100.0 * best_acc:.2f}%")
    print(f"Best checkpoint saved to: {ckpt_path}")


if __name__ == "__main__":
    main()
