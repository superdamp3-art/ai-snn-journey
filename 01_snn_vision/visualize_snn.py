"""可视化已训练 ConvSNN 的内部脉冲动力学与特征图。

生成两张高清图保存到 `01_snn_vision/assets/`：
1. `snn_dynamics.png`：
   - (a) 输入 MNIST 样本图像与预测结果
   - (b) 输出层 LIF 神经元的膜电位动态曲线（清晰呈现 充电 → 越阈发放 → Hard Reset 归零）
   - (c) 输出层 10 个神经元的脉冲光栅图（Spike Raster Plot）
   - (d) 全测试集（10,000 张图）逐层平均脉冲发放率与稀疏度统计
2. `conv1_spike_maps.png`：
   - 第 1 层脉冲编码器（Conv1 + BN + LIF）在不同时间步 t=1..T 下产生的 0/1 脉冲特征图
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 无 GUI 后端，确保终端/无头环境稳定保存图片
import matplotlib.pyplot as plt
import numpy as np
import torch
from spikingjelly.activation_based import functional, neuron
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from train_mnist_snn import ConvSNN


def configure_plot_style() -> None:
    """设置简洁清晰的学术图表风格。"""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#FAFAFA",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
        }
    )


def load_trained_model(
    ckpt_path: Path, device: torch.device
) -> tuple[ConvSNN, dict]:
    """加载训练好的 ConvSNN 权重与配置。"""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    net = ConvSNN(T=ckpt["T"], tau=ckpt["tau"]).to(device)
    net.load_state_dict(ckpt["model_state_dict"])
    net.eval()
    return net, ckpt


def get_lif_layers(net: ConvSNN) -> list[tuple[str, neuron.LIFNode]]:
    """按前向顺序返回网络中的 4 个 LIF 神经元层。"""
    return [
        ("Conv1-LIF", net.features[2]),
        ("Conv2-LIF", net.features[6]),
        ("FC1-LIF", net.classifier[2]),
        ("FC2-LIF (Out)", net.classifier[4]),
    ]


@torch.no_grad()
def compute_dataset_layer_firing_rates(
    net: ConvSNN, test_set: datasets.MNIST, device: torch.device, batch_size: int = 256
) -> dict[str, float]:
    """在整个 MNIST 测试集（10,000 张图）上统计每一层 LIF 的平均脉冲发放率。"""
    loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=0)
    lif_layers = get_lif_layers(net)

    spike_sums = {name: 0.0 for name, _ in lif_layers}
    elem_counts = {name: 0 for name, _ in lif_layers}
    handles = []

    for name, mod in lif_layers:

        def _make_hook(layer_name: str):
            def _hook(_module, _inp, output):
                spike_sums[layer_name] += output.sum().item()
                elem_counts[layer_name] += output.numel()

            return _hook

        handles.append(mod.register_forward_hook(_make_hook(name)))

    try:
        for images, _ in loader:
            images = images.to(device)
            _ = net(images)
            functional.reset_net(net)
    finally:
        for h in handles:
            h.remove()

    return {name: spike_sums[name] / elem_counts[name] for name, _ in lif_layers}


@torch.no_grad()
def trace_single_sample(
    net: ConvSNN, image: torch.Tensor, device: torch.device
) -> dict[str, np.ndarray]:
    """对单张图像做前向追踪，提取 Conv1 脉冲特征图及输出层精确膜电位/脉冲轨迹。"""
    lif_layers = get_lif_layers(net)
    conv1_lif = lif_layers[0][1]
    out_lif = lif_layers[-1][1]

    captured: dict[str, torch.Tensor] = {}

    def _conv1_hook(_module, _inp, output):
        captured["conv1_spikes"] = output.detach().cpu()  # [T, 1, 32, 28, 28]

    def _out_hook(_module, inp, output):
        captured["out_input"] = inp[0].detach().cpu()  # [T, 1, 10]
        captured["out_spikes"] = output.detach().cpu()  # [T, 1, 10]

    # 开启 store_v_seq 记录重置后膜电位，用于交叉校验我们重构的 H[t] / V[t]
    out_lif.store_v_seq = True
    h1 = conv1_lif.register_forward_hook(_conv1_hook)
    h2 = out_lif.register_forward_hook(_out_hook)

    try:
        x = image.unsqueeze(0).to(device)  # [1, 1, 28, 28]
        out_fr = net(x).squeeze(0).cpu()  # [10]
        v_seq_actual = out_lif.v_seq.detach().cpu().squeeze(1)  # [T, 10]
        functional.reset_net(net)
    finally:
        h1.remove()
        h2.remove()
        out_lif.store_v_seq = False

    # 精确还原离散 LIF 的充电电位 H[t]（重置前）与重置后电位 V[t]
    out_input = captured["out_input"].squeeze(1)  # [T, 10]
    out_spikes = captured["out_spikes"].squeeze(1)  # [T, 10]
    T, num_classes = out_input.shape
    tau = float(out_lif.tau)
    v_th = float(out_lif.v_threshold)
    v_reset = float(out_lif.v_reset)

    h_list = []
    v_list = []
    v = torch.full((num_classes,), v_reset)
    for t in range(T):
        h = v + (out_input[t] - (v - v_reset)) / tau
        s = (h >= v_th).float()
        v = h * (1.0 - s) + v_reset * s
        h_list.append(h)
        v_list.append(v)

    h_seq = torch.stack(h_list, dim=0)  # [T, 10]
    v_seq = torch.stack(v_list, dim=0)  # [T, 10]

    # 与 SpikingJelly 内部计算结果做数值一致性校验
    assert torch.allclose(v_seq, v_seq_actual, atol=1e-4), (
        f"Membrane potential mismatch: max diff={(v_seq - v_seq_actual).abs().max():.6f}"
    )

    return {
        "image": image.squeeze(0).cpu().numpy(),  # [28, 28]
        "conv1_spikes": captured["conv1_spikes"].squeeze(1).numpy(),  # [T, 32, 28, 28]
        "out_spikes": out_spikes.numpy(),  # [T, 10]
        "out_fr": out_fr.numpy(),  # [10]
        "h_seq": h_seq.numpy(),  # [T, 10]
        "v_seq": v_seq.numpy(),  # [T, 10]
        "v_th": np.array(v_th),
        "v_reset": np.array(v_reset),
    }


def plot_snn_dynamics(
    trace: dict[str, np.ndarray],
    label: int,
    layer_frs: dict[str, float],
    T: int,
    tau: float,
    best_acc: float,
    save_path: Path,
) -> None:
    """绘制 2x2 SNN 内部动力学总览图。"""
    configure_plot_style()
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2), dpi=200)
    fig.suptitle(
        f"ConvSNN Internal Dynamics on MNIST (T={T}, tau={tau}, Hard Reset, Test Acc={best_acc * 100:.2f}%)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    out_fr = trace["out_fr"]
    pred = int(np.argmax(out_fr))
    out_spikes = trace["out_spikes"]
    h_seq = trace["h_seq"]
    v_seq = trace["v_seq"]
    v_th = float(trace["v_th"])
    v_reset = float(trace["v_reset"])

    # ---- (a) 输入样本与类别预测发放率 ----
    ax_img = axes[0, 0]
    ax_img.imshow(trace["image"], cmap="gray")
    ax_img.set_title(
        f"(a) Input Sample: Ground Truth = {label} | Pred = {pred} (FR={out_fr[pred]:.2f})"
    )
    ax_img.set_xticks([])
    ax_img.set_yticks([])
    ax_img.grid(False)
    for spine in ax_img.spines.values():
        spine.set_edgecolor("#334155")
        spine.set_linewidth(1.2)

    # 在图像下方标注各输出神经元平均发放率摘要
    fr_summary = "  ".join([f"{i}:{out_fr[i]:.2f}" for i in range(10)])
    ax_img.set_xlabel(f"Output Firing Rates  [{fr_summary}]", fontsize=8.8, labelpad=8)

    # ---- (b) 输出层 LIF 膜电位动态（锯齿波：充电 -> 发放 -> Hard Reset） ----
    ax_v = axes[0, 1]
    # 构造带垂直硬重置跳变的波形坐标：t=0(0) -> t=1(H[0]) -> t=1(V[0]) -> ...
    t_coords = [0.0]
    for t in range(1, T + 1):
        t_coords.extend([float(t), float(t)])

    # 找出非目标类中峰值电位最高的前 2 个竞争神经元，其余用浅灰线绘制
    other_classes = [c for c in range(10) if c != label]
    other_peaks = sorted(
        other_classes, key=lambda c: float(h_seq[:, c].max()), reverse=True
    )
    top_competitors = other_peaks[:2]

    def _build_sawtooth(cls_idx: int) -> list[float]:
        ys = [v_reset]
        for t in range(T):
            ys.append(float(h_seq[t, cls_idx]))
            ys.append(float(v_seq[t, cls_idx]))
        return ys

    for c in other_peaks[2:]:
        ax_v.plot(t_coords, _build_sawtooth(c), color="#CBD5E1", lw=1.0, alpha=0.8)

    comp_colors = ["#F59E0B", "#10B981"]
    for c, col in zip(top_competitors, comp_colors):
        ax_v.plot(
            t_coords,
            _build_sawtooth(c),
            color=col,
            lw=1.7,
            alpha=0.9,
            label=f"Competitor class {c} (FR={out_fr[c]:.2f})",
        )

    # 目标类别用粗蓝线突出，并在发放点打红星
    target_ys = _build_sawtooth(label)
    ax_v.plot(
        t_coords,
        target_ys,
        color="#2563EB",
        lw=2.5,
        label=f"Target class {label} (FR={out_fr[label]:.2f})",
        zorder=4,
    )
    spike_ts = [t + 1 for t in range(T) if out_spikes[t, label] > 0.5]
    spike_hs = [float(h_seq[t, label]) for t in range(T) if out_spikes[t, label] > 0.5]
    if spike_ts:
        ax_v.scatter(
            spike_ts,
            spike_hs,
            color="#EF4444",
            marker="*",
            s=140,
            zorder=5,
            label="Spike fired (then Hard Reset to 0)",
        )

    ax_v.axhline(
        v_th, color="#EF4444", linestyle="--", lw=1.3, label=f"Threshold V_th = {v_th:.1f}"
    )
    ax_v.axhline(v_reset, color="#64748B", linestyle=":", lw=1.0)
    ax_v.set_title("(b) Output LIF Membrane Potential (Charge -> Fire -> Hard Reset)")
    ax_v.set_xlabel("Time Step t")
    ax_v.set_ylabel("Membrane Potential V(t)")
    ax_v.set_xticks(range(0, T + 1))
    ax_v.set_xlim(-0.15, T + 0.35)
    y_min = min(float(h_seq.min()), v_reset) - 0.55
    y_max = max(float(h_seq.max()), v_th) + 0.45
    ax_v.set_ylim(y_min, y_max)
    ax_v.legend(loc="lower left", fontsize=8.3, framealpha=0.92)

    # ---- (c) 输出层脉冲光栅图 (Spike Raster Plot) ----
    ax_raster = axes[1, 0]
    for cls in range(10):
        fired_steps = [t + 1 for t in range(T) if out_spikes[t, cls] > 0.5]
        silent_steps = [t + 1 for t in range(T) if out_spikes[t, cls] <= 0.5]
        if silent_steps:
            ax_raster.scatter(
                silent_steps,
                [cls] * len(silent_steps),
                color="#CBD5E1",
                s=45,
                marker="o",
                alpha=0.65,
            )
        if fired_steps:
            color = "#2563EB" if cls == label else "#F97316"
            ax_raster.scatter(
                fired_steps,
                [cls] * len(fired_steps),
                color=color,
                s=220,
                marker="|",
                linewidths=3.2,
                zorder=4,
            )
            ax_raster.scatter(
                fired_steps,
                [cls] * len(fired_steps),
                color=color,
                s=55,
                marker="o",
                zorder=4,
            )

    ax_raster.axhspan(label - 0.4, label + 0.4, color="#DBEAFE", alpha=0.55, zorder=0)
    ax_raster.set_title("(c) Output Layer Spike Raster Plot (10 Neurons x T Steps)")
    ax_raster.set_xlabel("Time Step t")
    ax_raster.set_ylabel("Output Neuron (Digit Class 0-9)")
    ax_raster.set_xticks(range(1, T + 1))
    ax_raster.set_yticks(range(10))
    ax_raster.set_xlim(0.5, T + 0.5)
    ax_raster.set_ylim(-0.6, 9.6)

    # ---- (d) 全测试集逐层脉冲发放率与稀疏度 ----
    ax_fr = axes[1, 1]
    names = list(layer_frs.keys())
    frs = [layer_frs[n] * 100.0 for n in names]
    colors = ["#3B82F6", "#6366F1", "#8B5CF6", "#EC4899"]
    bars = ax_fr.bar(names, frs, color=colors, width=0.52, edgecolor="#1E293B", lw=0.7)

    for bar, fr_pct in zip(bars, frs):
        sparsity = 100.0 - fr_pct
        ax_fr.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.9,
            f"FR: {fr_pct:.1f}%\n(Silent: {sparsity:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#1E293B",
        )

    ax_fr.set_title("(d) Layer-wise Firing Rate & Sparsity (10,000 MNIST Test Images)")
    ax_fr.set_ylabel("Average Firing Rate (%)")
    ax_fr.set_ylim(0, max(frs) * 1.38 + 3)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def plot_conv1_spike_maps(
    trace: dict[str, np.ndarray],
    label: int,
    T: int,
    save_path: Path,
    num_channels: int = 6,
) -> None:
    """绘制第 1 层脉冲编码器（Conv1 + BN + LIF）在不同时间步的 0/1 脉冲特征图。"""
    configure_plot_style()
    conv1_spikes = trace["conv1_spikes"]  # [T, 32, 28, 28]

    # 按通道平均发放率挑选活跃度适中、特征对比度鲜明的代表通道
    ch_fr = conv1_spikes.mean(axis=(0, 2, 3))  # [32]
    # 过滤掉几乎全 0 或几乎全 1 的通道，按活跃度降序挑出最具视觉区分度的通道
    valid = [i for i in range(len(ch_fr)) if 0.03 <= ch_fr[i] <= 0.45]
    if len(valid) < num_channels:
        valid = list(range(len(ch_fr)))
    selected = sorted(valid, key=lambda i: ch_fr[i], reverse=True)[:num_channels]

    fig = plt.figure(figsize=(14.5, 8.0), dpi=200)
    gs = fig.add_gridspec(T, num_channels + 1, width_ratios=[1.25] + [1.0] * num_channels)
    fig.suptitle(
        f"Layer-1 Spike Encoder Output (Conv1 + BN + LIF) on Digit '{label}' — Binary 0/1 Spikes Across T={T} Steps",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    # 左侧上半：原始灰度输入图
    ax_orig = fig.add_subplot(gs[0 : T // 2, 0])
    ax_orig.imshow(trace["image"], cmap="gray")
    ax_orig.set_title(f"Input Image\n(Digit {label})", fontsize=10.5)
    ax_orig.set_xticks([])
    ax_orig.set_yticks([])
    ax_orig.grid(False)

    # 左侧下半：所有 32 个通道在 T 个时间步上的平均空间脉冲活跃图
    ax_mean = fig.add_subplot(gs[T // 2 :, 0])
    spatial_fr = conv1_spikes.mean(axis=(0, 1))  # [28, 28]
    im = ax_mean.imshow(spatial_fr, cmap="inferno")
    ax_mean.set_title("Mean Spike Activity\n(32 ch x T steps)", fontsize=10.5)
    ax_mean.set_xticks([])
    ax_mean.set_yticks([])
    ax_mean.grid(False)
    cbar = fig.colorbar(im, ax=ax_mean, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=8)

    # 右侧矩阵：T 行（时间步 t=1..T） x num_channels 列（代表通道的 0/1 脉冲图）
    for row in range(T):
        for col_idx, ch in enumerate(selected):
            ax = fig.add_subplot(gs[row, col_idx + 1])
            spike_map = conv1_spikes[row, ch]  # [28, 28], 值为 0 或 1
            ax.imshow(spike_map, cmap="magma", vmin=0.0, vmax=1.0)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)

            if row == 0:
                ax.set_title(
                    f"Ch {ch}\n(FR={ch_fr[ch] * 100:.1f}%)",
                    fontsize=9.5,
                    fontweight="bold",
                )
            if col_idx == 0:
                ax.set_ylabel(f"t = {row + 1}", fontsize=10.5, fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize trained ConvSNN dynamics")
    parser.add_argument(
        "--sample-index",
        type=int,
        default=0,
        help="MNIST 测试集样本索引 (default: 0，数字 7)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    data_dir = repo_root / "data"
    ckpt_path = script_dir / "best_mnist_snn.pth"
    assets_dir = script_dir / "assets"

    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"未找到模型权重 {ckpt_path}，请先运行 train_mnist_snn.py 完成训练。"
        )

    net, ckpt = load_trained_model(ckpt_path, device)
    test_set = datasets.MNIST(
        root=str(data_dir),
        train=False,
        transform=transforms.ToTensor(),
        download=False,
    )

    print("Computing layer-wise firing rates across 10,000 MNIST test images...")
    layer_frs = compute_dataset_layer_firing_rates(net, test_set, device)
    for name, fr in layer_frs.items():
        print(f"  {name:15s}: FR = {fr * 100:5.2f}% | Sparsity = {(1.0 - fr) * 100:5.2f}%")

    image, label = test_set[args.sample_index]
    trace = trace_single_sample(net, image, device)
    pred = int(np.argmax(trace["out_fr"]))
    print(
        f"\nTraced test sample #{args.sample_index}: Ground Truth = {label}, "
        f"Pred = {pred}, Target FR = {trace['out_fr'][label]:.2f}"
    )

    dynamics_path = assets_dir / "snn_dynamics.png"
    conv1_path = assets_dir / "conv1_spike_maps.png"

    plot_snn_dynamics(
        trace=trace,
        label=label,
        layer_frs=layer_frs,
        T=ckpt["T"],
        tau=ckpt["tau"],
        best_acc=ckpt["best_acc"],
        save_path=dynamics_path,
    )
    plot_conv1_spike_maps(
        trace=trace,
        label=label,
        T=ckpt["T"],
        save_path=conv1_path,
    )

    print(f"Saved: {dynamics_path}")
    print(f"Saved: {conv1_path}")


if __name__ == "__main__":
    main()
