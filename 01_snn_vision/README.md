# 01 — 类脑脉冲神经网络（ConvSNN）MNIST 视觉分类与动力学可视化

本实验基于 **PyTorch + SpikingJelly 2.x** 实现了一个 4 层卷积脉冲神经网络（Convolutional Spiking Neural Network, **CSNN**），在 **MNIST** 手写数字数据集上仅用 **$T = 4$ 个时间步**、**5 个 Epoch** 即达到 **99.12%** 测试准确率，并对网络内部的 **LIF 膜电位动态、脉冲光栅、逐层稀疏度以及首层脉冲编码特征图** 进行了完整可视化分析。

---

## 1. 核心设计亮点

| 维度 | 本实验实现 | 说明 |
| :--- | :--- | :--- |
| **神经元模型** | `LIFNode`（$\tau = 2.0, V_{\text{th}} = 1.0$） | Leaky Integrate-and-Fire 漏电积分发放神经元 |
| **重置机制** | **Hard Reset**（$V_{\text{reset}} = 0.0$） | 每次越阈发放脉冲后，膜电位立即硬重置回 `0.0` |
| **输入编码** | **直接编码（Direct Coding）** | 将静态图像沿时间维 `expand` 到 `[T, N, 1, 28, 28]`，首层 `Conv-BN-LIF` 充当可学习脉冲编码器 |
| **反向传播** | **替代梯度（Surrogate Gradient, `ATan`）** | 前向严格使用 0/1 阶跃函数，反向用平滑的 $\arctan$ 导数实现时空反传（BPTT） |
| **输出解码** | **速率编码（Rate Coding）** | 对输出层 10 个神经元在 $T$ 步内的 0/1 脉冲求时间平均，以 one-hot MSE 监督 |
| **并行模式** | **多步模式（`step_mode="m"`）** | 利用 `spikingjelly.activation_based.layer` 合并 `[T, N, ...]` 实现 GPU 高效并行 |

---

## 2. 网络结构与张量形状演变

只有第 1 层 `Conv2d` 接收原始连续像素输入；从第 1 个 `LIFNode` 输出起，后续所有卷积层与全连接层均运行在 **纯 0/1 脉冲域**：

```text
Input Image:       [N, 1, 28, 28]            (连续灰度像素 [0, 1])
   │ expand(T=4)
   ▼
x_seq:             [4, N, 1, 28, 28]
   ├─ Block 1: Conv2d(1→32, k=3, p=1) + BN + LIF + MaxPool2d(2)  → [4, N, 32, 14, 14] (0/1 Spikes)
   ├─ Block 2: Conv2d(32→64, k=3, p=1) + BN + LIF + MaxPool2d(2) → [4, N, 64, 7, 7]   (0/1 Spikes)
   ├─ Flatten:                                                    → [4, N, 3136]
   ├─ FC 1:    Linear(3136→256) + LIF                             → [4, N, 256]        (0/1 Spikes)
   └─ FC 2:    Linear(256→10) + LIF                               → [4, N, 10]         (0/1 Spikes)
   │ mean(dim=0)
   ▼
Output Firing Rate: [N, 10]                  (10 个类别在 T=4 步内的平均发放率)
```

---

## 3. 实验结果（NVIDIA GeForce GTX 1650）

- **默认配置**：`T=4`, `tau=2.0`, `batch_size=128`, `optimizer=Adam(lr=1e-3)`, `loss=MSE(out_fr, one_hot)`, `seed=42`

| Epoch | 耗时 | Train Loss | Train Acc | Test Loss | Test Acc | Out Avg FR |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 01/05 | 57.36s | 0.0089 | 94.64% | 0.0027 | 98.48% | 0.100 |
| 02/05 | 47.94s | 0.0025 | 98.71% | 0.0023 | 98.70% | 0.100 |
| 03/05 | 48.73s | 0.0017 | 99.18% | 0.0020 | 98.76% | 0.100 |
| **04/05** | **49.94s** | **0.0013** | **99.42%** | **0.0016** | **99.12%** | **0.100** |
| 05/05 | 52.40s | 0.0010 | 99.55% | 0.0016 | 99.04% | 0.100 |

---

## 4. 可视化分析：看见 SNN 内部是如何工作的

### 4.1 膜电位动力学、脉冲光栅与全测试集逐层稀疏度

![ConvSNN Internal Dynamics on MNIST](assets/snn_dynamics.png)

**核心现象解读：**
1. **清晰的“充电 → 越阈发放 → Hard Reset”锯齿波（图 b）**：
   - 当输入手写数字 `7` 时，目标神经元（蓝线，Class 7）在 $t = 1, 2, 3, 4$ 每一步都迅速充电冲破阈值 $V_{\text{th}} = 1.0$（红色星号 `★` 处发射 `1` 脉冲），随后立刻被 **Hard Reset** 拉回 $V_{\text{reset}} = 0.0$；
   - 其余 9 个竞争神经元全部被抑制在负膜电位区间（`0` 到 `-3.1`），全程保持静默。
2. **极度干净的输出脉冲光栅（图 c）**：
   - 10 个输出神经元 × 4 个时间步中，仅第 `7` 行在全部 4 步发放脉冲（发放率 `1.00`），其余 9 行零发放（`0.00`），分类边界极为分明。
3. **事件驱动的低功耗基础——高脉冲稀疏度（图 d）**：
   - 在全部 **10,000 张 MNIST 测试集** 上统计各 LIF 层平均发放率：

| 脉冲层 | 平均发放率 (FR) | 静默率 / 稀疏度 (`1 - FR`) | 角色解读 |
| :--- | :---: | :---: | :--- |
| `Conv1-LIF` | **3.61%** | **96.39%** | 浅层边缘编码，背景像素几乎不产生脉冲 |
| `Conv2-LIF` | **5.70%** | **94.30%** | 脉冲域空间语义提取，依然保持超 94% 稀疏 |
| `FC1-LIF` | **41.21%** | **58.79%** | 分类瓶颈层汇总全局语义，信息最密集 |
| `FC2-LIF (Out)` | **9.96%** | **90.04%** | 10 选 1 速率读出，理想值恰好为 10.0% |

---

### 4.2 第 1 层脉冲编码器（Conv1 + BN + LIF）0/1 脉冲特征图

![Layer-1 Spike Encoder Output on Digit 7](assets/conv1_spike_maps.png)

**核心现象解读：**
- 左侧展示了输入灰度图（数字 `7`）以及全部 32 个通道在 4 个时间步上的平均空间脉冲热力图：脉冲高度集中在笔画轮廓上，黑色背景几乎零触发。
- 右侧展示了 6 个代表性卷积通道在 $t = 1 \dots 4$ 的纯二值 `0/1` 脉冲特征图：
  - **通道分工**：不同卷积核自发学出了对横笔、斜笔与拐角的不同敏感度（如 `Ch 3`、`Ch 20` 对上横杠与斜杠均敏感，`Ch 14` 则更专注斜杠与左上端点）；
  - **时间演化**：对比 `t=1` 与 `t=2..4` 可以看到，由于 LIF 神经元存在膜电位积分与硬重置，$t=1$ 步脉冲较稀疏，随着时间步推进，笔画细节在脉冲序列中逐步补全并呈现动态节律。

---

## 5. 快速复现

在仓库根目录 `ai-snn-journey` 下执行：

```powershell
# 1. 训练 ConvSNN（默认 5 epochs，T=4，tau=2.0，最优权重保存至 01_snn_vision/best_mnist_snn.pth）
uv run python 01_snn_vision/train_mnist_snn.py

# 可选：自定义超参做消融实验（例如 T=2 或 tau=4.0）
uv run python 01_snn_vision/train_mnist_snn.py --T 2 --tau 4.0 --epochs 5

# 2. 生成动力学与脉冲特征图可视化（输出至 01_snn_vision/assets/）
uv run python 01_snn_vision/visualize_snn.py --sample-index 0
```

---

## 6. 文件清单

- [train_mnist_snn.py](train_mnist_snn.py)：ConvSNN 模型定义、训练与评估主脚本
- [visualize_snn.py](visualize_snn.py)：膜电位追踪、全测试集发放率统计与高清图表生成脚本
- `assets/snn_dynamics.png`：膜电位动态 + 脉冲光栅 + 逐层稀疏度四宫格总览图
- `assets/conv1_spike_maps.png`：第 1 层脉冲编码器 0/1 特征图跨时间步演化图
