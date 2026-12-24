# AI & SNN Journey (`ai-snn-journey`)

个人**类脑视觉识别 / 脉冲神经网络（SNN）科研基础**与 **AI 应用 / Agent 工程实践**双线学习与项目仓库。

---

## 项目路线图与进度

| 模块 | 方向 | 内容 | 状态 |
| :--- | :--- | :--- | :---: |
| [`01_snn_vision/`](01_snn_vision/README.md) | 类脑视觉 / SNN | 基于 SpikingJelly 的 4 层 ConvSNN MNIST 分类（**99.12%** 测试准确率）+ 膜电位与脉冲特征图可视化 | 已完成 |
| `02_ai_agent/` | AI 应用 / Agent 工程 | Tool-Calling / ReAct Agent 实战项目 | 规划中 |

---

## 实验亮点预览：`01_snn_vision`

- **模型**：4 层卷积脉冲神经网络（`Conv1-LIF → Conv2-LIF → FC1-LIF → FC2-LIF`），直接编码（$T=4$）、Hard Reset（$V_{\text{reset}}=0.0$）、`ATan` 替代梯度
- **指标**：GTX 1650 上 5 Epoch 测试准确率 **99.12%**，全测试集卷积层脉冲稀疏度高达 **94.3% ~ 96.4%**
- **详细图文报告与原理解析**：👉 [查看 01_snn_vision/README.md](01_snn_vision/README.md)

![ConvSNN Internal Dynamics on MNIST](01_snn_vision/assets/snn_dynamics.png)

---

## 环境配置

本项目使用 [`uv`](https://docs.astral.sh/uv/) 管理 Python 3.12+ 依赖，并显式配置 PyTorch CUDA 12.6 源：

```powershell
# 同步依赖环境
uv sync

# 运行第一个 SNN 训练实验
uv run python 01_snn_vision/train_mnist_snn.py

# 生成 SNN 内部动力学与脉冲特征图可视化
uv run python 01_snn_vision/visualize_snn.py
```
