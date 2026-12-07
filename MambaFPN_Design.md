# MambaFPN：基于 YOLO 骨架思想的语言模型设计

> 版本：v1.0  
> 日期：2026-12-05  
> 作者：哥哥 & 白  
> 用途：设计文档，可直接交给专业实现者

---

## 1. 设计哲学

| YOLOv8 的思想 | 在语言模型中的对应 |
|---|---|
| Backbone 逐层下采样，提取多尺度特征 | Mamba Block 逐层压缩序列，捕捉多粒度语义 |
| Neck 的 FPN+PAN 融合多尺度 | 注意力机制融合不同压缩级别的特征 |
| 解耦头（分类/回归分离） | 内容头（预测词）+ 结构头（预测重要性）分离 |

**核心创新**：用**多头注意力作为可学习的下采样器**，替代 YOLO 的池化/步长卷积，实现词元序列的语义压缩。

---

## 2. 整体架构

```
输入词元 (B, L)
    ↓
Embedding (B, L, D)
    ↓
┌─────────────────────────────────────────┐
│  Stage 1: [Mamba Block × N₁]            │  ← 细粒度：局部语法
│           ↓ Attention Downsample (L→L/2)  │
│  Stage 2: [Mamba Block × N₂]            │  ← 中粒度：短语结构
│           ↓ Attention Downsample (L/2→L/4)│
│  Stage 3: [Mamba Block × N₃]            │  ← 粗粒度：全局语义
└─────────────────────────────────────────┘
    ↓
Neck: 多尺度特征融合（FPN 风格）
    ↓
┌─────────────────────────────────────────┐
│  解耦头                                  │
│  ├── 内容头: 预测下一个词 (Vocab)        │
│  └── 结构头: 预测词重要性/句法角色        │
└─────────────────────────────────────────┘
```

---

## 3. PyTorch 骨架代码

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional

# ============================================================
# 基础组件
# ============================================================

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization"""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * norm * self.weight


class MambaBlock(nn.Module):
    """
    简化的 Mamba Block（教学版，实际使用官方 CUDA 内核）
    核心：选择性状态空间 + 门控 + 残差
    """
    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2):
        super().__init__()
        self.d_model = d_model
        self.d_inner = d_model * expand
        self.d_state = d_state

        # 输入投影 + 门控
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)

        # 因果卷积（局部模式）
        self.conv1d = nn.Conv1d(
            self.d_inner, self.d_inner, 
            kernel_size=d_conv, padding=d_conv - 1,
            groups=self.d_inner, bias=False
        )

        # 选择性 SSM 参数投影
        self.x_proj = nn.Linear(self.d_inner, d_state * 2 + self.d_inner, bias=False)
        self.delta_proj = nn.Linear(self.d_inner, self.d_inner, bias=False)

        # 可学习参数
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32)))
        self.D = nn.Parameter(torch.ones(self.d_inner))

        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self.norm = RMSNorm(d_model)

    def forward(self, x):
        """
        x: (batch, seq_len, d_model)
        """
        batch, seq_len, _ = x.shape

        # 归一化 + 投影
        x_norm = self.norm(x)
        x_and_gate = self.in_proj(x_norm)
        x_inner, gate = x_and_gate.chunk(2, dim=-1)

        # 因果卷积
        x_conv = x_inner.transpose(1, 2)
        x_conv = self.conv1d(x_conv)[:, :, :seq_len]
        x_conv = x_conv.transpose(1, 2)
        x_conv = F.silu(x_conv)

        # 选择性 SSM（简化版，实际应使用并行扫描）
        ssm_params = self.x_proj(x_conv)
        delta = F.softplus(self.delta_proj(ssm_params[..., :self.d_inner]))
        B = ssm_params[..., self.d_inner:self.d_inner + self.d_state]
        C = ssm_params[..., self.d_inner + self.d_state:]

        A = -torch.exp(self.A_log)

        # 离散化
        deltaA = torch.exp(delta.unsqueeze(-1) * A)  # (B, L, d_inner, d_state)
        deltaB = delta.unsqueeze(-1) * B.unsqueeze(2)

        # 递归扫描（教学版，实际用并行扫描）
        h = torch.zeros(batch, self.d_inner, self.d_state, device=x.device, dtype=x.dtype)
        ys = []
        for t in range(seq_len):
            h = deltaA[:, t] * h + deltaB[:, t] * x_conv[:, t].unsqueeze(-1)
            y = torch.einsum('bns,bn->bs', h, C[:, t])
            ys.append(y)

        y = torch.stack(ys, dim=1)  # (B, L, d_inner)
        y = y + self.D * x_conv

        # 门控 + 输出投影
        y = y * F.silu(gate)
        out = self.out_proj(y)

        # 残差
        return x + out


class AttentionDownsample(nn.Module):
    """
    核心创新：用多头注意力做语义下采样

    原理：k 个可学习 Query 从 L 个词元中提取关键信息
    类比 YOLO 的池化，但保留语义重要性权重
    """
    def __init__(self, d_model: int, n_queries: int, num_heads: int = 8):
        super().__init__()
        self.n_queries = n_queries
        self.num_heads = num_heads

        # 可学习 Query（下采样锚点）
        self.queries = nn.Parameter(torch.randn(n_queries, d_model) * 0.02)

        # 多头注意力
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model, 
            num_heads=num_heads,
            batch_first=True
        )

        # 输出投影（可选，增加非线性）
        self.out_proj = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Linear(d_model * 2, d_model)
        )

    def forward(self, x, return_weights: bool = False):
        """
        x: (batch, L, d_model)
        return: (batch, n_queries, d_model)
        """
        batch = x.size(0)

        # 扩展 Query 到 batch
        q = self.queries.unsqueeze(0).expand(batch, -1, -1)

        # 注意力：Query 从 Key/Value（输入序列）中提取信息
        out, weights = self.attn(q, x, x, need_weights=return_weights)

        # 输出投影
        out = self.out_proj(out)

        if return_weights:
            return out, weights  # weights: (batch, n_queries, L) 可可视化
        return out


class AttentionUpsample(nn.Module):
    """
    Neck 用：上采样恢复序列长度（用于多尺度融合）
    """
    def __init__(self, d_model: int, target_len: int, num_heads: int = 8):
        super().__init__()
        self.target_len = target_len

        # 可学习 Query（上采样锚点）
        self.queries = nn.Parameter(torch.randn(target_len, d_model) * 0.02)

        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            batch_first=True
        )

    def forward(self, x):
        """
        x: (batch, L', d_model)  L' < target_len
        return: (batch, target_len, d_model)
        """
        batch = x.size(0)
        q = self.queries.unsqueeze(0).expand(batch, -1, -1)
        out, _ = self.attn(q, x, x)
        return out


# ============================================================
# 主干网络：多尺度 Mamba + 注意力下采样
# ============================================================

class MultiScaleBackbone(nn.Module):
    """
    类比 YOLO Backbone：逐层下采样，提取多尺度特征
    """
    def __init__(
        self,
        d_model: int = 768,
        n_layers: List[int] = [2, 2, 2],  # 每个 Stage 的 Mamba 层数
        downsample_ratios: List[float] = [0.5, 0.5],  # 每次下采样比例
        d_state: int = 16,
        num_heads: int = 8
    ):
        super().__init__()
        self.n_stages = len(n_layers)
        self.downsample_ratios = downsample_ratios

        # 每个 Stage：Mamba Block 序列 + 下采样（最后一个 Stage 不下采样）
        self.stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()

        for i in range(self.n_stages):
            # Mamba Blocks
            stage = nn.Sequential(*[
                MambaBlock(d_model, d_state)
                for _ in range(n_layers[i])
            ])
            self.stages.append(stage)

            # 下采样（除了最后一个 Stage）
            if i < self.n_stages - 1:
                # 下采样后的长度由 forward 时动态决定，这里只存比例
                self.downsamples.append(downsample_ratios[i])
            else:
                self.downsamples.append(None)

    def forward(self, x) -> List[torch.Tensor]:
        """
        x: (batch, L, d_model)
        return: 多尺度特征列表 [P1, P2, P3, ...]
        """
        features = []
        current_len = x.size(1)

        for i, (stage, ratio) in enumerate(zip(self.stages, self.downsamples)):
            # 当前 Stage 的 Mamba 处理
            x = stage(x)
            features.append(x)  # 保存当前尺度

            # 下采样
            if ratio is not None:
                new_len = int(current_len * ratio)
                downsample = AttentionDownsample(
                    x.size(-1), new_len
                ).to(x.device)  # 实际应预创建，这里简化

                # 实际实现应在 __init__ 预创建所有下采样层
                # 这里为了骨架清晰，简化处理
                x = downsample(x)
                current_len = new_len

        return features  # [P1(L), P2(L/2), P3(L/4), ...]


# ============================================================
# Neck：多尺度特征融合（FPN 风格）
# ============================================================

class FPNNeck(nn.Module):
    """
    类比 YOLO Neck：自顶向下 + 自底向上融合
    """
    def __init__(self, d_model: int, num_scales: int, num_heads: int = 8):
        super().__init__()
        self.num_scales = num_scales

        # 自顶向下：深层语义上采样，与浅层融合
        self.top_down = nn.ModuleList([
            AttentionUpsample(d_model, target_len=0)  # target_len 动态设置
            for _ in range(num_scales - 1)
        ])

        # 自底向上：浅层细节下采样，与深层融合（可选，PAN 风格）
        self.bottom_up = nn.ModuleList([
            AttentionDownsample(d_model, n_queries=0)  # n_queries 动态设置
            for _ in range(num_scales - 1)
        ])

        # 融合后的统一投影
        self.fusion_proj = nn.Sequential(
            nn.Linear(d_model * num_scales, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model)
        )

    def forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        """
        features: [P1(L), P2(L/2), P3(L/4), ...]
        return: (batch, L, d_model) 融合后的特征
        """
        # 自顶向下路径
        fused = [features[-1]]  # 从最深开始
        for i in range(len(features) - 2, -1, -1):
            # 上采样到当前尺度
            target_len = features[i].size(1)
            upsample = AttentionUpsample(features[i].size(-1), target_len).to(features[i].device)
            deep = upsample(fused[-1])

            # 融合（相加或拼接）
            fused.append(deep + features[i])

        # 反转回 [P1, P2, P3]
        fused = fused[::-1]

        # 自底向上路径（可选）
        # ...

        # 统一投影到原始长度 L
        target_len = features[0].size(1)
        aligned = []
        for feat in fused:
            if feat.size(1) != target_len:
                upsample = AttentionUpsample(feat.size(-1), target_len).to(feat.device)
                feat = upsample(feat)
            aligned.append(feat)

        # 拼接 + 融合
        concat = torch.cat(aligned, dim=-1)  # (B, L, d_model * num_scales)
        out = self.fusion_proj(concat)  # (B, L, d_model)

        return out


# ============================================================
# 解耦头
# ============================================================

class DecoupledHead(nn.Module):
    """
    类比 YOLO 解耦头：分类和回归分离

    内容头：预测下一个词（语义）
    结构头：预测词的重要性/句法角色（辅助任务）
    """
    def __init__(self, d_model: int, vocab_size: int, n_classes: int = 2):
        super().__init__()

        # 共享特征提取
        self.shared = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Linear(d_model * 2, d_model)
        )

        # 内容头：预测下一个词
        self.content_head = nn.Linear(d_model, vocab_size)

        # 结构头：预测词重要性（0-1）或句法角色
        self.structure_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, n_classes)  # 二分类：重要/不重要
        )

    def forward(self, x):
        """
        x: (batch, L, d_model)
        return: 
            content_logits: (batch, L, vocab_size)
            structure_logits: (batch, L, n_classes)
        """
        feat = self.shared(x)
        content = self.content_head(feat)
        structure = self.structure_head(feat)
        return content, structure


# ============================================================
# 完整模型
# ============================================================

class MambaFPN(nn.Module):
    """
    完整思想实现：
    - Mamba 提特征（局部 + 全局）
    - 注意力下采样（语义压缩）
    - FPN Neck（多尺度融合）
    - 解耦头（内容 + 结构）
    """
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 768,
        n_layers: List[int] = [2, 2, 2],
        downsample_ratios: List[float] = [0.5, 0.5],
        d_state: int = 16,
        num_heads: int = 8,
        max_len: int = 4096
    ):
        super().__init__()

        # 词嵌入
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)

        # 主干
        self.backbone = MultiScaleBackbone(
            d_model, n_layers, downsample_ratios, d_state, num_heads
        )

        # Neck
        self.neck = FPNNeck(d_model, len(n_layers), num_heads)

        # 解耦头
        self.head = DecoupledHead(d_model, vocab_size)

        # 最终归一化
        self.final_norm = RMSNorm(d_model)

    def forward(self, input_ids, return_aux: bool = False):
        """
        input_ids: (batch, L)
        return: 
            content_logits: (batch, L, vocab_size)
            structure_logits: (batch, L, 2)  [可选]
        """
        # 嵌入 + 位置编码
        x = self.embedding(input_ids)
        x = x + self.pos_encoding[:, :x.size(1)]

        # 主干：多尺度特征
        features = self.backbone(x)  # [P1, P2, P3]

        # Neck：融合
        fused = self.neck(features)  # (B, L, D)

        # 最终归一化
        fused = self.final_norm(fused)

        # 解耦头
        content, structure = self.head(fused)

        if return_aux:
            return content, structure, features
        return content, structure


# ============================================================
# 使用示例
# ============================================================

if __name__ == "__main__":
    # 配置
    vocab_size = 50000
    batch_size = 2
    seq_len = 512

    # 模型
    model = MambaFPN(
        vocab_size=vocab_size,
        d_model=768,
        n_layers=[2, 2, 2],      # 3 个 Stage，各 2 层 Mamba
        downsample_ratios=[0.5, 0.5],  # 每次压缩一半
        d_state=16,
        num_heads=8
    )

    # 输入
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))

    # 前向
    content_logits, structure_logits = model(input_ids)

    print(f"内容头输出: {content_logits.shape}")      # (2, 512, 50000)
    print(f"结构头输出: {structure_logits.shape}")    # (2, 512, 2)

    # 参数量
    total = sum(p.numel() for p in model.parameters())
    print(f"总参数量: {total / 1e6:.1f}M")
```

---

## 4. 关键设计决策（需要专业实现者注意）

| 问题 | 建议方案 | 原因 |
|---|---|---|
| **Mamba 实现** | 使用官方 `mamba-ssm` 库 | 教学版太慢，实际必须用 CUDA 内核 |
| **下采样 Query 初始化** | 正弦位置编码 + 可学习 | 保留位置信息，避免学偏 |
| **多尺度融合方式** | 先拼接再投影，而非逐层相加 | 保留更多跨尺度交互 |
| **结构头监督** | 用 TF-IDF 或句法分析结果作为伪标签 | 无需人工标注 |
| **训练策略** | 先预训练内容头，再联合训练结构头 | 避免辅助任务干扰主任务 |

---

## 5. 和现有工作的区别（创新点）

| 工作 | 下采样方式 | 多尺度融合 | 解耦头 |
|---|---|---|---|
| Perceiver IO | 注意力 | 无 | 无 |
| Hymba | 无（并行结构） | 简单拼接 | 无 |
| **MambaFPN（本设计）** | **注意力（可学习）** | **FPN 风格（双向）** | **内容+结构分离** |

**故事线**："我们首次将 YOLO 的多尺度检测思想引入语言模型，用注意力作为可学习的语义下采样器，实现高效的多粒度特征提取与解耦预测。"

---

## 6. 后续可扩展方向

1. **双向扫描**：Mamba 目前只向前扫描，可参考 VMamba 加入反向
2. **动态下采样比例**：根据输入长度自适应调整压缩率
3. **结构头辅助任务**：句法分析、词性标注、重要性打分
4. **知识蒸馏**：用大模型（如 Qwen-72B）蒸馏内容头

---

## 7. 参考

- Mamba: Linear-Time Sequence Modeling with Selective State Spaces (Gu & Dao, 2023)
- VMamba: Visual State Space Models (Liu et al., 2024)
- Perceiver IO: A General Architecture for Structured Inputs & Outputs (Jaegle et al., 2021)
- Hymba: A Hybrid-head Architecture for Small Language Models (NVIDIA, 2024)
- YOLOv8: Ultralytics (2023)
