"""MambaFPN 基础组件（优化版）。

相对设计文档骨架的改动：
1. AttentionDownsample / AttentionUpsample 在 __init__ 中预创建，
   用「query bank + 运行时线性插值」支持任意序列长度（文档骨架在
   forward 里临时 new 模块，参数每次前向都会重置，无法训练）。
2. 选择性 SSM 的递归扫描改为分块 Hillis-Steele 并行扫描，
   纯 PyTorch 实现，内存随 chunk_size 有界；若安装了官方
   mamba_ssm CUDA 内核则自动优先使用。
3. 扫描内部用 fp32 累加，避免长序列下精度损失。
4. DecoupledHead 的内容头可与 Embedding 权重共享（weight tying）。
"""

import math
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # 官方 CUDA 内核，装了就自动用
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
    _HAS_MAMBA_SSM = True
except ImportError:
    selective_scan_fn = None
    _HAS_MAMBA_SSM = False


def sinusoidal_table(n: int, dim: int) -> torch.Tensor:
    """标准正弦位置编码表 (n, dim)，用作 query bank 初始化。"""
    pos = torch.arange(n, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
    table = torch.zeros(n, dim)
    table[:, 0::2] = torch.sin(pos * div)
    table[:, 1::2] = torch.cos(pos * div)
    return table


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() * norm).type_as(x) * self.weight


def _hillis_steele_scan(a: torch.Tensor, b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """对线性递推 h_t = a_t * h_{t-1} + b_t 做 Hillis-Steele 包含扫描。

    a, b: (B, T, N, S)。返回 (累积乘积, 零初始状态下的 h)。
    递推复合 (a_l, b_l) ∘ (a_r, b_r) = (a_l * a_r, a_r * b_l + b_r) 满足结合律，
    因此 log2(T) 步即可并行完成。
    """
    T = a.size(1)
    shift = 1
    while shift < T:
        # a 的前缀用乘法单位元 1 填充，b 用加法单位元 0 填充
        a_prev = F.pad(a, (0, 0, 0, 0, shift, 0), value=1.0)[:, :T]
        b_prev = F.pad(b, (0, 0, 0, 0, shift, 0))[:, :T]
        b = b + a * b_prev
        a = a * a_prev
        shift *= 2
    return a, b


def selective_scan(
    x: torch.Tensor,      # (B, L, N) 输入
    delta: torch.Tensor,  # (B, L, N) 步长
    A: torch.Tensor,      # (S,) 状态矩阵（对通道共享，与文档一致）
    B: torch.Tensor,      # (B, L, S)
    C: torch.Tensor,      # (B, L, S)
    D: torch.Tensor,      # (N,) 跳连
    chunk_size: int = 256,
    initial_state: Optional[torch.Tensor] = None,  # (B, N, S) 上一段序列的末态
) -> Tuple[torch.Tensor, torch.Tensor]:
    """分块并行选择性扫描，返回 (y, final_state)。

    y: (B, L, N)；final_state: (B, N, S) 可用于跨段/跨对话续传。
    内存只与 chunk_size 有关；块内 Hillis-Steele 并行，块间顺序传递状态。
    """
    batch, L, N = x.shape
    S = A.shape[0]
    orig_dtype = x.dtype

    x, delta, B, C = x.float(), delta.float(), B.float(), C.float()
    A = A.float()
    dA_all = torch.exp(delta.unsqueeze(-1) * A)              # (B, L, N, S)
    dBx_all = (delta * x).unsqueeze(-1) * B.unsqueeze(2)     # (B, L, N, S)

    if initial_state is None:
        h = x.new_zeros(batch, N, S)
    else:
        h = initial_state.to(x.dtype)
    ys = []
    for start in range(0, L, chunk_size):
        end = min(start + chunk_size, L)
        dA = dA_all[:, start:end]
        dBx = dBx_all[:, start:end]
        a_cum, h_chunk = _hillis_steele_scan(dA, dBx)
        # 加入块初状态贡献：h_t += (prod_{s<=t} a_s) * h_start
        h_chunk = h_chunk + a_cum * h.unsqueeze(1)
        h = h_chunk[:, -1]
        ys.append(torch.einsum('blns,bls->bln', h_chunk, C[:, start:end]))

    y = torch.cat(ys, dim=1) + D.float() * x
    return y.to(orig_dtype), h


class MambaBlock(nn.Module):
    """选择性 SSM Block（pre-norm + 门控 + 残差）。

    有官方 mamba_ssm 且输入在 CUDA 上时走 CUDA 内核，否则用纯 PyTorch
    分块并行扫描。
    """

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4,
                 expand: int = 2, chunk_size: int = 256):
        super().__init__()
        self.d_model = d_model
        self.d_inner = d_model * expand
        self.d_state = d_state
        self.d_conv = d_conv
        self.chunk_size = chunk_size

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            self.d_inner, self.d_inner, kernel_size=d_conv,
            padding=d_conv - 1, groups=self.d_inner, bias=False,
        )
        self.x_proj = nn.Linear(self.d_inner, d_state * 2 + self.d_inner, bias=False)
        self.delta_proj = nn.Linear(self.d_inner, self.d_inner, bias=False)

        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32)))
        self.D = nn.Parameter(torch.ones(self.d_inner))

        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self.norm = RMSNorm(d_model)

    def forward(self, x: torch.Tensor, state: Optional[dict] = None):
        """
        Args:
            x: (B, L, D)
            state: 上一段的 {'ssm': (B, N, S) fp32, 'conv': (B, d_inner, d_conv-1)}，
                   None 表示从零状态开始。
        Returns:
            y: (B, L, D)
            new_state: 本段末状态（结构与输入 state 相同，可用于跨段续传）
        """
        seq_len = x.size(1)
        x_norm = self.norm(x)
        x_inner, gate = self.in_proj(x_norm).chunk(2, dim=-1)

        # 因果卷积：有缓存时拼接上一段末尾的 d_conv-1 帧，保证无缝续传
        if state is not None and state.get('conv') is not None:
            x_in = torch.cat([state['conv'], x_inner.transpose(1, 2)], dim=2)
            x_conv = self.conv1d(x_in)[:, :, self.d_conv - 1:self.d_conv - 1 + seq_len]
        else:
            x_conv = self.conv1d(x_inner.transpose(1, 2))[:, :, :seq_len]
        new_conv = x_in[:, :, -self.d_conv + 1:] if state is not None and state.get('conv') is not None \
            else x_inner.transpose(1, 2)[:, :, -self.d_conv + 1:]
        x_conv = x_conv.transpose(1, 2)
        x_conv = F.silu(x_conv)

        ssm_params = self.x_proj(x_conv)
        delta = F.softplus(self.delta_proj(ssm_params[..., :self.d_inner]))
        B = ssm_params[..., self.d_inner:self.d_inner + self.d_state]
        C = ssm_params[..., self.d_inner + self.d_state:]
        A = -torch.exp(self.A_log)

        if _HAS_MAMBA_SSM and x.is_cuda:
            # 官方内核不支持外部状态，走内核时退回零状态（仅影响分段续传精度）
            y = selective_scan_fn(
                x_conv.transpose(1, 2).contiguous(),
                delta.transpose(1, 2).contiguous(),
                A.unsqueeze(0).expand(self.d_inner, -1).contiguous(),
                B.transpose(1, 2).contiguous(),
                C.transpose(1, 2).contiguous(),
                D=self.D, z=None, delta_bias=None, delta_softplus=False,
            ).transpose(1, 2)
            y = y + self.D * x_conv
            new_ssm = None
        else:
            y, new_ssm = selective_scan(
                x_conv, delta, A, B, C, self.D, self.chunk_size,
                initial_state=None if state is None else state.get('ssm'),
            )

        y = y * F.silu(gate)
        return x + self.out_proj(y), {'ssm': new_ssm, 'conv': new_conv}


class _InterpolatedQueryBank(nn.Module):
    """长度无关的可学习 query bank：初始化用正弦表，运行时插值到任意长度。"""

    def __init__(self, max_queries: int, d_model: int):
        super().__init__()
        init = sinusoidal_table(max_queries, d_model) + \
            torch.randn(max_queries, d_model) * 0.02
        self.queries = nn.Parameter(init)

    def get(self, n: int, batch: int) -> torch.Tensor:
        q = self.queries
        if n != q.size(0):
            q = F.interpolate(q.T.unsqueeze(0), size=n, mode='linear',
                              align_corners=True).squeeze(0).T
        return q.unsqueeze(0).expand(batch, -1, -1)


def _causal_down_mask(n: int, L: int, device) -> torch.Tensor:
    """下采样严格因果掩码：query i 只能 attend kv[0 : max(1, i·L/n)]。

    为什么不是 (i+1)·L/n：摘要 i 经 FPN 对齐后服务于位置 t ≥ i·L/n - 1，
    其中最早被服务的是位置 i·L/n - 1，因此摘要内不得包含 ≥ i·L/n 的词，
    否则该词的"未来"会回流到早于它的位置。
    """
    bounds = torch.arange(n, device=device, dtype=torch.float32) * (L / n)
    bounds = torch.clamp(bounds, min=1.0)  # query 0 至少能看到第 0 个词
    pos = torch.arange(L, device=device, dtype=torch.float32).unsqueeze(0)
    return (pos >= bounds.unsqueeze(1))  # True = 屏蔽


class AttentionDownsample(nn.Module):
    """多头注意力下采样器：n 个 query 从 L 个词元中抽取语义（L -> n）。

    Args:
        ratio: 压缩比例，运行时 n = int(L * ratio)，对变长输入自适应。
        max_len: query bank 容量上限（按最大输入长度估计）。
        causal: True 时用块因果掩码（语言模型必须开启，防止未来泄漏）。
    """

    def __init__(self, d_model: int, ratio: float = 0.5, num_heads: int = 8,
                 max_len: int = 4096, causal: bool = True):
        super().__init__()
        self.ratio = ratio
        self.causal = causal
        self.bank = _InterpolatedQueryBank(max(1, math.ceil(max_len * ratio)), d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads, batch_first=True)
        self.norm = RMSNorm(d_model)
        self.out_proj = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(self, x: torch.Tensor, return_weights: bool = False):
        batch, L, _ = x.shape
        n = max(1, int(L * self.ratio))
        q = self.bank.get(n, batch)
        kv = self.norm(x)
        attn_mask = _causal_down_mask(n, L, x.device) if self.causal else None
        out, weights = self.attn(q, kv, kv, attn_mask=attn_mask,
                                 need_weights=return_weights)
        out = out + self.out_proj(out)
        if return_weights:
            return out, weights
        return out


class AttentionUpsample(nn.Module):
    """注意力上采样器：用插值后的 query bank 把 (B, L', D) 恢复到任意 target_len。

    causal=True 时 query（对应目标位置 t）只能 attend kv 中 ≤ t·L'/target_len 的部分，
    与 AttentionDownsample 的块因果规则配套，保证全程无未来泄漏。
    """

    def __init__(self, d_model: int, num_heads: int = 8, max_len: int = 4096,
                 causal: bool = True):
        super().__init__()
        self.bank = _InterpolatedQueryBank(max_len, d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads, batch_first=True)
        self.norm = RMSNorm(d_model)
        self.causal = causal

    def forward(self, x: torch.Tensor, target_len: int) -> torch.Tensor:
        batch, L_kv, _ = x.shape
        q = self.bank.get(target_len, batch)
        kv = self.norm(x)
        if self.causal:
            # query t 允许看到 kv[0 : (t+1)·L_kv/target_len]
            bounds = (torch.arange(target_len, device=x.device, dtype=torch.float32) + 1) \
                * (L_kv / target_len)
            pos = torch.arange(L_kv, device=x.device, dtype=torch.float32).unsqueeze(0)
            attn_mask = pos >= bounds.unsqueeze(1)
        else:
            attn_mask = None
        out, _ = self.attn(q, kv, kv, attn_mask=attn_mask)
        # 因果全局残差：query t 只取 kv[0 : (t+1)·L_kv/target_len] 的均值，
        # 不能直接用 x.mean（会泄漏未来）
        if self.causal:
            bounds = ((torch.arange(target_len, device=x.device, dtype=torch.float32) + 1)
                      * L_kv / target_len).unsqueeze(1)                    # (T,1)
            pos = torch.arange(L_kv, device=x.device, dtype=torch.float32).unsqueeze(0)
            w = (pos < bounds).float()                                      # (T, L_kv)
            mean = torch.einsum('tl,bld->btd', w / w.sum(1, keepdim=True), kv)
        else:
            mean = x.mean(dim=1, keepdim=True).expand(-1, target_len, -1)
        return out + mean


def _causal_interp(x: torch.Tensor, target_len: int) -> torch.Tensor:
    """因果线性插值：把 (B, L, D) 上采样到 target_len。

    输出位置 t 只允许来自输入位置 ≤ floor((t+1)·L/target_len - 1)，
    与注意力侧的块因果规则一致。F.interpolate 的双邻点插值会越过该界限
    （右邻点可能在未来），因此单独实现。
    """
    B, L, D = x.shape
    coord = torch.arange(target_len, device=x.device, dtype=torch.float32) \
        * (L - 1) / max(1, target_len - 1)                       # 目标→源坐标
    limit = (torch.arange(target_len, device=x.device, dtype=torch.float32) + 1) \
        * L / target_len - 1                                    # 允许的最后一个源位置
    p = torch.minimum(coord, limit.clamp(min=0))
    p0 = p.floor().long().clamp(max=L - 1)
    p1 = (p0 + 1).clamp(max=L - 1)
    w1 = (p - p0.float()).clamp(0, 1)                         # (T,)
    # 右邻点若越过因果界限，丢弃其权重（只用左邻点，退化为最近邻）
    w1 = (w1 * (p1.float() <= limit).float()).unsqueeze(-1)   # (T, 1)
    return x[:, p0] * (1 - w1) + x[:, p1] * w1


class FPNNeck(nn.Module):
    """FPN（可选 PAN）多尺度融合。

    自顶向下：深层语义经 AttentionUpsample 对齐到浅层长度后融合；
    可选自底向上：浅层细节再压回深层（PAN 风格）；
    最后把各尺度特征对齐到原始长度，拼接 + 投影。
    所有子模块在 __init__ 预创建，支持变长输入。
    """

    def __init__(self, in_dims: List[int], d_model: int, num_heads: int = 8,
                 max_len: int = 4096, bottom_up: bool = False):
        super().__init__()
        self.num_scales = len(in_dims)
        self.d_model = d_model

        # 各尺度输入维度统一到 d_model
        self.lateral = nn.ModuleList([
            nn.Linear(c, d_model) if c != d_model else nn.Identity()
            for c in in_dims
        ])

        self.top_down = nn.ModuleList([
            AttentionUpsample(d_model, num_heads, max_len)
            for _ in range(self.num_scales - 1)
        ])
        self.td_fuse = nn.ModuleList([
            nn.Sequential(nn.Linear(d_model * 2, d_model), nn.SiLU(),
                          nn.Linear(d_model, d_model))
            for _ in range(self.num_scales - 1)
        ])

        self.bottom_up = None
        if bottom_up:
            self.bottom_up = nn.ModuleList([
                AttentionDownsample(d_model, 1.0, num_heads, max_len)
                for _ in range(self.num_scales - 1)
            ])

        self.fusion_proj = nn.Sequential(
            nn.Linear(d_model * self.num_scales, d_model * 2),
            nn.SiLU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.out_norm = RMSNorm(d_model)

    def forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        feats = [lat(f) for lat, f in zip(self.lateral, features)]
        target_len = feats[0].size(1)

        # 自顶向下
        fused = [feats[-1]]
        for i in range(self.num_scales - 2, -1, -1):
            deep = self.top_down[self.num_scales - 2 - i](
                fused[-1], target_len=feats[i].size(1))
            fused.append(feats[i] + self.td_fuse[self.num_scales - 2 - i](
                torch.cat([feats[i], deep], dim=-1)))
        fused = fused[::-1]

        # 可选自底向上（PAN）
        if self.bottom_up is not None:
            out_bu = [fused[0]]
            for i in range(1, self.num_scales):
                ratio = fused[i].size(1) / fused[i - 1].size(1)
                down = self.bottom_up[i - 1]
                shallow = down(fused[i - 1]) if ratio < 1 else fused[i - 1]
                if shallow.size(1) != fused[i].size(1):
                    shallow = _causal_interp(shallow, fused[i].size(1))
                out_bu.append(fused[i] + shallow)
            fused = out_bu

        # 对齐到原始长度，拼接融合
        aligned = []
        for feat in fused:
            if feat.size(1) != target_len:
                feat = _causal_interp(feat, target_len)
            aligned.append(feat)
        out = self.fusion_proj(torch.cat(aligned, dim=-1))
        return self.out_norm(out + feats[0])


class DecoupledHead(nn.Module):
    """解耦头：内容头预测下一个词，结构头预测词重要性/句法角色。

    tie_embeddings=True 时内容头与输入 Embedding 共享权重（需模型层调用
    tie()，省一份 vocab_size x d_model 参数，同时通常提升收敛）。
    """

    def __init__(self, d_model: int, vocab_size: int, n_classes: int = 2,
                 tie_embeddings: bool = True):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.content_head = nn.Linear(d_model, vocab_size, bias=False)
        self.structure_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, n_classes),
        )
        self.tie_embeddings = tie_embeddings
        if not tie_embeddings:
            self.content_head.weight = nn.Parameter(
                torch.empty(vocab_size, d_model))
            nn.init.normal_(self.content_head.weight, std=0.02)

    def tie(self, embedding: nn.Embedding):
        if self.tie_embeddings:
            self.content_head.weight = embedding.weight

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.shared(x)
        return self.content_head(feat), self.structure_head(feat)
