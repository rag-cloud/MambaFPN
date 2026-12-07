"""ultralytics 风格的模型构建：改 .yaml 即可调整框架。

yaml 中每层写作 [from, repeats, module, args]：
  - from:     输入来源层索引，-1 为上一层，列表表示多输入（如 FPNNeck）
  - repeats:  重复次数，受 scales 中 depth_multiple 缩放
  - module:   模块名（见 MODULES 注册表）
  - args:     模块参数（d_model / vocab_size / num_heads 等全局量自动注入，
              width_multiple 只缩放 d_model，depth_multiple 只缩放 repeats）

示例：
    model = MambaFPNModel('mambafpn/cfg/mambafpn.yaml')
    content_logits, structure_logits = model(input_ids)
"""

import ast
from pathlib import Path
from typing import Dict, List, Union

import torch
import torch.nn as nn
import yaml

from .modules import (
    AttentionDownsample,
    AttentionUpsample,
    DecoupledHead,
    FPNNeck,
    MambaBlock,
    RMSNorm,
)

# 模块注册表：yaml 里的名字 -> 类
MODULES = {
    'MambaBlock': MambaBlock,
    'AttentionDownsample': AttentionDownsample,
    'AttentionUpsample': AttentionUpsample,
    'FPNNeck': FPNNeck,
    'DecoupledHead': DecoupledHead,
    'RMSNorm': RMSNorm,
}


class TokenEmbedding(nn.Module):
    """词嵌入 + 可学习位置编码（按输入长度截断，天然支持变长）。"""

    def __init__(self, vocab_size: int, d_model: int, max_len: int = 4096):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        self.max_len = max_len

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embedding(input_ids)
        return x + self.pos_encoding[:, :x.size(1)]


MODULES['TokenEmbedding'] = TokenEmbedding


def make_divisible(x: float, divisor: int = 8) -> int:
    return max(divisor, int(x + divisor / 2) // divisor * divisor)


def yaml_model_load(path: Union[str, Path]) -> dict:
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f)


def _resolve(name: str):
    if isinstance(name, str):
        if name in MODULES:
            return MODULES[name]
        raise KeyError(f'未知模块: {name}，可用: {list(MODULES)}')
    return name


def parse_model(cfg: dict, verbose: bool = True):
    """把 yaml dict 解析成 nn.Sequential + save 索引列表。"""
    # 全局超参数
    vocab_size = cfg['vocab_size']
    max_len = cfg.get('max_len', 4096)
    d_state = cfg.get('d_state', 16)
    d_conv = cfg.get('d_conv', 4)
    expand = cfg.get('expand', 2)
    num_heads = cfg.get('num_heads', 8)
    tie = cfg.get('tie_embeddings', True)

    # 深度/宽度缩放（scales: {n: [depth, width], ...}）
    depth_m, width_m = 1.0, 1.0
    scale = cfg.get('scale')
    if scale and 'scales' in cfg:
        depth_m, width_m = cfg['scales'][scale]
    d_model = make_divisible(cfg['d_model'] * width_m, 8)
    while d_model % num_heads != 0:
        num_heads //= 2

    layers, save, ch = [], [], []  # ch[i] = 第 i 层输出通道数
    lines = cfg['backbone'] + cfg['head']

    for i, (f, n, m, args) in enumerate(lines):
        m = _resolve(m)
        n = max(1, round(n * depth_m)) if n > 1 else n

        # 按模块类型注入全局参数
        if m is TokenEmbedding:
            c2 = d_model
            layer_args = [vocab_size, d_model, max_len]
        elif m is MambaBlock:
            c2 = d_model
            layer_args = [d_model] + list(args or [d_state, d_conv, expand])
        elif m is AttentionDownsample:
            c2 = d_model
            layer_args = [d_model] + list(args) + [num_heads, max_len]
        elif m is AttentionUpsample:
            c2 = d_model
            layer_args = [d_model, num_heads, max_len]
        elif m is FPNNeck:
            in_dims = [ch[j] for j in f]
            c2 = d_model
            layer_args = [in_dims, d_model, num_heads, max_len] + list(args or [])
        elif m is DecoupledHead:
            c2 = None  # 输出为 (content, structure) 元组
            layer_args = [d_model, vocab_size] + list(args or []) + [tie]
        else:
            c2 = d_model
            layer_args = list(args or [])

        block = nn.Sequential(*(_resolve(m)(*layer_args) for _ in range(n))) \
            if n > 1 else _resolve(m)(*layer_args)
        block.i, block.f, block.type = i, f, m.__name__
        ch.append(c2)
        save.extend(x for x in ([f] if isinstance(f, int) else f) if x != -1)
        layers.append(block)

        if verbose:
            n_params = sum(p.numel() for p in block.parameters())
            print(f'{i:>3} {str(f):>12} {n:>3} {n_params:>12,} {m.__name__:<22} {layer_args}')

    return nn.Sequential(*layers), sorted(set(save))


class MambaFPNModel(nn.Module):
    """由 yaml 定义完整模型：改 yaml 即改架构。"""

    def __init__(self, cfg: Union[str, Path, dict], verbose: bool = True):
        super().__init__()
        if isinstance(cfg, (str, Path)):
            cfg = yaml_model_load(cfg)
        self.cfg = cfg
        self.model, self.save = parse_model(cfg, verbose)
        self._tie_weights()

    def _tie_weights(self):
        emb = next((m for m in self.model if isinstance(m, TokenEmbedding)), None)
        head = next((m for m in self.model if isinstance(m, DecoupledHead)), None)
        if emb is not None and head is not None:
            head.tie(emb.embedding)

    def forward(self, x, return_aux=False, states=None, return_state=False):
        """
        x: (batch, L) 或 (batch, L, d_model)
        return_aux: 是否返回中间特征（用于状态保存）
        states: 各 MambaBlock 的续传状态列表（与模型中 MambaBlock 顺序对应），
                None 表示全部从零状态开始。
        return_state: 是否返回更新后的状态列表（跨对话持久化用）。
        """
        save = []
        want_state = return_state or states is not None
        new_states = [] if want_state else None
        i_state = iter(states) if states is not None else iter(())
        for i, m in enumerate(self.model):
            if m.f != -1:
                x = save[-1] if isinstance(m.f, int) else [x if j == -1 else save[j] for j in m.f]
            if m.type == 'MambaBlock':
                if isinstance(m, nn.Sequential):
                    # 多个 MambaBlock 重复堆叠：逐个传递状态
                    xs, st_outs = [], []
                    for sub in m:
                        st = next(i_state, None)
                        x, st_out = sub(x, state=st)
                        st_outs.append(st_out)
                    if new_states is not None:
                        new_states.extend(st_outs)
                else:
                    st = next(i_state, None)
                    x, st_out = m(x, state=st)
                    if new_states is not None:
                        new_states.append(st_out)
            else:
                x = m(x)
            save.append(x if m.i in self.save else None)

        # x 现在是 (content, structure)
        content, structure = x

        if return_aux:
            # 返回中间特征（MambaBlock 的输出）
            features = [s for s in save if s is not None and len(s.shape) == 3]
            if new_states is not None:
                return content, structure, features, new_states
            return content, structure, features

        if new_states is not None:
            return content, structure, new_states
        return content, structure

    def info(self):
        n = sum(p.numel() for p in self.parameters())
        n_train = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f'MambaFPN: {n:,} 参数 ({n_train:,} 可训练), '
              f'{len(self.model)} 层, save={self.save}')
        return n
