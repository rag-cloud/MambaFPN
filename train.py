"""MambaFPN 示例训练脚本。

用法:
    python train.py                          # 合成数据冒烟测试
    python train.py --data corpus.txt        # 字符级语言建模
    python train.py --cfg mambafpn/cfg/mambafpn.yaml --scale n --epochs 20

结构头伪标签（设计文档第 4 节建议，无需人工标注）：
    用批内 TF-IDF 思想——batch 内越稀有的词元越"重要"，
    重要性 = 1 当该词元在当前 batch 的词频低于中位数。
"""

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from mambafpn import MambaFPNModel


def load_char_corpus(path: str):
    text = Path(path).read_text(encoding='utf-8')
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    return data, len(chars)


def make_batch(data, batch_size, seq_len, device):
    """从语料随机切窗口；data=None 时用随机词元做冒烟测试。"""
    if data is None:
        raise ValueError
    ix = torch.randint(0, len(data) - seq_len - 1, (batch_size,))
    x = torch.stack([data[i:i + seq_len] for i in ix])
    y = torch.stack([data[i + 1:i + seq_len + 1] for i in ix])
    return x.to(device), y.to(device)


def importance_pseudo_labels(x: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """TF-IDF 风格伪标签：batch 内低频词元 = 重要 (1)，高频 = 不重要 (0)。"""
    freq = torch.bincount(x.reshape(-1), minlength=vocab_size).float()
    tok_freq = freq[x]                                    # (B, L)
    median = tok_freq[tok_freq > 0].median()
    return (tok_freq <= median).long()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cfg', default='mambafpn/cfg/mambafpn.yaml')
    p.add_argument('--scale', default=None, help='覆盖 yaml 里的 scale (n/s/m/l/x)')
    p.add_argument('--data', default=None, help='文本语料路径，缺省用合成数据')
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--steps-per-epoch', type=int, default=50)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--seq-len', type=int, default=256)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--lambda-structure', type=float, default=0.1,
                   help='结构头损失权重；预训练内容头时设为 0')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()

    # ---- 模型 ----
    import yaml
    cfg = yaml.safe_load(open(args.cfg, encoding='utf-8'))
    if args.scale:
        cfg['scale'] = args.scale

    if args.data:
        data, vocab_size = load_char_corpus(args.data)
        cfg['vocab_size'] = vocab_size
        print(f'语料: {len(data):,} 字符, 词表 {vocab_size}')
    else:
        data = torch.randint(0, cfg['vocab_size'], (200_000,))
        print('未提供语料，用随机词元做冒烟测试')

    model = MambaFPNModel(cfg).to(args.device)
    model.info()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs * args.steps_per_epoch)

    # ---- 训练 ----
    for epoch in range(args.epochs):
        model.train()
        t0, tot_content, tot_struct = 0.0, 0.0, 0.0
        for step in range(args.steps_per_epoch):
            x, y = make_batch(data, args.batch_size, args.seq_len, args.device)

            content, structure = model(x)
            loss_content = F.cross_entropy(
                content.reshape(-1, content.size(-1)), y.reshape(-1))

            labels = importance_pseudo_labels(x, cfg['vocab_size'])
            loss_struct = F.cross_entropy(
                structure.reshape(-1, structure.size(-1)), labels.reshape(-1))

            loss = loss_content + args.lambda_structure * loss_struct
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            tot_content += loss_content.item()
            tot_struct += loss_struct.item()
            t0 += 1

        print(f'epoch {epoch + 1}/{args.epochs}  '
              f'content {tot_content / t0:.4f}  '
              f'struct {tot_struct / t0:.4f}  '
              f'lr {sched.get_last_lr()[0]:.2e}')

    out = Path('runs/mambafpn_last.pt')
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'model': model.state_dict(), 'cfg': cfg}, out)
    print(f'已保存 {out}')

    # ---- 变长输入自检 ----
    model.eval()
    with torch.no_grad():
        for L in (64, 256, 1000):
            c, s = model(torch.randint(0, cfg['vocab_size'], (1, L),
                                       device=args.device))
            assert c.shape[1] == L and s.shape[1] == L
    print('变长输入自检通过 (L=64/256/1000)')


if __name__ == '__main__':
    main()
