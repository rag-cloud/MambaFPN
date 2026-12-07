# Transformer 公平基线（阶段 2）
# 与 MambaFPN 严格对齐：同词表（30k 词级）、同数据（WikiText-103）、同序列长度（256）、
# 同 batch（8）、同优化设置（AdamW lr 3e-4, cosine, clip 1.0, wd 0.1）、参数量 ~26M
#
# 用法：
#   nohup python -u train_transformer.py --epochs 2 > runs/transformer_baseline.log 2>&1 &

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


class WikiTextDataset(Dataset):
    """与 train_wikitext.py 相同的数据管道（词级 30k 词表）"""

    def __init__(self, file_path, seq_len=256, max_vocab=30000, vocab=None):
        self.seq_len = seq_len
        with open(file_path, 'r', encoding='utf-8') as f:
            words = f.read().split()
        if vocab is None:
            from collections import Counter
            top = [w for w, _ in Counter(words).most_common(max_vocab - 2)]
            vocab = {'<unk>': 0, '<pad>': 1}
            for w in top:
                vocab[w] = len(vocab)
        self.vocab = vocab
        self.data = [vocab.get(w, 0) for w in words]
        self.n_samples = (len(self.data) - 1) // seq_len

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        s = idx * self.seq_len
        x = torch.tensor(self.data[s:s + self.seq_len], dtype=torch.long)
        y = torch.tensor(self.data[s + 1:s + self.seq_len + 1], dtype=torch.long)
        return x, y


class Block(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout,
                                          batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4), nn.GELU(),
            nn.Linear(d_model * 4, d_model),
        )

    def forward(self, x):
        h = self.ln1(x)
        # 因果注意力（严格下三角掩码）
        L = x.size(1)
        mask = torch.triu(torch.ones(L, L, device=x.device, dtype=torch.bool),
                          diagonal=1)
        a, _ = self.attn(h, h, h, attn_mask=mask)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x


class TransformerLM(nn.Module):
    """GPT 风格解码器，weight tying，参数量 ~26M（d_model=384, 8 层）"""

    def __init__(self, vocab_size=30000, d_model=384, n_layers=8,
                 num_heads=6, max_len=1024):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList(
            [Block(d_model, num_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok.weight  # weight tying
        self.max_len = max_len

    def forward(self, x):
        B, L = x.shape
        pos = torch.arange(L, device=x.device).unsqueeze(0)
        h = self.tok(x) + self.pos(pos)
        for blk in self.blocks:
            h = blk(h)
        return self.lm_head(self.ln_f(h))


def evaluate(model, loader, device):
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            tot += F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                   y.reshape(-1)).item()
            n += 1
    model.train()
    return tot / n, torch.exp(torch.tensor(tot / n)).item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data/wikitext-103-raw/wiki.train.raw')
    parser.add_argument('--valid', default='data/wikitext-103-raw/wiki.valid.raw')
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--seq-len', type=int, default=256)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--max-samples', type=int, default=0)
    parser.add_argument('--save-dir', default='runs/transformer_baseline')
    args = parser.parse_args()

    device = 'cuda'
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    train_ds = WikiTextDataset(args.data, args.seq_len)
    valid_ds = WikiTextDataset(args.valid, args.seq_len, vocab=train_ds.vocab)
    if args.max_samples > 0:
        train_ds.n_samples = min(args.max_samples, train_ds.n_samples)
    print(f'训练样本: {train_ds.n_samples:,}, 词表: {len(train_ds.vocab):,}')

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=2, pin_memory=True)
    valid_loader = DataLoader(valid_ds, batch_size=args.batch_size, num_workers=2)

    model = TransformerLM(len(train_ds.vocab)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'TransformerLM: {n_params:,} 参数')

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs * len(train_loader))

    best_ppl = float('inf')
    for epoch in range(args.epochs):
        t0 = time.time()
        model.train()
        for i, (x, y) in enumerate(train_loader):
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                   y.reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if (i + 1) % 100 == 0:
                print(f'  Batch {i+1}/{len(train_loader)}, '
                      f'Loss: {loss.item():.4f}, '
                      f'Time: {time.time()-t0:.0f}s', flush=True)
        vl, ppl = evaluate(model, valid_loader, device)
        print(f'Epoch {epoch+1}: valid loss={vl:.4f}, PPL={ppl:.2f}', flush=True)
        if ppl < best_ppl:
            best_ppl = ppl
            torch.save({'model_state_dict': model.state_dict(),
                        'vocab': train_ds.vocab,
                        'valid_ppl': ppl,
                        'config': {'d_model': 384, 'n_layers': 8, 'num_heads': 6}},
                       save_dir / 'best_model.pt')
            print(f'  保存最佳 (PPL {ppl:.2f})', flush=True)

    print(f'\n最佳 valid PPL: {best_ppl:.2f}')


if __name__ == '__main__':
    main()
