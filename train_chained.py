# 链式状态训练：让"带状态续写"进入训练分布
# 背景：普通训练全部零状态前向，推理时注入非零状态是 OOD → 状态有害
# 做法：每样本取连续 256 词，前 128 词导出状态(detach, 模拟推理时的持久化状态)，
#       后 128 词带状态前向，loss 只算后半段
# 用法：python train_chained.py --ckpt runs/wt103_subset/best_model.pt --steps 2000

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import Dataset, DataLoader

from mambafpn import MambaFPNModel


class ChainedWikiText(Dataset):
    """连续语料切块：每个样本返回 (ctx, tgt) 两段连续文本"""

    def __init__(self, file_path, half=128, max_vocab=30000):
        self.half = half
        with open(file_path, 'r', encoding='utf-8') as f:
            words = f.read().split()
        from collections import Counter
        top = [w for w, _ in Counter(words).most_common(max_vocab - 2)]
        self.vocab = {'<unk>': 0, '<pad>': 1}
        for w in top:
            self.vocab[w] = len(self.vocab)
        self.data = [self.vocab.get(w, 0) for w in words]
        self.n_samples = (len(self.data) - 1) // (half * 2)
        print(f'{file_path}: {len(words):,} 词, {self.n_samples:,} 个链式样本, 词表 {len(self.vocab):,}')

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        s = idx * self.half * 2
        ctx = torch.tensor(self.data[s:s + self.half], dtype=torch.long)
        tgt = torch.tensor(self.data[s + self.half:s + self.half * 2], dtype=torch.long)
        return ctx, tgt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data/wikitext-103-raw/wiki.train.raw')
    parser.add_argument('--valid', default='data/wikitext-103-raw/wiki.valid.raw')
    parser.add_argument('--ckpt', default='runs/wt103_causal_full/best_model.pt')
    parser.add_argument('--steps', type=int, default=1500)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--half', type=int, default=128)
    parser.add_argument('--lr', type=float, default=2e-5,
                        help='微调量级，避免破坏底模语言能力')
    parser.add_argument('--mix-ratio', type=float, default=0.5,
                        help='链式模式占比，其余为标准零状态训练（保冷启动能力）')
    parser.add_argument('--save-dir', default='runs/wt103_causal_chained')
    args = parser.parse_args()

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    train_ds = ChainedWikiText(args.data, args.half)

    # 加载已有模型与词表（继续训练）
    ckpt = torch.load(args.ckpt, map_location='cpu')
    cfg = yaml.safe_load(open('mambafpn/cfg/mambafpn.yaml', encoding='utf-8'))
    cfg['vocab_size'] = len(ckpt['vocab'])
    model = MambaFPNModel(cfg, verbose=False).cuda()
    model.load_state_dict(ckpt['model_state_dict'])
    print(f'从 {args.ckpt} 继续训练 (lr={args.lr}, 链式占比={args.mix_ratio})')

    # ---- 基线：训练前的零状态 valid PPL（判决 (a) 退化用）----
    with open(args.valid, encoding='utf-8') as f:
        vwords = f.read().split()
    vids = [ckpt['vocab'].get(w, 0) for w in vwords]

    def valid_ppl(model, n_windows=150):
        model.eval()
        tot, cnt = 0.0, 0
        with torch.no_grad():
            for w in range(n_windows):
                s = w * 256
                if s + 257 > len(vids):
                    break
                x = torch.tensor([vids[s:s + 255]], dtype=torch.long).cuda()
                y = torch.tensor([vids[s + 1:s + 256]], dtype=torch.long).cuda()
                content, _ = model(x)
                tot += F.cross_entropy(content.reshape(-1, content.size(-1)),
                                       y.reshape(-1)).item()
                cnt += 1
        model.train()
        return torch.exp(torch.tensor(tot / cnt)).item()

    ppl_before = valid_ppl(model)
    print(f'基线零状态 valid PPL: {ppl_before:.2f}（前 {150} 窗）\n', flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    model.train()

    n = len(train_ds)
    order = torch.randperm(n)
    t0 = time.time()
    losses_chained, losses_normal = [], []

    for step in range(args.steps):
        idxs = order[step % n: step % n + args.batch_size]
        if len(idxs) < args.batch_size:  # 越界回卷
            idxs = torch.cat([idxs, order[:args.batch_size - len(idxs)]])
        ctx = torch.stack([train_ds[i][0] for i in idxs]).cuda()
        tgt = torch.stack([train_ds[i][1] for i in idxs]).cuda()

        is_chained = torch.rand(1).item() < args.mix_ratio
        if is_chained:
            # 链式模式：前 128 词导出状态（detach = 模拟持久化状态），后 128 词带状态预测
            with torch.no_grad():
                _, _, states = model(ctx, return_state=True)
            content, structure, _ = model(tgt, states=states)
            loss_c = F.cross_entropy(content[:, :-1].reshape(-1, content.size(-1)),
                                     tgt[:, 1:].reshape(-1))
            losses_chained.append(loss_c.item())
        else:
            # 标准模式：同一段文字 256 词零状态从头预测（与主训练同分布，锚住冷启动）
            seq = torch.cat([ctx, tgt], dim=1)                    # (B, 256)
            content, structure = model(seq[:, :-1])             # 输入 255，零状态返回二元组
            loss_c = F.cross_entropy(content.reshape(-1, content.size(-1)),
                                     seq[:, 1:].reshape(-1))      # 错位在数据侧
            losses_normal.append(loss_c.item())

        loss_s = F.cross_entropy(structure.reshape(-1, structure.size(-1)),
                                 (torch.rand(structure.size(1), device='cuda') < 0.5)
                                 .long().unsqueeze(0).repeat(args.batch_size, 1).reshape(-1))
        loss = loss_c + 0.1 * loss_s
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if (step + 1) % 100 == 0:
            recent = sum(losses_chained[-50:] + losses_normal[-50:]) / \
                max(1, len(losses_chained[-50:]) + len(losses_normal[-50:]))
            flag = '  ⚠️ loss 异常低，检查标签是否错位' if recent < 1.0 else ''
            print(f'step {step+1}/{args.steps}  近50步混合 loss={recent:.4f}  '
                  f'(链式 {len(losses_chained)} 步 / 标准 {len(losses_normal)} 步)  '
                  f'({time.time()-t0:.0f}s){flag}', flush=True)

    # 保存
    out = save_dir / 'chained_model.pt'
    torch.save({'model_state_dict': model.state_dict(),
                'vocab': ckpt['vocab'],
                'steps': args.steps,
                'mix_ratio': args.mix_ratio,
                'lr': args.lr,
                'ppl_before': ppl_before}, out)
    print(f'\n已保存: {out}')

    # ---- 判决：训练后的零状态 valid PPL 与基线对比 ----
    ppl_after = valid_ppl(model)
    change = (ppl_after - ppl_before) / ppl_before * 100
    print(f'零状态 valid PPL: {ppl_before:.2f} -> {ppl_after:.2f} (变化 {change:+.1f}%)')
    print('✅ 冷启动能力保持' if change < 5 else '⚠️ 冷启动退化超 5%，考虑降 lr 或减步数')
    print(f'链式模式 loss: {sum(losses_chained[:50])/max(1,len(losses_chained[:50])):.3f} -> '
          f'{sum(losses_chained[-50:])/max(1,len(losses_chained[-50:])):.3f}')

    # 链式生成示例：上一段生成下一段，验证状态续写
    inv = {i: w for w, i in ckpt['vocab'].items()}
    model.eval()
    ctx, _ = train_ds[int(torch.randint(0, n, (1,)))]
    x = ctx.unsqueeze(0).cuda()
    with torch.no_grad():
        _, _, states = model(x, return_state=True)
        for _ in range(30):
            c, _, states = model(x[:, -1:], states=states)
            nxt = c[0, -1].argmax()
            x = torch.cat([x, nxt.view(1, 1)], dim=1)
    print('\n链式生成:', ' '.join(inv.get(i, '<unk>') for i in x[0].tolist()[:50]))


if __name__ == '__main__':
    main()
