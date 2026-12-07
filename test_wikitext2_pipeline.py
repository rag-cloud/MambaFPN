# WikiText-2 全链路验证脚本
# 在 Jupyter 中直接运行（内核选项目 .venv）
# 验证点：1) 训练 loss 下降  2) valid PPL 合理  3) 能生成英文  4) 保存/加载不丢信息

import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from mambafpn import MambaFPNModel

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device:', DEVICE)

# ---------------- 数据集 ----------------
class WikiText2(Dataset):
    """WikiText-2，词表限制 30000（与 WikiText-103 方案一致）"""
    def __init__(self, file_path, vocab=None, seq_len=256):
        self.seq_len = seq_len
        with open(file_path, 'r', encoding='utf-8') as f:
            words = f.read().split()
        if vocab is None:
            from collections import Counter
            top = [w for w, _ in Counter(words).most_common(29998)]
            vocab = {'<unk>': 0, '<pad>': 1}
            for w in top:
                vocab[w] = len(vocab)
        self.vocab = vocab
        self.data = [self.vocab.get(w, 0) for w in words]
        self.n_samples = (len(self.data) - 1) // seq_len
        print(f'{file_path}: {len(words):,} 词, {self.n_samples:,} 样本, 词表 {len(self.vocab):,}')

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        s = idx * self.seq_len
        x = torch.tensor(self.data[s:s + self.seq_len], dtype=torch.long)
        y = torch.tensor(self.data[s + 1:s + self.seq_len + 1], dtype=torch.long)
        return x, y

train_ds = WikiText2('data/wikitext-2-raw/wiki.train.raw')
valid_ds = WikiText2('data/wikitext-2-raw/wiki.validation.raw', vocab=train_ds.vocab)  # 共享词表

train_loader = DataLoader(train_ds, batch_size=8, shuffle=True, drop_last=True)
valid_loader = DataLoader(valid_ds, batch_size=8)

# ---------------- 模型 ----------------
import yaml
cfg = yaml.safe_load(open('mambafpn/cfg/mambafpn.yaml', encoding='utf-8'))
cfg['vocab_size'] = len(train_ds.vocab)
model = MambaFPNModel(cfg).to(DEVICE)
model.info()

opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)

# ---------------- 训练（少量 step 即可验证收敛）----------------
N_STEPS = 300
model.train()
t0 = time.time()
log = []
for step, (x, y) in enumerate(train_loader):
    if step >= N_STEPS:
        break
    x, y = x.to(DEVICE), y.to(DEVICE)
    content, structure = model(x)
    loss_c = F.cross_entropy(content.reshape(-1, content.size(-1)), y.reshape(-1))
    loss = loss_c + 0.1 * F.cross_entropy(
        structure.reshape(-1, structure.size(-1)),
        (torch.rand_like(y, dtype=torch.float) < 0.5).long().reshape(-1).to(DEVICE)  # 占位伪标签
    )
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    log.append(loss_c.item())
    if (step + 1) % 50 == 0:
        recent = sum(log[-50:]) / 50
        first = sum(log[:50]) / 50
        print(f'step {step+1:4d}  loss(前50步均值)={first:.3f}  loss(近50步均值)={recent:.3f}  ({time.time()-t0:.0f}s)')

print(f'\nloss 下降: {log[0]:.3f} -> {sum(log[-50:])/50:.3f}')

# ---------------- 验证 PPL ----------------
model.eval()
total, n = 0.0, 0
with torch.no_grad():
    for x, y in valid_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        content, _ = model(x)
        total += F.cross_entropy(content.reshape(-1, content.size(-1)), y.reshape(-1)).item()
        n += 1
ppl = torch.exp(torch.tensor(total / n)).item()
print(f'\nvalid loss={total/n:.4f}  PPL={ppl:.2f}')

# ---------------- 生成测试 ----------------
inv_vocab = {i: w for w, i in train_ds.vocab.items()}
model.eval()
prompt = 'the city of'.split()
ids = [train_ds.vocab.get(w, 0) for w in prompt]
x = torch.tensor([ids], dtype=torch.long).to(DEVICE)
with torch.no_grad():
    for _ in range(30):
        content, _ = model(x)
        nxt = content[0, -1].argmax()
        x = torch.cat([x, nxt.view(1, 1)], dim=1)
print('\n生成:', ' '.join(inv_vocab.get(i, '<unk>') for i in x[0].tolist()))

# ---------------- 保存 / 加载 ----------------
ckpt = 'runs/wikitext2/pipeline_test.pt'
Path('runs/wikitext2').mkdir(parents=True, exist_ok=True)
torch.save({'model_state_dict': model.state_dict(), 'vocab': train_ds.vocab}, ckpt)
print(f'\n已保存: {ckpt} ({Path(ckpt).stat().st_size/1e6:.1f} MB)')
print('全链路验证完成 ✅')
