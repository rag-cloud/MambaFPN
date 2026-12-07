# 状态持久化真实验证
# 验证点：
#   1) 无缝性：一次前向(A+B) 与 分段(A→导出状态→B) 输出必须一致（实现正确性）
#   2) 历史携带：带前文状态续写 vs 零状态，目标段的 NLL 必须下降（状态有用）
#   3) 状态体积：每对话的持久化状态只有几 KB（对比 KV cache）

import argparse

import torch
import torch.nn.functional as F
import yaml
from mambafpn import MambaFPNModel

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device:', DEVICE)

parser = argparse.ArgumentParser()
parser.add_argument('--ckpt', default='runs/wt103_subset/best_model.pt',
                    help='模型 checkpoint 路径（默认用 WikiText-103 子集训练的最新模型）')
parser.add_argument('--test-file', default='data/wikitext-2-raw/wiki.test.raw')
args = parser.parse_args()

# ---- 加载模型 ----
ckpt = torch.load(args.ckpt, map_location=DEVICE)
cfg = yaml.safe_load(open('mambafpn/cfg/mambafpn.yaml', encoding='utf-8'))
cfg['vocab_size'] = len(ckpt['vocab'])
model = MambaFPNModel(cfg, verbose=False).to(DEVICE)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()
vocab = ckpt['vocab']
print(f"模型加载: {args.ckpt} ({len(vocab):,} 词表)\n")

def encode(text, max_len=512):
    ids = [vocab.get(w, 0) for w in text.split()[:max_len]]
    return torch.tensor([ids], dtype=torch.long, device=DEVICE)

# 用测试集的真实文本
with open(args.test_file, encoding='utf-8') as f:
    words = f.read().split()

# ================= 测试 1：无缝性（模块级） =================
print('=' * 60)
print('测试 1：MambaBlock 分段前向与整段前向是否一致')
from mambafpn.modules import MambaBlock
blk = MambaBlock(256).to(DEVICE).eval()
Xf = torch.randn(1, 64, 256, device=DEVICE)
with torch.no_grad():
    y_full, _ = blk(Xf)                       # 整段
    _, st = blk(Xf[:, :32], state=None)
    y_seg, _ = blk(Xf[:, 32:], state=st)      # 分段带状态
diff = (y_full[:, 32:] - y_seg).abs().max().item()
print(f'MambaBlock 整段 vs 分段(带状态) 最大绝对差: {diff:.2e}')
print('一致（实现正确）' if diff < 1e-4 else '不一致 —— 实现有 bug')

# ================= 测试 1b：状态确实影响模型输出 =================
print()
print('=' * 60)
print('测试 1b：状态是否改变模型输出（模型级）')
Xq = encode(' '.join(words[100:200]))
with torch.no_grad():
    c_nostate, _ = model(Xq)
    _, _, st_hist = model(encode(' '.join(words[0:100])), return_state=True)
    c_state, _, _ = model(Xq, states=st_hist)
print(f'带历史状态 vs 零状态，输出最大差异: {(c_nostate - c_state).abs().max().item():.4f}')
print('状态确实影响输出' if not torch.allclose(c_nostate, c_state) else '状态无影响 —— 有 bug')

# ================= 测试 2：历史携带 =================
print()
print('=' * 60)
print('测试 2：前文状态是否降低目标段的预测损失')
CONTEXT = 192   # 前文长度（CONTEXT+TARGET 应 ≤ 训练 seq_len，避免位置编码外推失真）
TARGET = 64     # 目标段长度
n_trials = 20

nll_with, nll_without, nll_textbook = [], [], []
with torch.no_grad():
    for t in range(n_trials):
        base = t * 500
        ctx = encode(' '.join(words[base:base + CONTEXT]))
        tgt_ids = [vocab.get(w, 0) for w in words[base + CONTEXT:base + CONTEXT + TARGET]]
        tgt = torch.tensor([tgt_ids], dtype=torch.long, device=DEVICE)

        # (a) 零状态直接预测目标
        content, _ = model(tgt)
        nll_without.append(F.cross_entropy(
            content[0, :-1].float(), tgt[0, 1:]).item())

        # (b) 先看 200 词前文，导出状态，再预测目标
        _, _, states = model(ctx, return_state=True)
        content, _, _ = model(tgt, states=states)
        nll_with.append(F.cross_entropy(
            content[0, :-1].float(), tgt[0, 1:]).item())

        # (c) 对照：把前文+目标拼成一段直接前向（文本本来就连贯，理论下限）
        full = encode(' '.join(words[base:base + CONTEXT + TARGET]))
        content, _ = model(full)
        nll_textbook.append(F.cross_entropy(
            content[0, CONTEXT - 1:CONTEXT + TARGET - 1].float(),
            full[0, CONTEXT:CONTEXT + TARGET]).item())

m = lambda l: sum(l) / len(l)
print(f'目标段平均 NLL（越低越好）:')
print(f'  (a) 零状态（无记忆）      : {m(nll_without):.4f}  (PPL {torch.exp(torch.tensor(m(nll_without))):.1f})')
print(f'  (b) 带前文状态（有损记忆）: {m(nll_with):.4f}  (PPL {torch.exp(torch.tensor(m(nll_with))):.1f})')
print(f'  (c) 全文可见（理论参照）  : {m(nll_textbook):.4f}  (PPL {torch.exp(torch.tensor(m(nll_textbook))):.1f})')

# ================= 测试 3：状态体积 =================
print()
print('=' * 60)
print('测试 3：状态体积')
n_params = sum(
    sum(v.numel() for v in s.values() if v is not None)
    for s in states
)
print(f'每对话状态: {len(states)} 个 MambaBlock, 共 {n_params:,} 个 fp32 值 = {n_params * 4 / 1024:.1f} KB')
kv_cache_per_token = 8 * 256 * 2 * 4  # 8层×d_model×K/V×fp32
print(f'对照 Transformer KV cache: {kv_cache_per_token} B/token，'
      f'200 词前文 = {kv_cache_per_token * 200 / 1024 / 1024:.1f} MB')
print(f'压缩比约 {kv_cache_per_token * 200 / (n_params * 4):.0f} : 1')
