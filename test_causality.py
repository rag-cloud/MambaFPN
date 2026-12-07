# 因果性验证：修改未来词，过去位置的输出必须纹丝不动
import torch
import yaml
from mambafpn import MambaFPNModel

cfg = yaml.safe_load(open('mambafpn/cfg/mambafpn.yaml', encoding='utf-8'))
cfg['vocab_size'] = 1000
torch.manual_seed(0)
model = MambaFPNModel(cfg, verbose=False).cuda().eval()

x = torch.randint(0, 1000, (2, 128), device='cuda')
CUT = 64
x_future_mutated = x.clone()
x_future_mutated[:, CUT:] = torch.randint(0, 1000, (2, 128 - CUT), device='cuda')

with torch.no_grad():
    c1, _ = model(x)
    c2, _ = model(x_future_mutated)

diff_past = (c1[:, :CUT] - c2[:, :CUT]).abs().max().item()
diff_future = (c1[:, CUT:] - c2[:, CUT:]).abs().max().item()
print(f'修改位置 {CUT} 之后的词:')
print(f'  过去位置 ({CUT} 之前) 输出变化: {diff_past:.2e}  {"✅ 因果" if diff_past < 1e-5 else "❌ 存在未来泄漏!"}')
print(f'  未来位置输出变化: {diff_future:.4f} (应显著大于 0)')

# 位置 0 的输出不应受任何后续影响（单独校验第一位置）
x2 = x.clone(); x2[:, 1:] = torch.randint(0, 1000, (2, 127), device='cuda')
with torch.no_grad():
    c3, _ = model(x2)
print(f'  仅保留第 0 个词不变: 位置0输出变化 {(c1[:, 0] - c3[:, 0]).abs().max().item():.2e}')
