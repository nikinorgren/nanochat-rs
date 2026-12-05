import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# 1. tiny word-level dataset so the model learns real text in ~5 seconds on CPU
text = "the quick brown fox jumps over the lazy dog and runs into the green forest . " * 40
words = sorted(list(set(text.split())))
stoi = {w: i for i, w in enumerate(words)}
itos = {i: w for i, w in enumerate(words)}
data = torch.tensor([stoi[w] for w in text.split()], dtype=torch.long)

V, D, H_DIM, L, NH, NKV, HD = len(words), 64, 256, 2, 4, 2, 16

def norm(x):
    return F.rms_norm(x, (x.size(-1),))

def apply_rope(x, pos): # x: [B, T, H, HD]
    T = x.size(1)
    half = HD // 2
    freqs = 1.0 / (10000.0 ** (torch.arange(0, half, dtype=torch.float32) * 2 / HD))
    t = torch.arange(pos, pos + T, dtype=torch.float32)[:, None]
    theta = t * freqs[None, :]
    cos, sin = theta.cos()[None, :, None, :], theta.sin()[None, :, None, :]
    x0, x1 = x[..., :half], x[..., half:]
    return torch.cat([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1)

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.wq = nn.Linear(D, D, bias=False)
        self.wk = nn.Linear(D, NKV * HD, bias=False)
        self.wv = nn.Linear(D, NKV * HD, bias=False)
        self.wo = nn.Linear(D, D, bias=False)
        self.wup = nn.Linear(D, H_DIM, bias=False)
        self.wdown = nn.Linear(H_DIM, D, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        h = norm(x)
        q = apply_rope(self.wq(h).view(B, T, NH, HD), 0)
        k = apply_rope(self.wk(h).view(B, T, NKV, HD), 0)
        v = self.wv(h).view(B, T, NKV, HD)
        q, k = norm(q), norm(k)
        k = k.repeat_interleave(NH // NKV, dim=2)
        v = v.repeat_interleave(NH // NKV, dim=2)
        att = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        x = x + self.wo(att.transpose(1, 2).contiguous().view(B, T, D))
        x = x + self.wdown(F.relu(self.wup(norm(x))) ** 2)
        return x

class NanoChatMini(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        self.blocks = nn.ModuleList([Block() for _ in range(L)])
        self.head = nn.Linear(D, V, bias=False)

    def forward(self, idx):
        x = norm(self.emb(idx))
        for b in self.blocks:
            x = b(x)
        return 15.0 * torch.tanh(self.head(norm(x)) / 15.0)

torch.manual_seed(42)
model = NanoChatMini()
opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

# train for 150 quick steps (~3 seconds on CPU)
for step in range(150):
    logits = model(data[:-1].unsqueeze(0))
    loss = F.cross_entropy(logits.view(-1, V), data[1:])
    opt.zero_grad(); loss.backward(); opt.step()

# 2. generate in PyTorch starting from "the"
model.eval()
ids = [stoi["the"]]
for _ in range(8):
    with torch.no_grad():
        next_id = model(torch.tensor([ids]))[0, -1].argmax().item()
    ids.append(next_id)
print("PyTorch output:", " ".join(itos[i] for i in ids))

# 3. export vocab.txt and model.bin in the exact order Rust expects
with open("vocab.txt", "w") as f:
    for i in range(V):
        f.write(itos[i] + "\n")

with open("model.bin", "wb") as f:
    def dump(t): f.write(t.detach().cpu().numpy().astype(np.float32).tobytes())
    dump(model.emb.weight)
    for attr in ["wq", "wk", "wv", "wo", "wup", "wdown"]:
        for b in model.blocks:
            dump(getattr(b, attr).weight)
    dump(model.head.weight)

print(f"Exported! Set vocab_size = {V} in Rust main.rs and start with token = {stoi['the']}")