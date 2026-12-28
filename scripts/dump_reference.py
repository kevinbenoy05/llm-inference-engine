"""Save correct answers from PyTorch so the C++ tests can compare against them.

Run from the project root:  venv/bin/python scripts/dump_reference.py

File format (little-endian): ndim (uint64), each dim (uint64), then the float32 data, row-major.
"""
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).parent.parent / "tests" / "reference"


def save(name, tensor):
    a = tensor.numpy().astype("<f4")
    with open(OUT / f"{name}.bin", "wb") as f:
        f.write(np.array([a.ndim, *a.shape], dtype="<u8").tobytes())
        f.write(a.tobytes())  # tobytes() writes row-major by default
    print(f"{name}: {list(a.shape)}")


OUT.mkdir(parents=True, exist_ok=True)
torch.manual_seed(0)  # same random numbers every run

a, b = torch.randn(3, 4), torch.randn(4, 5)
save("matmul_a", a)
save("matmul_b", b)
save("matmul_out", a @ b)

x = torch.randn(3, 8)
save("x", x)
save("softmax_out", torch.softmax(x, dim=-1))
save("silu_out", torch.nn.functional.silu(x))

# RMSNorm as Llama does it: divide each row by its root-mean-square, then scale.
w = torch.randn(8)
save("rmsnorm_weight", w)
save("rmsnorm_out", x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * w)

# Linear: weights are stored as {output size, input size}, like in the model file.
w1, w2, w3 = torch.randn(12, 8), torch.randn(8, 12), torch.randn(12, 8)
save("ffn_w1", w1)
save("ffn_w2", w2)
save("ffn_w3", w3)
linear, silu = torch.nn.functional.linear, torch.nn.functional.silu
save("linear_out", linear(x, w1))
save("ffn_out", linear(silu(linear(x, w1)) * linear(x, w3), w2))

# RoPE, written the way Meta's Llama code does it: each pair of numbers becomes one
# complex number, and multiplying by e^(i * angle) rotates it.
seq_len, head_size = x.shape
freqs = 1.0 / 10000 ** (torch.arange(0, head_size, 2).float() / head_size)
angles = torch.outer(torch.arange(seq_len).float(), freqs)
pairs = torch.view_as_complex(x.reshape(seq_len, -1, 2))
rotated = pairs * torch.polar(torch.ones_like(angles), angles)
save("rope_out", torch.view_as_real(rotated).reshape(seq_len, head_size))


# Attention. x is {3 tokens, 8 numbers}. Uses PyTorch's own attention function.
def rope(t):  # t is {heads, seq_len, head_size}
    n, size = t.shape[1], t.shape[2]
    angles = torch.outer(torch.arange(n).float(), 1.0 / 10000 ** (torch.arange(0, size, 2).float() / size))
    c = torch.view_as_complex(t.reshape(t.shape[0], n, -1, 2)) * torch.polar(torch.ones_like(angles), angles)
    return torch.view_as_real(c).reshape(t.shape)


def attention(x, wq, wk, wv, wo, n_heads, n_kv_heads):
    seq_len, dim = x.shape
    split = lambda t, n: t.reshape(seq_len, n, dim // n_heads).transpose(0, 1)
    q, k, v = split(linear(x, wq), n_heads), split(linear(x, wk), n_kv_heads), split(linear(x, wv), n_kv_heads)
    q, k = rope(q), rope(k)
    k, v = (t.repeat_interleave(n_heads // n_kv_heads, dim=0) for t in (k, v))  # share k and v
    out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    return linear(out.transpose(0, 1).reshape(seq_len, dim), wo)


wq, wo = torch.randn(8, 8), torch.randn(8, 8)
wk, wv = torch.randn(8, 8), torch.randn(8, 8)
save("attn_wq", wq)
save("attn_wk", wk)
save("attn_wv", wv)
save("attn_wo", wo)
save("attn_out", attention(x, wq, wk, wv, wo, n_heads=2, n_kv_heads=2))

# Same again with 4 heads sharing 2 sets of k and v, like SmolLM2 does.
save("attn_shared_wk", wk[:4])
save("attn_shared_wv", wv[:4])
save("attn_shared_out", attention(x, wq, wk[:4], wv[:4], wo, n_heads=4, n_kv_heads=2))


# The whole model, using the real stories15M weights.
def rms_norm(x, w):
    return x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * w


def forward(tokens, path):
    dim, hidden, layers, heads, kv_heads, vocab, _ = np.fromfile(path, "<i4", 7).tolist()
    floats, pos, size = np.fromfile(path, "<f4", offset=28), 0, dim // heads

    def read(*shape):  # take the next tensor from the file
        nonlocal pos
        n = int(np.prod(shape))
        pos += n
        return torch.from_numpy(floats[pos - n:pos].copy()).reshape(shape)

    emb = read(vocab, dim)
    norm1, wq, wk = read(layers, dim), read(layers, heads * size, dim), read(layers, kv_heads * size, dim)
    wv, wo, norm2 = read(layers, kv_heads * size, dim), read(layers, dim, heads * size), read(layers, dim)
    w1, w2, w3 = read(layers, hidden, dim), read(layers, dim, hidden), read(layers, hidden, dim)
    last_norm = read(dim)

    x = emb[tokens]
    for l in range(layers):
        x = x + attention(rms_norm(x, norm1[l]), wq[l], wk[l], wv[l], wo[l], heads, kv_heads)
        h = rms_norm(x, norm2[l])
        x = x + linear(silu(linear(h, w1[l])) * linear(h, w3[l]), w2[l])
    return linear(rms_norm(x, last_norm), emb)


model = OUT.parent.parent / "models" / "stories15M.bin"
if model.exists():
    # These token numbers mean "<start> Once upon a time".
    save("stories15M_logits", forward([1, 9038, 2501, 263, 931], model))
else:
    print("models/stories15M.bin not found, skipped the full model")
