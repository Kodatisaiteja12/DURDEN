import torch
import torch.nn as nn
import torch.nn.functional as F
from model.config import ModelConfig


class SelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.n_heads = ModelConfig.n_heads
        self.d_model = ModelConfig.d_model
        self.head_dim = self.d_model // self.n_heads

        self.qkv = nn.Linear(self.d_model, self.d_model * 3)
        self.out = nn.Linear(self.d_model, self.d_model)

    def forward(self, x):
        B, T, C = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        mask = torch.tril(torch.ones(T, T, device=x.device)).unsqueeze(0).unsqueeze(0)
        scores = scores.masked_fill(mask == 0, float('-inf'))

        attn = F.softmax(scores, dim=-1)
        out = attn @ v

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out(out)


class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(ModelConfig.d_model, ModelConfig.d_ff),
            nn.GELU(),
            nn.Linear(ModelConfig.d_ff, ModelConfig.d_model)
        )

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = SelfAttention()
        self.ff = FeedForward()
        self.ln1 = nn.LayerNorm(ModelConfig.d_model)
        self.ln2 = nn.LayerNorm(ModelConfig.d_model)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


class DavinciLLM(nn.Module):
    def __init__(self):
        super().__init__()

        self.token_emb = nn.Embedding(
            ModelConfig.vocab_size,
            ModelConfig.d_model
        )
        self.pos_emb = nn.Embedding(
            ModelConfig.max_seq_len,
            ModelConfig.d_model
        )

        self.blocks = nn.ModuleList(
            [TransformerBlock() for _ in range(ModelConfig.n_layers)]
        )

        self.ln_f = nn.LayerNorm(ModelConfig.d_model)
        self.head = nn.Linear(ModelConfig.d_model, ModelConfig.vocab_size)

    def forward(self, idx):
        B, T = idx.shape

        tok = self.token_emb(idx)
        pos = self.pos_emb(torch.arange(T, device=idx.device))
        x = tok + pos

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        return self.head(x)
