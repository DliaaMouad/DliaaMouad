"""A GPT from scratch: tokenizer -> transformer -> training -> text generation.

    python gpt.py train                       # downloads Tiny Shakespeare
    python gpt.py train --data my_text.txt    # or use your own text
    python gpt.py generate --prompt "ROMEO:"

Shapes in comments: B = batch, T = time (tokens), C = channels (n_embd), H = heads.
"""
import argparse
import math
import re
import sys
import time
import urllib.request
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).parent
DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


# ---------------------------------------------------------------- 1. tokenizer
# Byte-pair encoding: start from the 256 raw bytes, then repeatedly glue together
# the most frequent neighbouring pair. Starting from bytes means no text is unknown.

# Merges never cross these chunks, so tokens stay inside words. Every character matches one branch.
CHUNK = re.compile(r" ?\w+| ?[^\s\w]+|\s+")


def merge(ids, pair, new_id):
    out, i = [], 0
    while i < len(ids):
        if tuple(ids[i:i + 2]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return tuple(out)


class Tokenizer:
    def __init__(self, merges):
        self.merges = {tuple(pair): 256 + i for i, pair in enumerate(merges)}
        self.vocab = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            self.vocab.append(self.vocab[a] + self.vocab[b])
        self._encode_chunk = lru_cache(maxsize=100_000)(self._encode_chunk)

    @classmethod
    def train(cls, text, vocab_size):
        # Count each distinct chunk once instead of rescanning the whole text per merge.
        chunks = Counter(tuple(c.encode()) for c in CHUNK.findall(text))
        merges = []
        while len(merges) < vocab_size - 256:
            pairs = Counter()
            for ids, n in chunks.items():
                for pair in zip(ids, ids[1:]):
                    pairs[pair] += n
            if not pairs:
                break
            best = max(pairs, key=pairs.get)
            chunks = {merge(ids, best, 256 + len(merges)): n for ids, n in chunks.items()}
            merges.append(best)
        return cls(merges)

    def _encode_chunk(self, chunk):
        ids = tuple(chunk.encode())
        while len(ids) > 1:
            # Replay merges in the order they were learned (lowest id first).
            pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, math.inf))
            if pair not in self.merges:
                break
            ids = merge(ids, pair, self.merges[pair])
        return ids

    def encode(self, text):
        return [i for chunk in CHUNK.findall(text) for i in self._encode_chunk(chunk)]

    def decode(self, ids):
        return b"".join(self.vocab[i] for i in ids).decode(errors="replace")


# -------------------------------------------------------------------- 2. model

@dataclass
class Config:
    vocab_size: int = 512
    block_size: int = 128  # longest context the model can see
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 192
    dropout: float = 0.2


class Attention(nn.Module):
    """Each token looks back at earlier tokens and pulls in what is relevant."""

    def __init__(self, cfg):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0, "n_embd must be divisible by n_head"
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        future = torch.ones(cfg.block_size, cfg.block_size, dtype=torch.bool).triu(1)
        self.register_buffer("future", future, persistent=False)

    def forward(self, x):
        B, T, C = x.shape
        # query = what am I looking for, key = what do I contain, value = what I hand over
        q, k, v = self.qkv(x).view(B, T, 3, self.n_head, C // self.n_head).permute(2, 0, 3, 1, 4)
        # Without the sqrt, large dot products saturate softmax and gradients vanish.
        scores = q @ k.transpose(-2, -1) / math.sqrt(k.size(-1))  # (B, H, T, T)
        # Hide the future, otherwise the model could copy the answer it must predict.
        scores = scores.masked_fill(self.future[:T, :T], -math.inf)
        out = scores.softmax(-1) @ v  # (B, H, T, C/H)
        return self.drop(self.proj(out.transpose(1, 2).reshape(B, T, C)))


class Block(nn.Module):
    """Attention moves information between tokens, the MLP then processes each token alone."""

    def __init__(self, cfg):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.n_embd)
        self.attn = Attention(cfg)
        self.norm2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            nn.GELU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        # The "x +" shortcuts let gradients flow straight down to the first layer.
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)  # attention alone ignores order
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.Sequential(*[Block(cfg) for _ in range(cfg.n_layer)])
        self.norm = nn.LayerNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # weight tying, as in GPT-2

        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)
        # Each block adds twice to the residual stream; shrink so the sum does not grow with depth.
        for b in self.blocks:
            for layer in (b.attn.proj, b.mlp[2]):
                nn.init.normal_(layer.weight, std=0.02 / math.sqrt(2 * cfg.n_layer))

    def forward(self, idx, targets=None):
        pos = torch.arange(idx.size(1), device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))  # (B, T, C)
        logits = self.head(self.norm(self.blocks(x)))  # (B, T, vocab_size)
        if targets is None:
            return logits, None
        return logits, F.cross_entropy(logits.flatten(0, 1), targets.flatten())

    @torch.no_grad()
    def generate(self, idx, n_tokens, temperature=0.8, top_k=50):
        """Predict one token, append it, repeat."""
        self.eval()
        for _ in range(n_tokens):
            # shortcut: recomputes the whole context per token, add a KV cache for much longer contexts
            logits, _ = self(idx[:, -self.cfg.block_size:])
            logits = logits[:, -1] / temperature
            kth_best = logits.topk(min(top_k, logits.size(-1))).values[:, [-1]]
            probs = logits.masked_fill(logits < kth_best, -math.inf).softmax(-1)
            idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
        return idx


# ----------------------------------------------------------------- 3. training

def get_batch(data, block_size, batch_size, device):
    """Random windows of text; the target is the same window shifted one token left."""
    starts = torch.randint(len(data) - block_size, (batch_size, 1))
    window = data[starts + torch.arange(block_size + 1)].to(device)
    return window[:, :-1], window[:, 1:]


@torch.no_grad()
def estimate_loss(model, data, batch_size, device, batches=20):
    model.eval()
    losses = [model(*get_batch(data, model.cfg.block_size, batch_size, device))[1].item()
              for _ in range(batches)]
    model.train()
    return sum(losses) / batches


def learning_rate(step, steps, peak=1e-3, warmup=100):
    """Ramp up while the model is still random, then cosine-decay to 10% of the peak."""
    progress = step / steps
    return peak * min(1, (step + 1) / warmup) * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))


def train(args, device):
    path = Path(args.data) if args.data else HERE / "input.txt"
    if not args.data and not path.exists():
        print("downloading Tiny Shakespeare...")
        path.write_bytes(urllib.request.urlopen(DATA_URL, timeout=60).read())
    text = path.read_text(encoding="utf-8")

    split = int(0.9 * len(text))  # held-out tail shows whether it learns or just memorises
    tok = Tokenizer.train(text[:split], vocab_size=512)
    train_data, val_data = (torch.tensor(tok.encode(t)) for t in (text[:split], text[split:]))
    cfg = Config(vocab_size=len(tok.vocab))
    if len(val_data) <= cfg.block_size:
        sys.exit(f"{path} is too small: need roughly {cfg.block_size * 40:,}+ characters")

    model = GPT(cfg).to(device)
    print(f"{device} | {sum(p.numel() for p in model.parameters()):,} parameters | "
          f"{len(train_data):,} training tokens")
    # Weight decay is for matrices only; decaying biases and norms hurts.
    opt = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if p.dim() >= 2], "weight_decay": 0.1},
        {"params": [p for p in model.parameters() if p.dim() < 2], "weight_decay": 0.0},
    ], betas=(0.9, 0.99))

    best, start = math.inf, time.time()
    for step in range(1, args.steps + 1):
        for group in opt.param_groups:
            group["lr"] = learning_rate(step, args.steps)
        _, loss = model(*get_batch(train_data, cfg.block_size, args.batch_size, device))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 250 == 0 or step == args.steps:
            train_loss, val_loss = (estimate_loss(model, d, args.batch_size, device)
                                    for d in (train_data, val_data))
            print(f"step {step:5d} | train {train_loss:.3f} | val {val_loss:.3f} | "
                  f"{time.time() - start:.0f}s", flush=True)
            if val_loss < best:
                best = val_loss
                torch.save({"config": asdict(cfg), "merges": list(tok.merges),
                            "model": model.state_dict()}, args.ckpt)
    print(f"best val loss {best:.3f}, saved to {args.ckpt}")


# --------------------------------------------------------------- 4. generation

def generate(args, device):
    if not Path(args.ckpt).exists():
        sys.exit(f"{args.ckpt} not found, run: python gpt.py train")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=True)
    tok = Tokenizer(ckpt["merges"])
    model = GPT(Config(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    idx = torch.tensor([tok.encode(args.prompt or "\n")], device=device)
    print(tok.decode(model.generate(idx, args.tokens, args.temperature, args.top_k)[0].tolist()))


def main():
    p = argparse.ArgumentParser(description="A GPT from scratch")
    p.add_argument("--ckpt", default=str(HERE / "ckpt.pt"), help="where the model is saved")
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train", help="train and save the model (overwrites --ckpt)")
    t.add_argument("--data", help="UTF-8 text file (default: Tiny Shakespeare)")
    t.add_argument("--steps", type=int, default=2000)
    t.add_argument("--batch-size", type=int, default=32)
    g = sub.add_parser("generate", help="write text with the saved model")
    g.add_argument("--prompt", default="\n")
    g.add_argument("--tokens", type=int, default=300)
    g.add_argument("--temperature", type=float, default=0.8, help="lower = safer, higher = wilder")
    g.add_argument("--top-k", type=int, default=50, help="only sample from the k likeliest tokens")
    args = p.parse_args()
    if args.command == "generate" and (args.temperature <= 0 or args.top_k < 1):
        p.error("--temperature must be above 0 and --top-k at least 1 (--top-k 1 is greedy)")

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    {"train": train, "generate": generate}[args.command](args, device)


if __name__ == "__main__":
    main()
