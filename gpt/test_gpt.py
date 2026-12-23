"""Run with: python test_gpt.py"""
import json
import math
import shutil
import subprocess
import tempfile
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from export import export, quantize
from gpt import GPT, Attention, Config, Tokenizer, estimate_loss, rotate

CFG = Config(vocab_size=300, block_size=16, n_layer=2, n_head=2, n_embd=32, dropout=0.0)


def test_tokenizer_round_trip():
    tok = Tokenizer.train("the cat sat on the mat. the end.\n" * 20, 270)
    assert len(tok.encode("the the the")) < len("the the the")
    for s in ["", "the cat", "  odd   spaces\n\n\t", "snake_case, 123!?", "héllo مرحبا 👋🏽"]:
        assert tok.decode(tok.encode(s)) == s


def test_attention_matches_pytorch():
    attn, x = Attention(CFG), torch.randn(3, 10, 32)
    q, k, v = attn.qkv(x).view(3, 10, 3, 2, 16).permute(2, 0, 3, 1, 4)
    cos, sin = attn.cos[:10], attn.sin[:10]
    want = F.scaled_dot_product_attention(rotate(q, cos, sin), rotate(k, cos, sin), v, is_causal=True)
    want = attn.proj(want.transpose(1, 2).reshape(3, 10, 32))
    assert torch.allclose(attn(x), want, atol=1e-6)


def test_rotation_encodes_distance():
    attn, q, k = Attention(CFG), torch.randn(16), torch.randn(16)
    score = lambda i, j: rotate(q, attn.cos[i], attn.sin[i]) @ rotate(k, attn.cos[j], attn.sin[j])
    assert torch.allclose(score(5, 2), score(13, 10), atol=1e-5)  # same distance, same score
    assert not torch.allclose(score(5, 2), score(5, 4), atol=1e-3)


def test_cache_matches_full_pass():
    model, idx = GPT(CFG), torch.randint(300, (2, 16))
    cache = [{} for _ in model.blocks]
    parts = [model(p, cache=cache)[0] for p in idx.split([7, 3, 1, 1, 1, 1, 1, 1], dim=1)]
    assert torch.allclose(torch.cat(parts, dim=1), model(idx)[0], atol=1e-5)


def test_cannot_see_the_future():
    model, a = GPT(CFG), torch.randint(300, (1, 16))
    b = a.clone()
    b[0, 8:] = (b[0, 8:] + 1) % 300
    la, lb = model(a)[0], model(b)[0]
    assert torch.allclose(la[0, :8], lb[0, :8], atol=1e-6)
    assert not torch.allclose(la[0, 8:], lb[0, 8:], atol=1e-3)


def test_learns_and_generates():
    model, seq = GPT(CFG), torch.randperm(300)[:17][None]
    x, y = seq[:, :-1], seq[:, 1:]
    first = model(x, y)[1].item()
    assert abs(first - math.log(300)) < 0.5  # untrained = uniform guessing
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(200):
        loss = model(x, y)[1]
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.05
    assert model.generate(seq[:, :1], 16, top_k=1).tolist() == seq.tolist()
    assert model.generate(seq[:, :1], 40).shape == (1, 41)  # longer than block_size


def test_loss_estimate_is_repeatable():
    model = GPT(CFG)
    for size in (17, 1000):  # 17 = one window, the smallest data train() accepts
        data = torch.randint(300, (size,))
        assert estimate_loss(model, data, 4, "cpu") == estimate_loss(model, data, 4, "cpu")


def test_browser_version_matches():
    if not shutil.which("node"):
        return print("skipped, needs node:", end=" ")
    text = "the cat sat on the mat. héllo 👋 \n\n" * 9
    tok = Tokenizer.train(text, 300)
    model = GPT(Config(**{**asdict(CFG), "vocab_size": len(tok.vocab)})).eval()
    ids = tok.encode(text)
    assert len(ids) > 2 * CFG.block_size  # so the cache has to drop old tokens
    with torch.no_grad(), tempfile.TemporaryDirectory() as d:
        export({"config": asdict(model.cfg), "merges": list(tok.merges), "model": model.state_dict()}, d + "/m.json")
        for w in model.parameters():
            scale, small = quantize(w)
            w.copy_((scale * small).view_as(w))
        code = ("const G=require(process.argv[1]),g=new G(JSON.parse(require('fs').readFileSync(process.argv[2])));"
                "const ids=g.encode(process.argv[3]);console.log(JSON.stringify([ids,ids.map(i=>[...g.step(i)])]))")
        app = Path(__file__).resolve().parent.parent / "solenne" / "gpt.js"
        out = subprocess.run(["node", "-e", code, str(app), d + "/m.json", text], capture_output=True, text=True, check=True)
        got_ids, got = json.loads(out.stdout)
        cache = [{} for _ in model.blocks]
        want = torch.cat([model(torch.tensor([[i]]), cache=cache)[0][0] for i in ids])
    assert got_ids == ids
    assert torch.allclose(torch.tensor(got), want, atol=1e-4)


if __name__ == "__main__":
    torch.manual_seed(0)
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
