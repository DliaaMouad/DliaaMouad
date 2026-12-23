"use strict";
// Runs the model from ../gpt/gpt.py on this device: same maths, one token at a time.
class TinyGPT {
  constructor({ config, merges, tensors }) {
    this.config = config;
    this.w = {};
    for (const [name, [rows, cols, scales, values]] of Object.entries(tensors)) {
      const scale = new Float32Array(TinyGPT.bytes(scales).buffer);
      const small = new Int8Array(TinyGPT.bytes(values).buffer);
      this.w[name] = Float32Array.from(small, (v, i) => v * scale[Math.floor(i / cols)]);
    }
    this.vocab = Array.from({ length: 256 }, (_, i) => [i]);
    this.merges = new Map();
    for (const [a, b] of merges) {
      this.merges.set(a * 65536 + b, this.vocab.length);
      this.vocab.push([...this.vocab[a], ...this.vocab[b]]);
    }
    this.reset();
  }

  static bytes(base64) {
    return Uint8Array.from(atob(base64), c => c.charCodeAt(0));
  }

  reset() {
    const { n_layer, n_embd, block_size } = this.config;
    this.pos = 0;
    this.cache = Array.from({ length: n_layer }, () => ({
      k: new Float32Array(block_size * n_embd), v: new Float32Array(block_size * n_embd),
    }));
  }

  encode(text) {
    const out = [];
    for (const chunk of text.match(/ ?[\p{L}\p{N}_]+| ?[^\s\p{L}\p{N}_]+|\s+/gu) ?? []) {
      let ids = [...new TextEncoder().encode(chunk)];
      while (ids.length > 1) {
        let best = Infinity;
        for (let i = 0; i + 1 < ids.length; i++) best = Math.min(best, this.merges.get(ids[i] * 65536 + ids[i + 1]) ?? Infinity);
        if (best === Infinity) break;
        const next = [];
        for (let i = 0; i < ids.length; i++) {
          if (i + 1 < ids.length && this.merges.get(ids[i] * 65536 + ids[i + 1]) === best) { next.push(best); i++; }
          else next.push(ids[i]);
        }
        ids = next;
      }
      out.push(...ids);
    }
    return out;
  }

  times(name, x) {  // matrix times vector
    const m = this.w[name], n = x.length, out = new Float32Array(m.length / n);
    for (let r = 0, i = 0; r < out.length; r++) {
      let sum = 0;
      for (let c = 0; c < n; c++) sum += m[i++] * x[c];
      out[r] = sum;
    }
    return out;
  }

  norm(name, x) {
    let sum = 0;
    for (const v of x) sum += v * v;
    const scale = 1 / Math.sqrt(sum / x.length + 1.1920929e-7), g = this.w[name];
    return x.map((v, i) => v * scale * g[i]);
  }

  step(id) {  // read one token, return a score for every possible next token
    const { n_layer, n_head, n_embd: E, block_size: T } = this.config, D = E / n_head, half = D / 2, p = this.pos++;
    const x = this.w["tok_emb.weight"].slice(id * E, (id + 1) * E);
    const add = y => y.forEach((v, i) => { x[i] += v; });
    for (let l = 0; l < n_layer; l++) {
      const b = `blocks.${l}.`, { k, v } = this.cache[l], slot = (p % T) * E, first = Math.max(0, p - T + 1);
      const qkv = this.times(b + "attn.qkv.weight", this.norm(b + "norm1.weight", x));
      for (let h = 0; h < n_head; h++) for (let i = 0; i < half; i++) {
        const angle = p * 10000 ** (-2 * i / D), cos = Math.cos(angle), sin = Math.sin(angle);
        for (const at of [h * D + i, E + h * D + i]) {  // the query, then the key
          const one = qkv[at], two = qkv[at + half];
          qkv[at] = one * cos - two * sin;
          qkv[at + half] = one * sin + two * cos;
        }
      }
      k.set(qkv.subarray(E, 2 * E), slot);
      v.set(qkv.subarray(2 * E), slot);
      const out = new Float32Array(E);
      for (let h = 0; h < n_head; h++) {
        const scores = [];
        for (let s = first; s <= p; s++) {
          let dot = 0;
          for (let i = h * D, at = (s % T) * E; i < (h + 1) * D; i++) dot += qkv[i] * k[at + i];
          scores.push(dot / Math.sqrt(D));
        }
        TinyGPT.softmax(scores).forEach((weight, j) => {
          for (let i = h * D, at = ((first + j) % T) * E; i < (h + 1) * D; i++) out[i] += weight * v[at + i];
        });
      }
      add(this.times(b + "attn.proj.weight", out));
      const up = this.times(b + "mlp.up.weight", this.norm(b + "norm2.weight", x)), n = up.length / 2;
      add(this.times(b + "mlp.down.weight", up.slice(0, n).map((value, i) => value * up[n + i] / (1 + Math.exp(-up[n + i])))));
    }
    return this.times("tok_emb.weight", this.norm("norm.weight", x));
  }

  static softmax(scores) {
    const max = Math.max(...scores), e = scores.map(s => Math.exp(s - max)), sum = e.reduce((a, b) => a + b, 0);
    return e.map(v => v / sum);
  }

  *generate(prompt, count, temperature = 0.8, topK = 50) {  // yields pieces of text
    this.reset();
    const decoder = new TextDecoder();
    let scores;
    const ids = this.encode(prompt || "\n").slice(-this.config.block_size);
    for (const id of ids) scores = this.step(id);
    for (let n = 0; n < count; n++) {
      const top = [...scores.keys()].sort((a, b) => scores[b] - scores[a]).slice(0, topK);
      const chances = TinyGPT.softmax(top.map(i => scores[i] / temperature));
      let r = Math.random(), pick = 0;
      while (pick < top.length - 1 && (r -= chances[pick]) > 0) pick++;
      yield decoder.decode(new Uint8Array(this.vocab[top[pick]]), { stream: true });
      scores = this.step(top[pick]);
    }
  }
}
if (typeof module !== "undefined") module.exports = TinyGPT;
