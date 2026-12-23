# GPT from scratch

A small language model in one file, [`gpt.py`](gpt.py). PyTorch supplies tensors, basic layers
and gradients. The tokenizer, attention, transformer, training loop and sampling are written by hand.

## Run it

```bash
pip install torch numpy
python test_gpt.py                       # quick self-check
python gpt.py train                      # downloads Tiny Shakespeare, saves ckpt.pt
python gpt.py generate --prompt "ROMEO:"
```

Train on your own writing with `python gpt.py train --data my_text.txt`. A CUDA or Apple GPU is used if there is one.
Training overwrites `ckpt.pt`; to keep several models, use `python gpt.py --ckpt other.pt train`.

## How it works

A GPT does one thing: given some text, predict the next token. Writing is that prediction in a loop.

1. **Tokenizer** (`Tokenizer`): text becomes numbers. It starts with the 256 byte values and keeps merging the most
   common neighbouring pair (`h`+`e` → `he`, then `␣t`+`he` → `␣the`, where `␣` is a space) until it has 512 tokens.
2. **Embeddings** (`GPT.forward`): each token id becomes a vector of 192 numbers.
3. **Attention** (`Attention`): each token compares its *query* with the *keys* of earlier tokens and takes a weighted
   average of their *values*. Later tokens are masked, so it cannot peek at the answer.
   Word order comes from *rotary positions* (`rotate`): queries and keys are turned by an angle that depends on their
   position, so their match depends on how far apart the two tokens are.
4. **MLP** (`SwiGLU`): each token then processes what it gathered. One half of the hidden layer acts as a gate on the
   other half. Attention + MLP is one block; there are 4, with `RMSNorm` keeping the numbers in a stable range.
5. **Output** (`head`): the final vector becomes one score per vocabulary token, and softmax turns scores into probabilities.
6. **Training** (`train`): cross-entropy measures how surprised the model was by the real next token, backpropagation
   finds how each weight contributed, and AdamW nudges the weights. Repeat 2,000 times.
7. **Generation** (`GPT.generate`): sample a token from the probabilities, append it, repeat.
   A *KV cache* keeps the keys and values of earlier tokens, so each step only processes the new one.

To change the model's size, edit `Config`.

## Train it on business books

```bash
python books.py                                                       # downloads 11 old books, writes business.txt
python gpt.py --ckpt business.pt train --data business.txt --steps 4000   # about 26 minutes on a 4-core CPU
python export.py business.pt ../mouad/gpt.json                        # shrinks it for the phone app
```

The books are free of copyright and come from Project Gutenberg: P. T. Barnum, Benjamin Franklin, Andrew Carnegie,
Samuel Smiles, Orison Swett Marden and others. [`books.py`](books.py) lists them all.

## GPT-2 style vs. this version

The first version (commit `95d9beb`) followed GPT-2. This one uses parts found in many newer published models:

| part | before | now |
|------|--------|-----|
| position | learned table | rotary positions |
| normalisation | LayerNorm | RMSNorm |
| MLP | GELU | SwiGLU |
| generation | reprocesses all text each step | KV cache |

On a 4-core CPU, generation went from 221 to 476 tokens per second. A training step got slower, 324 to 389 ms.

## Results

Both versions were trained once with the default settings (1.9M parameters, 2,000 steps), then scored on the whole
validation split: 58,624 tokens neither had trained on. Lower is better.

| version | validation loss |
|---------|----------------:|
| guessing evenly among 512 tokens, `ln(512)` | 6.24 |
| GPT-2 style | 3.02 |
| this version | **2.78** |

Training takes roughly 12 to 15 minutes on a 4-core CPU.

As a correctness check, the trained weights were loaded into the Llama implementation in Hugging Face `transformers`,
which uses the same design. The outputs matched to within 0.00002, and 100 tokens of greedy text were identical.

Unedited sample for the prompt `JULIET:`

```
JULIET:
It shall be found, if you shall be done:
His child is safely keep their pity
Of tears to the Bohemia; he is careful.

POLIXENES:
It was, my lords,
If you may be done: I come, boy,
When I will fear, have you enjoy'd
```

It has learned the play format, names and mostly real words, but not meaning. That takes far more data and a bigger model.

### Business books

The last 10% of every book was held back for scoring. *Bits per byte* measures how surprised a model is by each
character, so it can compare models with different tokens. Lower is better.

| model, on held-back business text | bits per byte |
|---|---:|
| trained on Shakespeare | 2.92 |
| trained on the business books | **1.74** |

Both rows use the same 300,000 characters. On all 222,208 held-back tokens the business model's loss is 2.61, and the
8-bit phone version scores the same. Three of the books are by Marden and share some passages, so the real score may be
slightly worse.

Unedited sample for the prompt `The secret of success is`:

```
The secret of success is prepared.

The fact that there is nothing in these correctness—yes it is sure by which investments and efforts of energy and
reputation; and the significance in the defeat of integrity and sense.
```
