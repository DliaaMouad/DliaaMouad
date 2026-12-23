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

These numbers are from the first version; the new training run is still in progress.

The default run (1.9M parameters, 2,000 steps) took about 14 minutes on a 4-core CPU.

| step | train loss | validation loss |
|-----:|-----------:|----------------:|
| untrained | 6.24 | 6.24 |
| 250 | 3.52 | 3.68 |
| 1000 | 2.85 | 3.20 |
| 1750 (saved) | 2.63 | 3.01 |
| 2000 | 2.58 | 3.03 |

The untrained row is the theoretical value for guessing evenly among 512 tokens, `ln(512)`.

Unedited sample for the prompt `ROMEO:`

```
ROMEO:
My daughter, no day thought.

LUMNTES:
If thou art not: I did the look him in
Enoon much of lime about their proclaim.

MERCUTIO:
I do nothing too suitor to see it.
Ay, I will find to the enound
Been, I will be my object.
```

It has learned the play format, names and mostly real words, but not meaning. That takes far more data and a bigger model.
