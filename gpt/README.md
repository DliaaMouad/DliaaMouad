# GPT from scratch

A small GPT-2-style language model in one file, [`gpt.py`](gpt.py). PyTorch supplies tensors, basic layers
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
   common neighbouring pair (`t`+`h` → `th`, `th`+`e` → `the`) until it has 512 tokens.
2. **Embeddings** (`GPT.forward`): each token id becomes a vector of 192 numbers, plus a vector for its position.
3. **Attention** (`Attention`): each token compares its *query* with the *keys* of earlier tokens and takes a weighted
   average of their *values*. Later tokens are masked, so it cannot peek at the answer.
4. **MLP** (`Block`): each token then processes what it gathered. Attention + MLP is one block; there are 4.
5. **Output** (`head`): the final vector becomes one score per vocabulary token, and softmax turns scores into probabilities.
6. **Training** (`train`): cross-entropy measures how surprised the model was by the real next token, backpropagation
   finds how each weight contributed, and AdamW nudges the weights. Repeat 2,000 times.
7. **Generation** (`GPT.generate`): sample a token from the probabilities, append it, repeat.

To change the model's size, edit `Config`.

## Results

The first full training run is still in progress; loss and sample text will be added here.
