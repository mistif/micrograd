"""
My GPT, following Karpathy's "Let's build GPT", on tiny Shakespeare.

Layout:
  1. settings
  2. data: read text, encode/decode, train/val split, get_batch
  3. models: BigramLanguageModel, Head, GPTLanguageModel
  4. checks from today's plan
  5. training and sampling

Run from the repo root:  python gpt\\gpt.py
"""
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import functional as F

# ============================================================
# 1. settings
# ============================================================
batch_size = 32       # sequences per training batch
block_size = 8        # characters of context the model sees
n_embd = 32           # size of each character's embedding vector
max_iters = 5000      # training steps
eval_interval = 500   # print the loss every this many steps
eval_iters = 200      # batches to average for each printed loss
learning_rate = 1e-3
MODEL = 'gpt'         # 'gpt' (with attention) or 'bigram' (the baseline)

torch.manual_seed(1337)

# ============================================================
# 2. data
# ============================================================
# read the text (gpt.py is 1 folder deep, so the repo root is parents[1])
DATA = Path(__file__).resolve().parents[1] / 'data'
text = open(DATA / 'input.txt', 'r', encoding='utf-8').read()

# all the unique characters in the text, sorted
chars = sorted(list(set(text)))
vocab_size = len(chars)  # 65

# mappings: character -> integer and integer -> character
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for ch, i in stoi.items()}
encode = lambda s: [stoi[c] for c in s]            # string -> list of integers
decode = lambda l: ''.join([itos[i] for i in l])   # list of integers -> string

# encode the whole text, then first 90% for training, last 10% for validation
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]


def get_batch(split, batch_size=batch_size):
    # x: batch_size random chunks of block_size characters
    # y: the same chunks shifted 1 to the right (the next character at every position)
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))  # random start positions
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x, y


# ============================================================
# 3. models
# ============================================================
def lm_loss(logits, targets):
    # cross_entropy wants 2D logits (B*T, C) and 1D targets (B*T)
    B, T, C = logits.shape
    return F.cross_entropy(logits.view(B * T, C), targets.view(B * T))


class BigramLanguageModel(nn.Module):
    # baseline: each character looks up scores for the next one, using only itself

    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        logits = self.token_embedding_table(idx)  # (B, T) -> (B, T, vocab_size)
        loss = None if targets is None else lm_loss(logits, targets)
        return logits, loss

    def generate(self, idx, max_new_tokens):
        # idx is (B, T): the text so far
        for _ in range(max_new_tokens):
            logits, _ = self(idx)
            logits = logits[:, -1, :]                           # only the last time step: (B, C)
            probs = F.softmax(logits, dim=-1)                   # scores -> probabilities
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            idx = torch.cat((idx, idx_next), dim=1)             # (B, T+1)
        return idx


class Head(nn.Module):
    # one head of causal self-attention

    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)    # "what I contain"
        self.query = nn.Linear(n_embd, head_size, bias=False)  # "what I'm looking for"
        self.value = nn.Linear(n_embd, head_size, bias=False)  # "what I'll pass on"
        # lower-triangular matrix of ones: position t may only see positions 0..t
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.head_size = head_size

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)    # (B, T, head_size)
        q = self.query(x)  # (B, T, head_size)
        # attention scores: how much each position matches every other position
        wei = q @ k.transpose(-2, -1) * self.head_size ** -0.5     # (B, T, T)
        # the future must not leak in: scores above the diagonal become -inf
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)  # each row adds up to 1
        v = self.value(x)             # (B, T, head_size)
        return wei @ v                # (B, T, T) @ (B, T, head_size) -> (B, T, head_size)


class GPTLanguageModel(nn.Module):
    # embeddings -> one attention head -> scores for the next character

    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.sa_head = Head(n_embd)  # one head, head_size = n_embd
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)                  # (B, T, n_embd): what each character is
        pos_emb = self.position_embedding_table(torch.arange(T))  # (T, n_embd): where it sits
        x = tok_emb + pos_emb                                     # (B, T, n_embd)
        x = self.sa_head(x)                                       # (B, T, n_embd): look back
        logits = self.lm_head(x)                                  # (B, T, vocab_size)
        loss = None if targets is None else lm_loss(logits, targets)
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            # crop to the last block_size characters: the position table only has block_size rows
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


# ============================================================
# 4. checks from today's plan
# ============================================================
def run_checks():
    # step 1: encode/decode round trip
    assert decode(encode("hii there")) == "hii there"

    # steps 2-3: batches of shape (4, 8), y is x shifted left by one
    xb, yb = get_batch('train', batch_size=4)
    assert xb.shape == (4, 8)
    assert torch.equal(xb[:, 1:], yb[:, :-1])

    # step 4: an untrained bigram starts near -ln(1/65) = 4.17
    _, loss = BigramLanguageModel()(xb, yb)
    print(f'untrained bigram loss {loss.item():.2f} (ideal 4.17)')

    # step 5: Head(16) maps (4, 8, 32) to (4, 8, 16), and the future can't leak into the past
    head = Head(16)
    x = torch.randn(4, 8, n_embd)
    assert head(x).shape == (4, 8, 16)
    x2 = x.clone()
    x2[:, 5, :] = torch.randn(4, n_embd)          # change only position 5
    a, b = head(x), head(x2)
    assert torch.allclose(a[:, :5], b[:, :5])      # positions 0-4: unchanged
    assert not torch.allclose(a[:, 5:], b[:, 5:])  # positions 5-7: changed
    print('all checks OK')


# ============================================================
# 5. training and sampling
# ============================================================
@torch.no_grad()
def estimate_loss(model):
    # average the loss over eval_iters batches, so the number isn't noisy
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out


def train(model):
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    for it in range(max_iters):
        if it % eval_interval == 0 or it == max_iters - 1:
            losses = estimate_loss(model)
            print(f"step {it:5d}: train {losses['train']:.4f}, val {losses['val']:.4f}")

        xb, yb = get_batch('train')
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)  # replaces: for p in parameters: p.grad = None
        loss.backward()
        optimizer.step()                       # replaces: p.data += -lr * p.grad


if __name__ == '__main__':
    print('length of text:', len(text), '| vocab_size:', vocab_size)
    run_checks()

    m = GPTLanguageModel() if MODEL == 'gpt' else BigramLanguageModel()
    print('training', type(m).__name__, 'with', sum(p.numel() for p in m.parameters()), 'parameters')
    train(m)

    # sample 300 characters, starting from a newline (index 0)
    idx = torch.zeros((1, 1), dtype=torch.long)
    print(decode(m.generate(idx, max_new_tokens=300)[0].tolist()))