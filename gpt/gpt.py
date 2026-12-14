from pathlib import Path
import torch.nn as nn
from torch.nn import functional as F
import torch

# read the text (same trick as wavenet.py, but gpt.py is only 1 folder deep)
DATA = Path(__file__).resolve().parents[1] / 'data'
text = open(DATA / 'input.txt', 'r', encoding='utf-8').read()
print('length of text:', len(text))

# all the unique characters in the text, sorted
chars = sorted(list(set(''.join(text))))
vocab_size = len(chars)
print(''.join(chars))
print('vocab_size:', vocab_size)

# mappings: character -> integer and integer -> character

stoi = {s: i for i, s in enumerate(chars)}
itos = {i: s for s, i in stoi.items()}
encode = lambda s: [stoi[c]for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

# step 1 check
print(encode("hii there"))
assert decode(encode("hii there")) == "hii there"
print('encode/decode OK')

# step 2: encode the whole text into one long tensor of integers
data = torch.tensor(encode(text), dtype=torch.long)
print(data.shape)  # torch.Size([1115394])

# first 90% for training, last 10% for validation
n = int(len(data) * .9)
train_data = data[:n]
val_data = data[n:]

# step 3: batches
torch.manual_seed(1337)
batch_size = 4  # how many sequences in one batch
block_size = 8  # how many characters in each sequence

def get_batch(split):
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))  # random start positions
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i + 1 :i + block_size + 1] for i in ix])
    return x, y

# steps 2-3 checks
xb, yb = get_batch('train')
print(xb)
print(yb)
assert xb.shape == (4, 8)
assert torch.equal(xb[:, 1:], yb[:, :-1])  # y is x shifted left by one
print('get_batch OK')

# step 4: bigram model
class BigramLanguageModel(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()
        # each token reads off the scores for the next token from a lookup table
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        # idx and targets are both (B, T) tensors of integers
        logits = self.token_embedding_table(idx)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            # cross_entropy wants 2D logits (N, C) and 1D targets (N)
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)
        return logits, loss

    def generate(self, idx, max_new_tokens):
        # idx is (B, T): the text so far
        for _ in range(max_new_tokens):
            logits, loss = self(idx)       # predictions
            logits = logits[:, -1, :]      # only the last time step: (B, C)
            probs = F.softmax(logits, dim=1)
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            idx = torch.cat((idx, idx_next), dim=1)            # (B, T+1)
        return idx

# step 4 checks
m = BigramLanguageModel(vocab_size)
logits, loss = m(xb, yb)
print(logits.shape)  # (32, 65): 4 * 8 = 32 rows
print('loss', loss.item(), '(expect about 4.17 = -ln(1/65))')

# generate 100 characters, starting from a newline (index 0)
idx = torch.zeros((1, 1), dtype=torch.long)
print(decode(m.generate(idx, max_new_tokens=100)[0].tolist()))

# step 5: one head of self-attention
n_embd = 32

class Head(nn.Module):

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
        wei = q @ k.transpose(-2, -1) * self.head_size ** -0.5 # 
        # the future must not leak in: set scores above the diagonal to -inf
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        v = self.value(x)
        out = wei @ v      # (B, T, T) @ (B, T, head_size) -> (B, T, head_size)
        return out
    
# step 5 check 1: shape
torch.manual_seed(1337)
head = Head(16)
x = torch.randn(4, 8, 32)
assert head(x).shape == (4, 8, 16)
print('Head shape OK', head(x).shape)

# step 5 check 2 (the "done" check): changing position 5 must not change outputs before position 5
x2 = x.clone()
x2[:, 5, :] = torch.randn(4, 32)  # change only position 5
a, b = head(x), head(x2)
assert torch.allclose(a[:, :5], b[:, :5])      # positions 0-4: unchanged
assert not torch.allclose(a[:, 5:], b[:, 5:])  # positions 5-7: changed
print('Causal OK: the future does not leak into the past')

# chunk A: training
batch_size = 32     # bigger batches for training (the checks above used 4)
max_iters = 1000
eval_interval = 1000
eval_iters = 200
learning_rate = 1e-3

@torch.no_grad()
def estimate_loss(model):
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

torch.manual_seed(1337)
m = BigramLanguageModel(vocab_size)
optimizer = torch.optim.AdamW(m.parameters(), lr=learning_rate)

for it in range(max_iters):
    if it % eval_interval == 0 or it == max_iters - 1:
        losses = estimate_loss(m)
        print(f"step {it}: train {losses['train']:.4f}, val {losses['val']:.4f}")

    xb, yb = get_batch('train')
    logits, loss = m(xb, yb)
    optimizer.zero_grad(set_to_none=True)  # replaces: for p in parameters: p.grad = None
    loss.backward()
    optimizer.step()                       # replaces: p.data += -lr * p.grad

# sample 300 characters from the trained bigram
idx = torch.zeros((1, 1), dtype=torch.long)
print(decode(m.generate(idx, max_new_tokens=300)[0].tolist()))

# chunk B: a model with self-attention
class GPTLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.sa_head = Head(n_embd)               # one head, head_size = n_embd
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T))  # (T, n_embd)
        x = tok_emb + pos_emb
        x =  self.sa_head(x)
        logits = self.lm_head(x) # ... run x through lm_head: (B, T, vocab_size)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            # crop to the last block_size characters: the position table only has 8 rows
            idx_cond = idx[:, -block_size:]
            logits, loss = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx