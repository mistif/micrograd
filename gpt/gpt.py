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