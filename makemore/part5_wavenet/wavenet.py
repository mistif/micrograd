import random
from pathlib import Path

import torch
import torch.nn.functional as F

# read in all the names
# the path is built from this file's location, so it works from any folder
DATA = Path(__file__).resolve().parents[2] / 'data'
words = open(DATA / 'names.txt', 'r').read().splitlines()

# build the vocabulary of characters and mappings to/from integers
chars = sorted(list(set(''.join(words))))
stoi = {s: i + 1 for i, s in enumerate(chars)}
stoi['.'] = 0
itos = {i: s for s, i in stoi.items()}
vocab_size = len(itos)

# build the dataset
block_size = 8  # context length: how many characters we look at to predict the next one


def build_dataset(words):
    X, Y = [], []
    for w in words:
        context = [0] * block_size
        for ch in w + '.':
            ix = stoi[ch]
            X.append(context)
            Y.append(ix)
            context = context[1:] + [ix]  # crop and append

    X = torch.tensor(X)
    Y = torch.tensor(Y)
    print(X.shape, Y.shape)
    return X, Y


random.seed(42)
random.shuffle(words)
n1 = int(0.8 * len(words))
n2 = int(0.9 * len(words))

Xtr, Ytr = build_dataset(words[:n1])     # 80%
Xdev, Ydev = build_dataset(words[n1:n2])  # 10%
Xte, Yte = build_dataset(words[n2:])     # 10%

# step 1 check: every input row should hold 8 characters
assert Xtr.shape[1] == 8

# peek at the first examples to see what the model will see
for x, y in zip(Xtr[:10], Ytr[:10]):
    print(''.join(itos[ix.item()] for ix in x), '-->', itos[y.item()])

# a class is a blueprint, its name starts with a capital letter
class Embedding:

    # __init__ runs once, when you create the object
    # save anything you want to keep on self
    def __init__(self, num_embeddings, embedding_dim):
        self.weight = torch.randn(num_embeddings, embedding_dim)

    # __call__ runs when you use the object like a function
    def __call__(self, x):
        self.out = self.weight[x]
        return self.out

    # parameters returns the tensors that training should update
    def parameters(self):
        return [self.weight]

class FlattenConsecutive:
    
    def __init__(self, n):
        self.n = n
    
    def __call__(self, x):
        B, T, C = x.shape
        self.out = x.view(B, T // self.n, C * self.n)
        if self.out.shape[1] == 1:
            self.out = self.out.squeeze(1)
        return self.out

    def parameters(self):
        return []
        
class Sequential:

    def __init__(self, layers):
        self.layers = layers

    def __call__(self, x):
        
        for layer in self.layers:
            x = layer(x)
        self.out = x
        return self.out

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]
        
g = torch.Generator().manual_seed(42)  # makes the random weights the same every run

class Linear:

    def __init__(self, fan_in, fan_out, bias=True):
        # divide by sqrt(fan_in) so the output has roughly the same std as the input
        self.weight = torch.randn((fan_in, fan_out), generator=g) / fan_in**0.5
        self.bias = torch.zeros(fan_out) if bias else None

    def __call__(self, x):
        self.out = x @ self.weight
        if self.bias is not None:
            self.out += self.bias
        return self.out

    def parameters(self):
        return [self.weight] + ([] if self.bias is None else [self.bias])


class BatchNorm1d:

    def __init__(self, dim, eps=1e-5, momentum=0.1):
        self.eps = eps            # avoids dividing by zero
        self.momentum = momentum  # how fast the running stats follow each batch
        self.training = True      # batch stats when training, running stats when not
        # parameters (trained with backprop)
        self.gamma = torch.ones(dim)
        self.beta = torch.zeros(dim)
        # buffers (updated with a running average, not backprop)
        self.running_mean = torch.zeros(dim)
        self.running_var = torch.ones(dim)

    def __call__(self, x):
        # forward pass
        if self.training:
            if x.ndim == 2:
                dim = 0
            if x.ndim == 3:
                dim = (0, 1)
            xmean = x.mean(dim, keepdim=True)  # batch mean
            xvar = x.var(dim, keepdim=True)    # batch variance
        else:
            xmean = self.running_mean
            xvar = self.running_var
        xhat = (x - xmean) / torch.sqrt(xvar + self.eps)  # normalize to unit variance
        self.out = self.gamma * xhat + self.beta
        # update the buffers
        if self.training:
            with torch.no_grad():
                self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * xmean
                self.running_var = (1 - self.momentum) * self.running_var + self.momentum * xvar
        return self.out

    def parameters(self):
        return [self.gamma, self.beta]


class Tanh:

    def __call__(self, x):
        self.out = torch.tanh(x)
        return self.out

    def parameters(self):
        return []

n_embd = 24     # Karpathy's sizes for this model
n_hidden = 128
model = Sequential([
    Embedding(vocab_size, n_embd),
    FlattenConsecutive(2), Linear(n_embd * 2, n_hidden, bias=False), BatchNorm1d(n_hidden), Tanh(),
    FlattenConsecutive(2), Linear(n_hidden * 2, n_hidden, bias=False), BatchNorm1d(n_hidden), Tanh(),
    FlattenConsecutive(2), Linear(n_hidden * 2, n_hidden, bias=False), BatchNorm1d(n_hidden), Tanh(),
    Linear(n_hidden, vocab_size),
])

with torch.no_grad():
    model.layers[-1].weight *= 0.1  # less confident at the start, so the first loss is near 3.30

parameters = model.parameters()
print(sum(p.nelement() for p in parameters))  # number of parameters
for p in parameters:
    p.requires_grad = True

# step 3 checks
e = model.layers[0](Xtr[:4]); assert e.shape == (4, 8, n_embd)
assert model.layers[1](e).shape == (4, 4, 2 * n_embd)
assert model(Xtr[:4]).shape == (4, 27)
print('Model OK', model(Xtr[:4]).shape)

model(Xtr[:32])
rm = model.layers[3].running_mean
print('running mean shape', rm.shape)
assert rm.numel() == n_hidden
print('BatchNorm Ok')

# step 5: training
max_steps = 200000
batch_size = 32
lossi = []
for i in range(max_steps):
    # minibatch construct
    ix = torch.randint(0, Xtr.shape[0], (batch_size,), generator=g)
    Xb, Yb = Xtr[ix], Ytr[ix]

    # forward pass
    logits = model(Xb)
    loss = F.cross_entropy(logits, Yb)

    # backward pass
    for p in parameters:
        p.grad = None
    loss.backward()

    # update: lr 0.1, then 0.01 for the last 50k steps
    lr = 0.1 if i < 150000 else 0.01
    for p in parameters:
        p.data += -p.grad * lr

    # track stats
    if i % 10000 == 0:
        print(f'{i:7d}/{max_steps:7d}: {loss.item():.4f}')
    lossi.append(loss.log10().item())
    
    
# put the BatchNorm layers in eval mode: use running stats, not batch stats
for layer in model.layers:
    layer.training = False

@torch.no_grad()
def split_loss(split):
    x, y = {'train': (Xtr, Ytr), 'val': (Xdev, Ydev), 'test': (Xte, Yte)}[split]
    logits = model(x)
    loss = F.cross_entropy(logits, y)
    print(split, loss.item())

split_loss('train')
split_loss('val')

# sample 20 names
for _ in range(20):
    out = []
    context = [0] * block_size
    while True:
        logits = model(torch.tensor([context]))
        probs = F.softmax(logits, dim=1)
        ix = torch.multinomial(probs, num_samples=1, generator=g).item()
        context = context[1:] + [ix]
        out.append(ix)
        if ix == 0:
            break
    print(''.join(itos[i] for i in out))
# Embedding(vocab_size, n_embd)                     (4, 8)      -> (4, 8, 10)
# FlattenConsecutive(2)                             (4, 8, 10)  -> (4, 4, 20)
# Linear(n_embd * 2, n_hidden, bias=False)          (4, 4, 20)  -> (4, 4, 68)
# BatchNorm1d(n_hidden), Tanh()                     (4, 4, 68)  -> (4, 4,68)
# FlattenConsecutive(2)                             (4, 4, 68) -> (4, 2, 136)
# Linear(n_hidden * 2, n_hidden, bias=False)        (4, 2, 136) -> (4, 2, 68)
# BatchNorm1d(n_hidden), Tanh()                     ..
# FlattenConsecutive(2)                             (4, 2, 68) -> (4, 1, 136)
# Linear(n_hidden * 2, n_hidden, bias=False)        (4, 1, 136) -> (4 , 1, 68)
# BatchNorm1d(n_hidden), Tanh()                     ...
# Linear(n_hidden, vocab_size)                      (4, 1, 68) -> (4, 1, 68)