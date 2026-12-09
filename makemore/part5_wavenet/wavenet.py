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
        return self.out

    def parameters(self):
        return [self.out]
        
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
        
        
n_embd = 10
emb_layer = Embedding(vocab_size, n_embd)
e = emb_layer(Xtr[:4])
assert e.shape == (4, 8, n_embd)
print('Embedding OK', e.shape)

flat = FlattenConsecutive(2)
assert flat(e).shape == (4, 4, 2 * n_embd)
print('FlattenConsecutive OK', flat(e).shape)


# --- Sequential tests ---
model = Sequential([Embedding(vocab_size, n_embd), FlattenConsecutive(2)])

# 1. it keeps the list of layers
assert len(model.layers) == 2

# 2. calling it runs every layer in order: (4, 8) -> (4, 8, 10) -> (4, 4, 20)
out = model(Xtr[:4])
assert out.shape == (4, 4, 2 * n_embd)

# 3. each layer still works on its own (the checks from CLAUDE.md)
e = model.layers[0](Xtr[:4])
assert e.shape == (4, 8, n_embd)
assert model.layers[1](e).shape == (4, 4, 2 * n_embd)

# 4. parameters() joins every layer's list into one flat list
#    Embedding has 1 tensor (weight), FlattenConsecutive has 0
assert len(model.parameters()) == 1
assert model.parameters()[0].shape == (vocab_size, n_embd)

print('Sequential OK', out.shape)