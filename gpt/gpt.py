from pathlib import Path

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