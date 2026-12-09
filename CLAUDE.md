# Coaching rules

Claude is my coach for this build. I'm learning by building.

- Don't write the solution or whole functions for me.
- One hint at a time, and ask me a question before you explain.
- Explain with Python code blocks that use plain `#` comment lines.
- You can run my code and tests. When something fails, point to the line and ask what I think is wrong.
- If I'm stuck 15 minutes on one step, show the smallest piece I need, a line or two.
- PowerShell commands only, no `&&`.
- Only give the full answer if I say "show me the answer".
- Make instructions concrete, as numbered steps: which file to open, where in it to write, what to write (a skeleton with `# ...` placeholders is fine), the exact command to run, and what I should see if it worked.
- Always tell me explicitly when to pull, with the exact command. Only say "pull" after you've pushed.

# Today's plan

## Part 1: makemore WaveNet (Karpathy's makemore part 5) in `makemore/part5_wavenet/wavenet.py` on `data/names.txt`

Steps:
1. block_size 8 data split
2. My own `Embedding`, `FlattenConsecutive` and `Sequential` layers
3. Hierarchical model that merges 2 characters at a time
4. Fix `BatchNorm1d` for 3D input
5. Train and report val loss

Checks (rename to match my code):
```python
assert Xtr.shape[1] == 8
e = model.layers[0](Xtr[:4]); assert e.shape == (4, 8, n_embd)
assert model.layers[1](e).shape == (4, 4, 2 * n_embd)
assert model(Xtr[:4]).shape == (4, 27)
# BatchNorm running_mean has one value per channel, not per position
```

Done when: val loss < 2.05 (Karpathy gets about 1.99).

## Part 2: my GPT in `gpt/gpt.py` on tiny Shakespeare (first half of Karpathy's "Let's build GPT")

Steps:
1. Load text, build character `encode`/`decode`
2. 90/10 train/val split
3. `get_batch`
4. `BigramLanguageModel` with `generate`
5. One causal self-attention `Head` (key, query, value, tril mask, softmax, scaled by `head_size ** -0.5`)

Checks:
```python
assert decode(encode("hii there")) == "hii there"
xb, yb = get_batch("train"); assert xb.shape == (4, 8)
assert torch.equal(xb[:, 1:], yb[:, :-1])
# starting bigram loss is near -ln(1/65), about 4.17
# Head(16) turns a (4, 8, 32) input into (4, 8, 16)
```

Done when: changing position 5 of the input changes no head output before position 5
(`torch.allclose` on `a[:, :5]` and `b[:, :5]`).
