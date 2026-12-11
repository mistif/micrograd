# ML from scratch

My path from zero to building neural networks by hand, ahead of building my own LLM.

## Folders

| Folder | What's in it |
|---|---|
| `intro/` | First models with pandas and scikit-learn: iris classifier, house prices |
| `pytorch_basics/` | PyTorch Learn the Basics tutorial (FashionMNIST) |
| `xor/` | Small nets with backprop by hand: XOR in plain Python and NumPy, a one-neuron OR net (`mae.py`) |
| `micrograd/` | Autograd engine (Value class, backprop, Neuron/Layer/MLP), following Karpathy |
| `mnist/` | Digit recognizer in pure NumPy, then the same net in PyTorch |
| `makemore/` | Karpathy's makemore, one folder per part: bigram, MLP, BatchNorm, WaveNet |
| `gpt/` | My GPT on tiny Shakespeare (next up) |
| `notes/` | Practice notebooks, e.g. matrix multiplication and rotations |
| `data/` | Datasets: `names.txt`, `home_data.csv`. MNIST downloads here too (git-ignored) |
| `archive/` | Things I'm not using right now but kept |

## Results

| Notebook | What I built | Result |
|---|---|---|
| `micrograd/micrograd.ipynb` | Autograd engine, following Karpathy | Loss 4.72 → 0.06 in 20 steps |
| `xor/XOR.py`, `xor/XORmatrices.py` | XOR network in NumPy, backprop by hand | Solves XOR |
| `mnist/mnist_numpy.ipynb` | 784-16-16-10 digit recognizer in pure NumPy: my own forward, backward, softmax and one-hot | Sigmoid 94.3%, ReLU 93.9% |
| `mnist/mnist_digits.ipynb` | Same net in PyTorch, then bigger experiments | 97.5% (512-512, ReLU) |
| `makemore/part3_batchnorm/makemore2.ipynb` | MLP with BatchNorm, then a 5-layer net built from my own Linear/BatchNorm1d/Tanh classes, with activation and gradient diagnostics | Val loss 2.106 (1 layer), 2.081 (5 layers) |
| `makemore/part5_wavenet/wavenet.py` | Hierarchical WaveNet-style model with my own Embedding, FlattenConsecutive and Sequential layers, block_size 8, 76,579 params | Val loss 1.994 (Karpathy: 1.993) |
| `pytorch_basics/pytorch_basics.ipynb` | PyTorch Learn the Basics tutorial | |
| `intro/01_first_model`, `intro/02_house_prices` | First models with pandas and scikit-learn | |

## Things I learned the hard way
- ReLU beats sigmoid when the net is big, because its slope is 1 instead of saturating.
- Too high a learning rate can kill every ReLU neuron for good (stuck at 10%).
- Softmax needs the row max subtracted first, or exp() overflows.

## Run it
Notebooks read data with paths relative to their own folder (e.g. `../../data/names.txt`), so open them from their folder in Jupyter. `.py` scripts like `makemore/part5_wavenet/wavenet.py` find `data/` themselves and run from anywhere.
