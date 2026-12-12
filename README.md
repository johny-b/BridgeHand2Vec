# BridgeHand2Vec

Code behind "BridgeHand2Vec Bridge Hand Representation" by Anna Sztyber-Betley, Filip Kołodziej, Jan Betley and Piotr Duszak (article accepted for [ECAI-23](https://ecai2023.eu/), not published yet).

## Installation

We used `python3.8.10`, other popular python versions should work as well.

```
pip3 install -r requirements.txt
```

## Repository contents

* BridgeHand2Vec models (see [Models](#models))
* [Notebook showing sample usage of the model](sample_usage.ipynb)
* Training script and (sample) training data

## Models

Three trained models are included. They share one architecture (`bh2vec/vectors_net.py`) and differ in size:

| File | Embedding | Hidden (embedding / prediction) | Parameters | RMSE (tricks) | Error ≤ 0.5 trick | Rounded prediction exact |
|---|---|---|---|---|---|---|
| `model.pth` | 8 | 32 / 128 | 22k | 0.391 | 82.0% | 70.0% |
| `model_32_64_256.pth` | 32 | 64 / 256 | 93k | 0.327 | 88.4% | 74.6% |
| `model_128_256_1024.pth` | 128 | 256 / 1024 | 1.43M | 0.282 | 92.5% | 77.9% |

All numbers are on `data/vectorsnet_test.csv` (both seatings of each deal, all five strains) and can be reproduced with

```
python3 accuracy.py model_128_256_1024.pth
```

`model.pth` is the model described in the paper. `model_128_256_1024.pth` was trained on a different, larger dataset:
1.17 million North–South deals (each used in all 24 suit permutations) whose targets are averaged over 100 double-dummy
layouts of the opponents' cards (the files in `data/` use 10); none of its training deals is in `data/vectorsnet_test.csv`
or `data/vectorsnet_val.csv`.

Loading any of them (the layer sizes are read from the weights):

```python
from bh2vec.tools import load_model, hand_to_vec, predict_tricks

net = load_model("model_128_256_1024.pth")
hand_to_vec(net, "AKQ4.J93.T72.865")                         # 128-dimensional embedding
predict_tricks(net, "AKQ4.J93.T72.865", "95.AK82.KQ4.AJ32")  # tricks in clubs, diamonds, hearts, spades, notrump
```

## Training

Run training on a small subset of the training data:

```
python3 train.py
```

This should take few minutes, run `tensorboard --logdir runs/vectors/` to watch the progress.

To train on the full dataset, unzip `data/vectorsnet_train.zip` file (e.g. `unzip data/vectorsnet_train.zip`) and change filenames in `train.py` script.
