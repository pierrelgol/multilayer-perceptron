# multilayer-perceptron

A multilayer perceptron written from scratch in Zig that classifies breast tumours of the Wisconsin dataset as malignant or benign.

```sh
make
./mlp split
./mlp train
./mlp predict
./mlp visualize
```

`make` downloads Zig 0.17.1 when it is missing, and Zig downloads raylib. Linux also needs the X11 and OpenGL development headers.

| Command | Purpose |
|---|---|
| `split` | shuffle the dataset and write `data_train.csv` and `data_valid.csv` |
| `train` | train, save `model.zon` and `history.zon`, then show the learning curves |
| `predict` | load the model, predict a dataset and print the binary cross-entropy |
| `compare` | show several histories on the same graphs |
| `visualize` | explore the data and watch each step of the training |

`./mlp --help` lists every option with its default value. `--patience N` stops when the validation loss has not improved for N epochs and restores the best weights; 0 turns it off.

```sh
./mlp train --layer 24 24 24 --epochs 84 --loss categoricalCrossentropy --batch_size 8 --learning_rate 0.0314
./mlp train --optimizer adam --patience 10 --history adam.zon
./mlp compare --history history.zon adam.zon
```

`make test` runs the unit tests, including a numerical check of the backpropagation gradients.
