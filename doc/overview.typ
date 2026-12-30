#import "style.typ": *
#show: document-style.with(title: "How the multilayer perceptron works")

#banner("Multilayer perceptron", "How it works and how every part is implemented")

= The program in one page

The program learns to tell a malignant breast tumour from a benign one. Its input is 30 measurements of cell nuclei taken from one patient. Its output is two probabilities, one per diagnosis. Everything between the two is written from scratch in Zig: the network, backpropagation, the optimizers and the metrics. The only dependency is raylib, and it is used only to draw.

#let stage(name, file) = box(fill: panel, stroke: 0.6pt + accent, radius: 3pt, inset: 7pt, width: 100%, align(center)[#text(font: sans, size: 9pt, weight: "bold", name) \ #text(size: 7.5pt, fill: quiet, file)])
#let arrow = align(center + horizon, text(fill: accent, size: 13pt, sym.arrow.r))
#figure(
  grid(columns: (1fr, 14pt, 1fr, 14pt, 1fr, 14pt, 1fr), column-gutter: 4pt, align: horizon,
    stage("split", "data_train.csv, data_valid.csv"), arrow,
    stage("train", "model.zon, history.zon"), arrow,
    stage("predict", "binary cross-entropy"), arrow,
    stage("compare", "curves of several runs"),
  ),
  caption: [Predict and compare read what train wrote. The fifth command, visualize, only needs the two data files.],
)

A single executable, `mlp`, holds the three programs of the subject and the two display tools. The first argument selects the command.

#table(columns: (auto, 1fr),
  [File], [Role],
  [`main.zig`, `arguments.zig`], [choose the command, turn `--name value` pairs into a typed `Options` struct, print the help],
  [`commands/*.zig`], [one file per command; each has a `summary`, an `Options` struct with a `default`, and a `run` function],
  [`mlp/dataset.zig`], [read and check the CSV file],
  [`mlp/Scaler.zig`], [put every feature on the same scale],
  [`mlp/Network.zig`], [layers, activations, softmax, feedforward, backpropagation],
  [`mlp/Optimizer.zig`], [the four update rules],
  [`mlp/Trainer.zig`], [shuffle, batches, one epoch of training],
  [`mlp/Metrics.zig`], [both cross-entropies, accuracy, precision, recall, F1],
  [`mlp/Model.zig`, `storage.zig`], [save and reload the topology, the scaler and the weights],
  [`ui/*.zig`], [the charts and the four scenes of the visualizer],
)

The dependencies go one way. `mlp/` never imports `ui/`: the learning code does not know that a window exists. The visualizer calls the same `Trainer` as the `train` command, so what it shows is the real algorithm and not a separate demonstration.

*Results.* With default options, the network reaches 98.25 % accuracy and a binary cross-entropy of 0.0526 on the 114 validation patients. One split proves little, so the same run was repeated on 30 different splits. The mean accuracy is 98.0 % and the mean loss is 0.062 (section 10).

#pagebreak()
= The data and its preparation

The file has 569 rows and 32 columns: an identifier, the diagnosis (`M` or `B`), and 30 numbers. Those numbers are 10 measurements of the nuclei, each given as a mean, a standard error and a worst value. There are 357 benign and 212 malignant cases, so a program that always answers "benign" is already right 63 % of the time. Accuracy alone is therefore not enough to judge the model.

#screen("data", [Data scene. Left, how far apart the two classes are for each feature. Right, the feature "concave points worst" separates most patients on its own, but the two classes still overlap.], width: 84%)

== Reading the file

`Sample.parse` splits a line on commas and checks everything: the diagnosis must be `M` or `B`, there must be exactly 30 numbers, and each must be finite and of a sane size. An error is reported with the file name and the line number. The identifier is kept to print predictions, but it is never given to the network, because it says nothing about the tumour.

== Splitting

`split` shuffles the rows with a seeded generator, then writes the first 80 % to the training file and the rest to the validation file. The same seed always gives the same files. The network never learns from the validation part, so its score there estimates how it behaves on new patients.

== Scaling

The raw features have very different sizes: an area is around 650, a smoothness around 0.1. Without preparation, the area would dominate every weighted sum. Each feature is therefore standardized with its mean $mu$ and its standard deviation $sigma$:

$ x' = (x - mu) / sigma $

After this step, every training feature has mean 0 and deviation 1. The values $mu$ and $sigma$ come from the *training set only*. Computing them on all the data would let information about the validation patients leak into the training. They are saved in the model file, because a prediction must apply exactly the same transformation.

#pagebreak()
= The network

== A neuron and a layer

A neuron computes a weighted sum of its inputs, adds a bias, and passes the result through an activation function: $a = f(sum_k w_k x_k + b)$. A dense layer is a group of neurons that all read the same inputs. By default the network has 30 inputs, two hidden layers of 24 neurons, and 2 outputs.

#let layer-box(title, size, note) = align(center, box(width: 100%, fill: panel, stroke: 0.6pt + accent, radius: 3pt, inset: 6pt)[#text(font: sans, size: 9pt, weight: "bold", title) \ #size \ #text(size: 8pt, fill: quiet, note)])
#let weight-arrow(count) = align(center + horizon)[#text(size: 7.5pt, count) \ #text(fill: accent, size: 13pt, sym.arrow.r)]
#figure(grid(columns: (1fr, 42pt, 1fr, 42pt, 1fr, 42pt, 1fr), align: horizon,
  layer-box("input", "30", "features"), weight-arrow("744"),
  layer-box("hidden", "24", "sigmoid"), weight-arrow("600"),
  layer-box("hidden", "24", "sigmoid"), weight-arrow("50"),
  layer-box("output", "2", "softmax")),
  caption: [The default topology. Above each arrow, the number of parameters: (inputs + 1) × neurons. The total is 1 394.])

Without activation functions, two layers would collapse into one, because a linear function of a linear function is still linear. The activation is what allows a curved boundary between the classes. Three are available. Each derivative is written using the neuron's *output* $a$, which is already in memory when backpropagation needs it.

#table(columns: (auto, 1fr, 1fr, 1.4fr),
  [`--activation`], [$f(z)$], [$f'(z)$], [Character],
  [sigmoid (default)], [$1 \/ (1 + e^(-z))$], [$a (1 - a)$], [between 0 and 1, smooth, learns slowly],
  [tanh], [$tanh(z)$], [$1 - a^2$], [between -1 and 1, centred on 0],
  [relu], [$max(0, z)$], [1 if $a > 0$, else 0], [cheap, does not saturate for $z > 0$],
)

== Memory layout

All the weights and biases live in *one* array, `parameters`. A second array of the same size, `gradients`, holds their derivatives. In a `Layer`, the weights, the biases and their gradients are slices into those two arrays.

#let cell(body, tint) = box(width: 100%, fill: tint, stroke: 0.5pt + quiet, inset: 5pt, align(center, text(size: 8pt, body)))
#figure(grid(columns: (4fr, 1.2fr, 3.4fr, 1.2fr, 1.6fr, 0.9fr),
  cell("weights 1", accent.lighten(75%)), cell("biases 1", warm.lighten(75%)), cell("weights 2", accent.lighten(75%)), cell("biases 2", warm.lighten(75%)), cell("weights 3", accent.lighten(75%)), cell("b 3", warm.lighten(75%))),
  caption: [One flat array. The weights of neuron $n$ are the $n$-th row of its layer's block.])

This choice removes code everywhere else. An optimizer is a single loop over two arrays and knows nothing about layers. Saving the model means writing one list, and loading it means one copy.

== Starting values

If all the weights started equal, all the neurons of a layer would receive the same gradient and stay identical forever. The weights are therefore random, and the biases start at 0. The range matters: too large and the sigmoids saturate, too small and the signal fades. `heUniform` draws in $plus.minus sqrt(6 \/ n_"in")$, and `xavierUniform` in $plus.minus sqrt(6 \/ (n_"in" + n_"out"))$.

#screen("net_forward", [Network scene, first step. Blue is positive and red is negative, for the values of the neurons and for the weights of the active layer.], width: 66%)

#pagebreak()
= Feedforward

Feedforward is the computation of a prediction. The features enter the first layer, the outputs of each layer become the inputs of the next, and the last layer gives the answer. Nothing is learned during this step.

#snippet("mlp/Network.zig", "fn computeWeightedSums")
#snippet("mlp/Network.zig", "pub fn forward")

The loop has no special case for the first layer: `inputs` starts as the features and is replaced after each layer. The outputs stay stored in each layer because backpropagation will need them.

== Softmax

The output layer gives two raw scores, $z_0$ for benign and $z_1$ for malignant. Softmax turns them into probabilities. They are positive, their sum is 1, and the larger score keeps the larger probability:

$ p_i = e^(z_i) / (sum_j e^(z_j)) $

#snippet("mlp/Network.zig", "fn softmax")

The code first subtracts the largest score. This does not change the result, because the same factor appears above and below the fraction. It does prevent an overflow: $e^1000$ is infinite in floating point, while $e^0 = 1$ is safe. A unit test checks the scores 1000 and 1001.

#pagebreak()
= Measuring the error

== Categorical cross-entropy, used for training

The loss must be one number that says how wrong a prediction is. Cross-entropy looks only at the probability given to the correct class $c$:

$ E = -log p_c $

A confident correct answer costs almost nothing: $p_c = 0.99$ gives 0.01. A hesitation, $p_c = 0.5$, gives 0.69. A confident mistake, $p_c = 0.01$, gives 4.6. This is why the loss tells more than the accuracy: two models can make the same number of mistakes while one of them is far more certain of its errors.

== Binary cross-entropy, used for evaluation

The subject asks the prediction program to use this formula, where $y_n$ is 1 for a malignant tumour and $p_n$ is the predicted probability of malignancy:

$ E = -1/N sum_(n=1)^N [y_n log p_n + (1 - y_n) log(1 - p_n)] $

#snippet("mlp/Metrics.zig", "pub fn binaryCrossEntropy")

For each patient, only one of the two terms is not zero. With two softmax outputs, $1 - p_n$ is exactly the benign probability, so both formulas give the same value. A unit test checks this, and it is visible in practice: the last `val_loss` printed by `train` equals the value printed by `predict`. The clamp keeps the logarithm away from 0.

== The other metrics

Each prediction falls into one of four cases. "Positive" means malignant.

#table(columns: (auto, 1fr, 1fr),
  [], [Predicted benign], [Predicted malignant],
  [*Actual benign*], [true negative: 73], [false positive: 1, a false alarm],
  [*Actual malignant*], [false negative: 1, a missed cancer], [true positive: 39],
)

These are the counts of the default model on the validation set. The metrics are derived from them:

#table(columns: (auto, auto, 1fr, auto),
  [Metric], [Formula], [Question it answers], [Value],
  [accuracy], [(TP + TN) / all], [How many answers are correct?], [0.9825],
  [precision], [TP / (TP + FP)], [When it says malignant, is it right?], [0.9750],
  [recall], [TP / (TP + FN)], [How many cancers does it find?], [0.9750],
  [F1 score], [2 TP / (2 TP + FP + FN)], [Are precision and recall both good?], [0.9750],
)

In medicine a missed cancer is usually worse than a false alarm, so recall deserves special attention. If a denominator is 0, for example when the model never answers "malignant", the metric is defined as 0.

#pagebreak()
= Backpropagation

Learning needs the derivative $partial E \/ partial w$ of the loss for all 1 394 parameters. Backpropagation computes them in one pass, from the output back to the input, with the chain rule. The key quantity is the error of a neuron, $delta = partial E \/ partial z$.

== Step 1: the output layer

With softmax and cross-entropy together, the derivatives simplify to a very short result. For output $i$, with $y_i = 1$ for the correct class and 0 otherwise:

$ delta_i = p_i - y_i $

To see it, write $E = -log p_c = -z_c + log sum_j e^(z_j)$. The derivative of the first term with respect to $z_i$ is $-1$ when $i = c$, and the derivative of the second is $e^(z_i) \/ sum_j e^(z_j) = p_i$.

== Step 2: the hidden layers

A hidden neuron influences the loss through every neuron of the next layer. Its error is the sum of their errors, weighted by the connections, times the slope of its own activation:

$ delta_j = f'(z_j) sum_k w_(k j) delta_k^"next" $

#snippet("mlp/Network.zig", "fn propagateDeltas")

== Step 3: the gradients

A weight multiplies its input $x$, so $partial E \/ partial w = delta x$. A bias is added directly, so $partial E \/ partial b = delta$. The results are *added* to the array, because a batch contains several patients.

#snippet("mlp/Network.zig", "pub fn backward")

== Proof that it is correct

A derivative can also be measured. Move one parameter by $h = 10^(-5)$ in both directions and look at the loss: $(E(w + h) - E(w - h)) \/ 2h$. This is too slow for training, but perfect as a test. `make test` compares it with backpropagation for every parameter of a 30-6-5-2 network and for the three activations. They agree within $10^(-7)$.

#pagebreak()
= Gradient descent

The gradient points in the direction where the loss grows fastest. Gradient descent takes a small step the other way:

$ w <- w - eta dot (partial E) / (partial w) $

The learning rate $eta$ (`--learning_rate`, 0.0314 by default) sets the size of the step. If it is too small, learning takes very long. If it is too large, the step jumps over the minimum and the loss oscillates.

#snippet("mlp/Trainer.zig", "pub fn descend")

== Mini-batches

The gradient could be averaged over all the training patients before each step. That is precise, but it gives one update per pass. It could also use one patient at a time, which gives many updates that are very noisy. A mini-batch is the compromise: with 8 patients per batch, each epoch makes 57 updates. The last batch has only 7 patients (455 = 56 × 8 + 7), and the code divides by the real size of each batch.

== One epoch

#snippet("mlp/Trainer.zig", "pub fn runEpoch")

The order is shuffled at each epoch so that the batches are never the same. Training and validation metrics are both computed *after* the updates, with the same weights. The two curves can therefore be compared directly.


#pagebreak()
= Better optimizers

Plain gradient descent uses the same step size for every weight and forgets the past. The three other rules fix one or both of these limits. Below, $g$ is the gradient of one parameter.

#table(columns: (auto, 1.35fr, 1.3fr),
  [`--optimizer`], [Update], [Idea],
  [sgd (default)], [$w <- w - eta g$], [follow the slope],
  [nesterov], [$v <- 0.9 v - eta g$ \ $w <- w + 0.9 v - eta g$], [keep some speed from previous steps, and look one step ahead],
  [rmsprop], [$s <- 0.9 s + 0.1 g^2$ \ $w <- w - eta g \/ (sqrt(s) + epsilon)$], [divide by the usual size of the gradient, so each weight gets its own step],
  [adam], [$m <- 0.9 m + 0.1 g$, #h(4pt) $s <- 0.999 s + 0.001 g^2$ \ $w <- w - eta hat(m) \/ (sqrt(hat(s)) + epsilon)$], [combine both ideas, with a correction for the first steps],
)

In Adam, $m$ and $s$ start at 0 and are therefore too small at the beginning. Dividing them by $1 - 0.9^t$ and $1 - 0.999^t$ at step $t$ corrects this: $hat(m)$ and $hat(s)$ are the corrected values. The term $epsilon = 10^(-8)$ prevents a division by 0.

#snippet("mlp/Optimizer.zig", "fn updateAdam")

A unit test applies two steps of each rule to a single parameter and compares the result with a value computed by hand.

#screen("race", [Optimizers scene. All four start from the same weights and see the same batches. The three advanced rules reach a very low training loss within 50 epochs, then their validation loss rises: they learn the training set by heart.], width: 62%)

#pagebreak()
= Stopping in time, and saving the work

== Overfitting and early stopping

When training lasts too long, the network starts to memorize the training patients. The training loss keeps falling, but the validation loss rises. The best model is the one at the bottom of the validation curve.

With `--patience N`, `train` keeps a copy of the best weights. If the validation loss has not improved for N epochs, it stops and puts the best weights back. With Adam and a patience of 10, training stops at epoch 15 and restores epoch 5. The value 0, which is the default, turns early stopping off.

The gain is large for fast optimizers. Over 30 splits, Adam has a mean loss of 0.144 after 84 epochs and 0.044 with early stopping. This second number is slightly optimistic, because the validation set is used both to choose the epoch and to measure the result.

== The model file

Models are saved in ZON, the text format of the Zig standard library. The file can be opened and read:

```zig
.{
    .topology = .{ 30, 24, 24, 2 },
    .activation = .sigmoid,
    .scaler = .{ .means = .{ ... }, .deviations = .{ ... } },
    .parameters = .{ ... },
}
```

It contains everything a prediction needs: the topology, the activation, the scaling values and the weights. When a model is loaded, `Model.isValid` checks that the sizes agree and that every number is finite. A damaged file gives an error message and not a wrong diagnosis. Decimal text loses nothing: a value that is saved and loaded again is identical to the last bit.

== The history file

Every epoch produces a `Record`: the loss, the four metrics and the confusion counts, for both sets. The full list is saved in `history.zon`. The window that opens after training and the `compare` command draw their curves from these records.

#screen("compare", [The compare command with four histories. Solid lines are training, dashed lines are validation. The M key changes the metric on the right.], width: 78%)

#pagebreak()
= The visualizer, the quality checks and the limits

== Four scenes

#table(columns: (auto, 1fr),
  [Scene], [What it shows],
  [1 data], [histogram and scatter plot of any feature, coloured by diagnosis, with the scaling values],
  [2 network], [one patient going through the network step by step: feedforward, loss, backpropagation, update],
  [3 training], [live curves, every validation patient placed by its predicted probability, confusion matrices],
  [4 optimizers], [the four optimizers training at the same time from the same start],
)

Each scene is a struct with a `drawFrame` function that reads the input and draws. The window code calls it 60 times per second. A training scene runs one real epoch per frame. The colours are the same everywhere: blue for benign and orange for malignant. Training curves are solid and validation curves are dashed.

== How it was checked

- *Unit tests* (`make test`): 9 tests, including the gradient check, the optimizer formulas, softmax stability, the scaler, the parser and the metrics.
- *Independent implementation*: the same training was written in Python with numpy, starting from the same weights and batches. After 84 epochs, the largest difference between the two sets of parameters was $8 times 10^(-14)$, over the 4 optimizers and the 3 activations.
- *Bad input*: missing files, malformed rows, impossible options and damaged models all end with a message and exit code 1.

== Results over 30 splits

#table(columns: (auto, 1fr, 1fr, 1fr, 1fr),
  [Options], [Mean loss], [Median loss], [Worst loss], [Mean accuracy],
  [default (sgd, 84 epochs)], [0.062], [0.054], [0.160], [98.0 %],
  [`--layer 24 24 24`], [0.063], [0.055], [0.167], [98.3 %],
  [`--activation relu`], [0.085], [0.063], [0.291], [97.8 %],
  [`--patience 10`], [0.059], [0.054], [0.144], [98.2 %],
  [`--optimizer nesterov --patience 10`], [0.050], [0.042], [0.143], [98.5 %],
  [`--optimizer adam --patience 10`], [0.044], [0.036], [0.169], [98.8 %],
  [`--optimizer rmsprop --patience 10`], [0.041], [0.034], [0.223], [98.9 %],
)

Validation binary cross-entropy for split seeds 1 to 30, training seed 42. The default split seed is 1 because its loss, 0.053, is close to the median: it is a typical split and not the best one.

== Limits

- With 114 validation patients, one more mistake costs 0.9 points of accuracy. Differences smaller than that mean nothing on a single split.
- There is no third test set. Rows that use `--patience` are slightly optimistic for that reason.
- The number of inputs (30) and of classes (2) is fixed, because the program is written for this dataset.
- The program was built and tested on macOS and on Debian Linux, both on ARM processors. x86 was not tested.
