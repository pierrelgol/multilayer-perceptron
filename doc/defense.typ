#import "style.typ": *
#show: document-style.with(title: "How to defend the multilayer perceptron")

#banner("Defense guide", "One section per feature: what to run, what appears, what to say")

= Prepare and plan

Each section has the same parts: *Show* is the command to run, *Expect* is what appears, *Say* is a short explanation you can put in your own words, and the orange headings are questions an evaluator may ask next. The outputs come from this version with its default seeds, so you should see the same numbers.

== Ten minutes before

```sh
make && make test                    # 9/9 tests passed
./mlp split && ./mlp train           # a window with two graphs opens, ESC closes it
./mlp visualize                      # try the keys 1 to 4, SPACE and R once
rm -f data_*.csv model.zon history.zon adam.zon
```

Check that the repository is pushed: `git status` must be clean, and a fresh clone must build. Do this on the machine used for the defense, because the first build downloads raylib.

== The order of the demonstration

#table(columns: (auto, 1fr, auto, auto),
  [Step], [Subject requirement], [Section], [Time],
  [1], [Makefile, no machine learning library, no needless relink], [2], [2 min],
  [2], [Program that splits the dataset, data understanding, preprocessing], [3], [4 min],
  [3], [At least two hidden layers by default, modular network], [4], [3 min],
  [4], [Feedforward and softmax], [5], [5 min],
  [5], [Backpropagation], [6], [6 min],
  [6], [Gradient descent, metrics at each epoch, two learning curves], [7], [5 min],
  [7], [Saved model, prediction program, binary cross-entropy], [8], [4 min],
  [8], [Bonus: optimizers, several curves on one graph, history], [9], [5 min],
  [9], [Bonus: early stopping and multiple metrics], [10], [4 min],
)

The subject says that a non-negligible part of the grade depends on how clearly you explain feedforward, backpropagation and gradient descent. Spend your preparation time on sections 5, 6 and 7.

== The thirty-second introduction

#say["This program reads 30 measurements of a tumour and gives the probability that it is malignant. I wrote the network, backpropagation and the optimizers from scratch in Zig. The only library is raylib, and it only draws. I will split the data, train a model, evaluate it on patients it has never seen, and then open the network to show each step of the computation."]

== If something goes wrong

- *No window opens*: add `--headless` to `train`. The model and the history are saved before the window opens. `compare` and `visualize` need a display.
- *A file is missing*: run `./mlp split` and `./mlp train --headless` again. It takes less than a second.
- *Different numbers*: a seed or an option changed. Run `./mlp split` and `./mlp train` without options to come back to the default.

#pagebreak()
= Build and rules

#show-it[
```sh
make
make                                 # second time
touch src/mlp/Network.zig && make    # only now is it rebuilt
cat build.zig.zon                    # the only dependency
```
]

#expect[The first call compiles. The second prints `Nothing to be done for 'all'`. After the `touch`, one build runs again. The file `build.zig.zon` lists one dependency, raylib.]

#say["The executable depends on every source file, so make rebuilds it only when one of them changed. If Zig 0.17.1 is not installed, the Makefile downloads it. Zig then downloads raylib and checks its hash. On Linux, the X11 and OpenGL headers must already be on the machine, because installing them needs administrator rights. The rules are all, clean, fclean, re and test."]

== Prove that nothing is hidden

#show-it[
```sh
grep -rl '@import("raylib")' src     # only files in src/ui, and the visualize command
ls src/mlp                           # the whole learning code
```
]

#say["The learning code is in `src/mlp`. It uses no external library. There is not even a matrix library: a layer is two nested loops."]

== Seeds

#show-it[
```sh
./mlp split && md5 -q data_train.csv
./mlp split && md5 -q data_train.csv            # same hash
./mlp split --seed 7 && md5 -q data_train.csv   # different
./mlp split                                     # back to the default
```
On Linux, replace `md5 -q` with `md5sum`.
]

#say["Randomness is used in three places: the split, the starting weights and the order of the batches. Each comes from a seeded generator, so I can repeat any result."]

#ask("Why Zig?", ["The subject allows any language. Zig has no hidden allocation or hidden control flow, so all the work is visible in the source. In the build used here, the safety checks stay on: an index out of range stops the program and does not corrupt memory."])

#ask("Why is there one executable and not three?", ["The subject allows a single program with an option to switch between the phases. Here the option is the first argument. `./mlp --help` lists the commands and every option with its default."])

#ask("What happens with bad input?", [Run `./mlp train --layer 0`, `./mlp train --learning_rate abc` and `./mlp predict --model README.md`. Each prints one clear error and exits with code 1.])

#pagebreak()
= Dataset, split and preprocessing

#show-it[
```sh
head -2 doc/multilayer_perceptron.csv
./mlp split
wc -l data_*.csv
./mlp visualize                      # key 1
```
]

#expect[`data_train.csv: 455 samples` and `data_valid.csv: 114 samples`. The total is 569, the size of the original file. In the window, move through the features with the up and down keys. A left click chooses the x feature, a right click chooses y.]

#screen("data", [Data scene. The long bars on the left are the features that separate the classes best.], width: 64%)

#say["Each row is a patient: an identifier, the diagnosis, and 30 measurements. There are 357 benign and 212 malignant cases. I looked at the data before I chose a model. Some features, such as the worst concave points, separate the two classes well, but none is enough alone. Others, such as the texture error, tell almost nothing."]

#say["The features have very different sizes: an area is around 650 and a smoothness around 0.1. I standardize them, so each one has mean 0 and deviation 1. Without this, the largest numbers would dominate the weighted sums and saturate the sigmoid." _Code:_ `Scaler.fit` _and_ `Scaler.apply` _in_ `src/mlp/Scaler.zig`_._]

#ask("Why compute the mean on the training set only?", ["The validation set plays the role of future patients. If their values changed the scaling, the model would have seen part of the exam. The mean and deviation are saved in the model, and the prediction applies the same ones."])

#ask("Why split at all?", ["A network can learn its training data by heart. Only data it has never seen shows whether it really learned something."])

#ask("Is the identifier used?", ["No. It is kept only to print the predictions."])

#pagebreak()
= A modular network

#show-it[
```sh
./mlp train --headless
head -7 model.zon                    # topology 30, 24, 24, 2
./mlp train --headless --layer 24 24 24 --epochs 84 \
  --loss categoricalCrossentropy --batch_size 8 --learning_rate 0.0314
head -8 model.zon                    # topology 30, 24, 24, 24, 2
./mlp train --headless --layer 16 --activation relu
```
]

#expect[By default, two hidden layers of 24 neurons. The second command is the example of the subject, and it ends with `val_loss: 0.0565 - val_acc: 0.9825`. The model file shows the new topology each time.]

#say["The topology is a list of sizes. The input is always 30 and the output is always 2. Between them, `--layer` accepts any number of hidden layers of any size up to 1024. Nothing else in the code changes, because each layer is built from two consecutive sizes of that list."]

#snippet("mlp/Network.zig", "pub fn countParameters")

#say["This function counts the parameters. Each neuron has one weight per input plus one bias, so the default network has 31 × 24 + 25 × 24 + 25 × 2 = 1 394 parameters. They all live in a single array, and a layer is a view into it."]

== Options you can change live

#table(columns: (auto, auto, 1fr),
  [Option], [Default], [Values],
  [`--layer`], [24 24], [one or more sizes, 1 to 1024],
  [`--activation`], [sigmoid], [sigmoid, tanh, relu],
  [`--initializer`], [heUniform], [heUniform, xavierUniform],
  [`--optimizer`], [sgd], [sgd, nesterov, rmsprop, adam],
  [`--learning_rate`], [0.0314], [above 0, at most 1],
  [`--batch_size`, `--epochs`, `--seed`], [8, 84, 42], [whole numbers],
  [`--patience`], [0], [0 turns early stopping off],
)

#ask("Why two outputs and not one?", ["Softmax gives one probability per class and the two add up to 1. With two classes, one sigmoid output would be equivalent. Softmax is what the subject asks for, and it also works with more classes."])

#ask("Why random starting weights?", ["If all the weights were equal, all the neurons of a layer would compute the same thing and receive the same correction. They would never become different. The range of the random values depends on the number of inputs, so that the signal keeps a reasonable size through the layers."])

#ask("Why accept --loss if there is only one choice?", ["So that the command given in the subject runs as it is written."])

#pagebreak()
= Feedforward and softmax

#show-it[
```sh
./mlp visualize                      # key 2
```
The first step is on the screen: the first hidden layer. Press SPACE for the second hidden layer, then again for the output. Move the mouse over a neuron to see its calculation on the right.]

#screen("net_forward", [First step of feedforward. The ring marks the selected neuron, and its numbers are on the right.], width: 66%)

#say["Feedforward turns the measurements into a prediction. Each neuron multiplies its inputs by its weights, adds its bias, and applies the activation function. The outputs of one layer are the inputs of the next. For this neuron, you can see the first products, the weighted sum z and the output a. Nothing is learned here: the weights only get read."]

#say["The last layer produces two scores. Softmax takes the exponential of each and divides by the total, so I get two positive numbers whose sum is 1. I can read them as probabilities."]

_Code to open:_ `forward`, `computeWeightedSums` and `softmax` in `src/mlp/Network.zig`.

#snippet("mlp/Network.zig", "fn computeWeightedSums")

#ask("What is the activation function for?", ["Without it, two layers in a row would be equivalent to a single one, because a linear function of a linear function is linear. The network could only draw a straight boundary. The activation bends it."])

#ask("What is the bias for?", ["It moves the threshold of the neuron. Without it, a neuron whose inputs are all 0 would always have a weighted sum of 0."])

#ask("Why does softmax subtract the maximum?", ["To avoid an overflow. The exponential of 1000 is infinite for the computer. Subtracting the same number from all the scores does not change the result, and the largest exponential becomes 1."])

#pagebreak()
= Backpropagation

#show-it[In the same scene, continue with SPACE. The loss appears first, then the errors of the output layer, then the errors of each hidden layer, from right to left. The lines now show gradients and not weights.]

#screen("net_back", [Backpropagation reaches the second hidden layer. The error δ of the selected neuron is on the right.], width: 62%)

#say["Now I compare the prediction with the truth. The loss is minus the logarithm of the probability given to the correct class. It is 0 for a perfect answer and very large for a confident mistake."]

#say["Backpropagation answers one question: if I change this weight a little, how much does the loss change? At the output, the error is the prediction minus the truth. Each hidden neuron then receives the errors of the next layer through the same weights, multiplied by the slope of its activation. This is the chain rule. The gradient of a weight is the error of its neuron times its input."]

#align(center)[$delta^"output" = p - y #h(2em) delta_j = f'(z_j) sum_k w_(k j) delta_k^"next" #h(2em) (partial E) / (partial w) = delta x #h(2em) (partial E) / (partial b) = delta$]

_Code to open:_ `backward`, `propagateDeltas` and `accumulateGradients` in `src/mlp/Network.zig`.

== The proof

#show-it[`make test`, then open the test `"backpropagation matches numerical gradients"` near the end of `Network.zig`.]

#say["I do not ask you to trust my formulas. This test moves each parameter a little in both directions and measures how the loss really changes. The result agrees with backpropagation within $10^(-7)$, for every parameter and for the three activations."]

#ask("Why go backward?", ["The error of a layer depends on the errors of the next one. From the output, each error is computed once and then reused. One backward pass gives all 1 394 derivatives. Measuring them one by one would need two predictions per parameter."])

#ask("Where does p - y come from?", ["From the derivative of the cross-entropy combined with softmax. With $E = -z_c + log sum_j e^(z_j)$, the derivative with respect to $z_i$ is $p_i$, minus 1 if $i$ is the correct class."])

#ask("Why is the derivative of the sigmoid written a(1 - a)?", ["Because $sigma' = sigma (1 - sigma)$, and the output a is already stored. No exponential has to be computed again."])

#pagebreak()
= Gradient descent and training

#show-it[
In the network scene, press SPACE until the title is "4. gradient descent". Then run a full training:
```sh
./mlp train
```
]

#expect[
In the scene, the loss of the patient goes down after one step. In the terminal, one line per epoch:
```
x_train shape : (455, 30)
x_valid shape : (114, 30)
epoch 01/84 - loss: 0.5156 - acc: 0.8505 - f1: 0.7718 - val_loss: 0.4902 - ...
epoch 84/84 - loss: 0.0541 - acc: 0.9868 - f1: 0.9824 - val_loss: 0.0526 - ...
> saving model 'model.zon' and history 'history.zon' to disk...
```
A window then opens with the two learning curves. The M key changes the metric on the right.]

#screen("curves", [The two graphs displayed at the end of the training phase.], width: 60%)

#say["The gradient says in which direction the loss grows. I move every weight a small step in the opposite direction. The learning rate is the size of that step. I do this for a batch of 8 patients at a time, with the average of their gradients. When all the patients have been seen once, that is an epoch, and I shuffle them before the next one."]

#say["Both curves fall together. This means that what the network learns on the training patients is also true for the others. If the validation loss went up while the training loss kept falling, that would be overfitting."]

_Code to open:_ `descend` and `runEpoch` in `src/mlp/Trainer.zig`, then `updateSgd` in `src/mlp/Optimizer.zig`.

#ask("What if the learning rate is wrong?", [Try `--learning_rate 0.0001`: after 84 epochs the validation loss is still 0.58. A large value makes the curve jump. Key 3 of the visualizer shows the same thing live: start it with `./mlp visualize --learning_rate 1`.])

#ask("Why batches and not all the patients at once?", ["With batches of 8, one epoch gives 57 corrections. With the full set it gives only one, for almost the same amount of computation. The noise of small batches is acceptable."])

#ask("Why can the validation loss be lower than the training loss?", ["The validation set is small and may contain easier patients. With another split seed the order can change."])

#pagebreak()
= Saved model and prediction

#show-it[
```sh
./mlp train --headless
head -9 model.zon
./mlp predict
./mlp predict | grep wrong
```
]

#expect[
One line per patient, then the evaluation:
```
...
    925622  actual: malignant  predicted: malignant  p(malignant): 0.9995

binary cross-entropy: 0.0526
accuracy:  0.9825
precision: 0.9750
recall:    0.9750
f1 score:  0.9750
```
The last command shows the two mistakes: patient 881094802, a missed cancer with probability 0.0901, and patient 905557, a false alarm with probability 0.5901.]

#say["The model file is text. It contains the topology, the activation, the scaling values and all the weights. The prediction program does not know the training options. It rebuilds the network from this file, scales the new data with the saved values, and runs feedforward only."]

#say["The evaluation uses the formula of the subject. For each patient I take the logarithm of the probability given to the true answer, then the average, with a minus sign." _Compare the code with the formula:_]

#snippet("mlp/Metrics.zig", "pub fn binaryCrossEntropy")

#ask("The training uses another loss. Is that a problem?", ["No. With two classes and softmax, the categorical and the binary formulas give the same number, because the two probabilities add up to 1. The last val_loss of the training is 0.0526, exactly what predict prints. A unit test checks it too."])

#ask("Why clamp the probability?", ["The logarithm of 0 is minus infinity. One absolute mistake would make the average infinite. The clamp limits it to about 34.5."])

#ask("Can you use my own split of the data?", [Yes: `./mlp train --train A.csv --valid B.csv`, then `./mlp predict --dataset B.csv`. Any file with the same 32 columns works.])

#ask("Is 0.0526 a lucky result?", ["I trained on 30 different splits. The median is 0.054 and the mean is 0.062, so this split is typical. The worst is 0.160. With 114 patients, one very confident mistake is enough to raise the average."])


#pagebreak()
= Bonus: optimizers, comparison and history

#show-it[
```sh
./mlp visualize                      # key 4, then SPACE
for name in sgd nesterov rmsprop adam; do
  ./mlp train --headless --optimizer $name --history $name.zon | tail -2
done
./mlp compare --history sgd.zon nesterov.zon rmsprop.zon adam.zon
```
]

#screen("race", [The four optimizers after 200 epochs, with the same starting weights, the same batches and the same learning rate.], width: 52%)

#say["The four networks start from the same weights and see the same batches. Only the update rule changes. Plain gradient descent goes down slowly and smoothly. The three others reach a very low training loss in a few epochs."]

#table(columns: (auto, 1fr),
  [Optimizer], [In one sentence],
  [nesterov], [keeps speed from the previous steps, like a heavy ball, and looks one step ahead],
  [rmsprop], [divides each step by the usual size of that gradient, so every weight gets its own pace],
  [adam], [does both, and corrects its two averages during the first steps because they start at 0],
)

_Code to open:_ `src/mlp/Optimizer.zig`. Each rule is one short function, and all four receive the same flat arrays.

== Several curves on one graph

#say["Each training saves its history. `compare` loads up to eight of them and draws them on the same axes, one colour per model, with a solid line for training and a dashed line for validation. The mouse shows the exact values at an epoch."]

== History of the metrics

#show-it[`head -30 history.zon`]

#say["For each epoch I keep the loss, the accuracy, the precision, the recall, the F1 score and the confusion counts, for the two sets. The graphs are drawn from this file, so I can compare models without training them again."]

#ask("So Adam is the best?", ["It is the fastest here, not automatically the best. Without early stopping, its mean validation loss over 30 splits is 0.144, against 0.062 for plain gradient descent, because it overfits sooner. With early stopping it falls to 0.044. The two bonuses work together."])

#ask("Why is the RMSprop curve so irregular?", ["This learning rate is high for it. With `--learning_rate 0.001` the curve is much smoother."])

#pagebreak()
= Bonus: early stopping, metrics, and hard questions

== Early stopping

#show-it[
```sh
./mlp train --optimizer adam --patience 10 --history adam.zon
./mlp predict
```
]

#expect[
```
early stopping: no better val_loss for 10 epochs
restoring epoch 5 - val_loss: 0.0572
```
`predict` then prints a binary cross-entropy of 0.0572, which proves that the weights of epoch 5 were restored.]

#say["When the validation loss has not improved for 10 epochs, more training only makes the network memorize. I stop and put back the best weights. On the graph, the training curve still falls while the validation curve rises." _Code:_ `fit` _in_ `src/commands/train.zig`_. The training scene (key 3) marks the best epoch with a vertical line._]

== Multiple metrics

#show-it[Key 3 in the visualizer, then SPACE. Each point is a validation patient, and it moves toward its side as the network learns. The two confusion matrices are at the bottom right.]

#say["Accuracy hides the type of mistake. Precision tells how reliable a malignant answer is. Recall tells how many cancers are found. In medicine I would watch recall first, because a missed cancer costs more than a second exam."]

== Hard questions

#ask("You choose the best epoch with the validation set, then you measure on it. Is that fair?", ["The result is slightly optimistic, yes. A strict method needs a third set, used only once at the end. The subject asks for two parts, so I report the default result without early stopping as the main number."])

#ask("How would you detect more cancers?", ["Lower the threshold. The class is chosen at 0.5. With a threshold of 0.05, the missed patient at 0.0901 would be found, at the price of 10 false alarms and not 1."])

#ask("What would you change for ten classes?", ["The enum of the classes, the parsing of the label and the metrics, which assume two classes. Softmax, the loss and backpropagation stay as they are."])

== Small changes you may be asked to make

#table(columns: (1fr, 1.7fr),
  [Request], [Where],
  [Add an activation], [one enum value and one line in `apply` and in `derivative`, `Network.zig`, plus its formula in `NetworkScene.zig`, which the compiler asks for; the gradient test covers it automatically],
  [Change the default topology], [`Trainer.Options.default.layer`],
  [Print another metric at each epoch], [`writeMetrics` in `commands/train.zig`],
  [Change the momentum], [`momentum_decay` in `Optimizer.zig`],
)

