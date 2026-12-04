# Neural network from scratch

A multi-layer perceptron (MLP) written from scratch in Python. All the maths (forward pass, backpropagation and weight updates) is done with NumPy, with no neural network or machine learning library.

I tested it on three problems:

| Problem | What the network learns | Best result |
|---|---|---|
| XOR | The 4 XOR examples | All 4 correct, error 0.003 |
| Sin | sin(x1 - x2 + x3 - x4) from 4 random inputs in [-1, 1] | Test mean squared error 0.0000013 |
| Letter recognition | Which of 26 letters an image is, from 16 measurements of it ([UCI dataset](https://archive.ics.uci.edu/dataset/59/letter+recognition)) | 94.8% test accuracy (average over 3 seeds) |

## Features

- One hidden layer, with any number of inputs, hidden units and outputs
- Activation functions: sigmoid, tanh, ReLU, linear and softmax
- Relative entropy error for softmax outputs, squared error for the others
- Bias that can be turned on or off
- Online, mini-batch or batch learning (`update_every`)
- Every run is set by its own JSON config file, and its results are saved in its own folder, so any run can be repeated exactly

## Results

**Letter recognition: accuracy against the number of hidden units.** A softmax output beat a sigmoid output at every size. The gap between training and test accuracy grows at 80 hidden units, which is where overfitting starts.

![Letters accuracy against hidden units](results/letters/letters_hidden_units.png)

**Letter recognition: test accuracy for each letter.** With a sigmoid output, H stayed at about 23% whatever the size of the network. With softmax it climbed to 79%.

![Accuracy for each letter](results/letters/letters_per_letter.png)

**Sin: error against the number of hidden units** (log scale). 3 to 5 hidden units learned it best, 1 was too few.

![Sin error against hidden units](results/sin/sin_hidden_units.png)

## What I learned

- The learning rate has to suit the network. Anything that makes the steps bigger (a softmax output, more hidden units or ReLU) needed a smaller learning rate.
- The right number of hidden units depends on the problem: 3 to 5 for sin, but letters kept improving up to 80.
- The output function and the error function go together. Sigmoid with squared error got stuck on some letters, while softmax with relative entropy didn't.
- Online learning was a lot faster than batch learning.

## How it's organised

    src/        the MLP class, activation functions, training loop and data
    tasks/      one script for each problem, plus the scripts that draw the graphs
    configs/    one JSON file per run (config_guide.txt explains every setting)
    results/    the error for every epoch, the final results and the graphs for each run

Run IDs start with X for XOR, S for sin and L for letters, like `X-04`, `S-05` or `L-09`.

## Setup

    pip install -r requirements.txt

For letter recognition, download `letter-recognition.data` from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/59/letter+recognition) and save it in `data/`.

## Running it

From this folder, give the run ID of a config file:

    python -m tasks.xor X-04
    python -m tasks.sin S-05
    python -m tasks.letters L-09

To redraw the graphs:

    python -m tasks.xor_error_plots
    python -m tasks.sin_error_plots
    python -m tasks.letters_plots
