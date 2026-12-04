#   _,-=._                /|_/|
#   `-.}   `'=._,.-=-._.-{  0 0.__,
#       `._.__,-,           __,.-'
# Andrew Fox     `mm-'`m'm"'

"""
Train and evaluate an MLP on sin(x1 - x2 + x3 - x4).

Usage:
    python -m tasks.sin S-01
"""

import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

from src.data import sin_data
from src.mlp import MLP
from src.train import train

run_id = sys.argv[1].upper()
config = json.load(open(f"configs/sin/{run_id}.json"))

if config["seed"] is not None:
    np.random.seed(config["seed"])

results = f"results/sin/{run_id}"
os.makedirs(results, exist_ok=True)

train_x, train_t, test_x, test_t = sin_data()

mlp = MLP(4, config["NH"], 1,
          config["hidden_activation"], config["output_activation"], config.get("bias", False), config["init_range"])
mlp.randomise()

train(mlp, train_x, train_t,
      config["learning_rate"], config["epochs"], config["update_every"],
      f"{results}/{run_id}_error.txt")

lines = []

# Evaluate on the training set
train_error = 0
for i in range(len(train_x)):
    output = mlp.forward(train_x[i])
    train_error += (output - train_t[i]) ** 2
train_error /= len(train_x)
lines.append(f"Training Error: {train_error}")

# Evaluate on the test set
test_error = 0
for i in range(len(test_x)):
    output = mlp.forward(test_x[i])
    test_error += (output - test_t[i]) ** 2
test_error /= len(test_x)
lines.append(f"Test Error: {test_error}")

# Print the results
for i in range(len(test_x)):
    output = mlp.forward(test_x[i])
    lines.append(f"Input: {test_x[i]}, Target: {test_t[i]}, Output: {output}")
    lines.append(f"Difference: {output - test_t[i]}")

# Show the results and save them next to the error log
print("\n".join(lines))
with open(f"{results}/{run_id}_results.txt", "w") as f:
    f.write("\n".join(lines) + "\n")

# Graph the MLP output on the test set against the real sin curve
s = test_x[:, 0] - test_x[:, 1] + test_x[:, 2] - test_x[:, 3]
outputs = [mlp.forward(x)[0] for x in test_x]
curve = np.linspace(-4, 4, 200)

plt.plot(curve, np.sin(curve), label="sin")
plt.scatter(s, outputs, color="orange", label="MLP output")
plt.xlabel("x1 - x2 + x3 - x4")
plt.ylabel("Output")
plt.title(f"{run_id}: MLP output on the test set")
plt.legend()
plt.savefig(f"{results}/{run_id}_graph.png")
