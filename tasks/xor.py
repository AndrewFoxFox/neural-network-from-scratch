#   _,-=._                /|_/|
#   `-.}   `'=._,.-=-._.-{  0 0.__,
#       `._.__,-,           __,.-'
# Andrew Fox     `mm-'`m'm"'

"""
Train and evaluate an MLP on the XOR function.

Usage:
    python -m tasks.xor X-01
"""

import json
import os
import sys

import numpy as np

from src.data import xor_data
from src.mlp import MLP
from src.train import train

run_id = sys.argv[1].upper()
config = json.load(open(f"configs/xor/{run_id}.json"))

if config["seed"] is not None:
    np.random.seed(config["seed"])

results = f"results/xor/{run_id}"
os.makedirs(results, exist_ok=True)

inputs, targets = xor_data()

mlp = MLP(2, config["NH"], 1,
          config["hidden_activation"], config["output_activation"], config.get("bias", False), config["init_range"])
mlp.randomise()

train(mlp, inputs, targets,
      config["learning_rate"], config["epochs"], config["update_every"],
      f"{results}/{run_id}_error.txt")

lines = []

# Evaluate on the test set
test_error = 0
for i in range(len(inputs)):
    output = mlp.forward(inputs[i])
    test_error += (output - targets[i]) ** 2
test_error /= len(inputs)
lines.append(f"Test Error: {test_error}")

# Print the results
for i in range(len(inputs)):
    output = mlp.forward(inputs[i])
    lines.append(f"Input: {inputs[i]}, Target: {targets[i]}, Output: {output}")
    lines.append(f"Predicted: {1 if output >= 0.5 else 0}, Correct: {1 if targets[i] >= 0.5 else 0}")

# Show the results and save them next to the error log
print("\n".join(lines))
with open(f"{results}/{run_id}_results.txt", "w") as f:
    f.write("\n".join(lines) + "\n")
