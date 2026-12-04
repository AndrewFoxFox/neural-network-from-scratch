#   _,-=._                /|_/|
#   `-.}   `'=._,.-=-._.-{  0 0.__,
#       `._.__,-,           __,.-'
# Andrew Fox     `mm-'`m'm"'

"""
Train and evaluate an MLP on UCI letter recognition.

Usage:
    python -m tasks.letters L-01
"""

import json
import os
import sys

import numpy as np

from src.data import letters_data
from src.mlp import MLP
from src.train import train

run_id = sys.argv[1].upper()
config = json.load(open(f"configs/letters/{run_id}.json"))

if config["seed"] is not None:
    np.random.seed(config["seed"])

results = f"results/letters/{run_id}"
os.makedirs(results, exist_ok=True)

letters, attributes = letters_data()

inputs = attributes / 15 # attributes are 0-15, scaled to 0-1
targets = np.zeros((len(letters), 26))
for i in range(len(letters)):
    targets[i][ord(letters[i]) - ord("A")] = 1 # 1 for the correct letter, 0 for the other 25

# First 4/5 for training, last 1/5 for testing
split_index = int(0.8 * len(letters))
train_inputs, train_targets = inputs[:split_index], targets[:split_index]
test_inputs, test_targets = inputs[split_index:], targets[split_index:]

mlp = MLP(16, config["NH"], 26,
          config["hidden_activation"], config["output_activation"], config.get("bias", False), config["init_range"])
mlp.randomise()

train(mlp, train_inputs, train_targets,
       config["learning_rate"], config["epochs"],
       config["update_every"], f"{results}/{run_id}_error.txt")

lines = []

# Accuracy: the predicted letter is the output with the highest value
def accuracy(inputs, targets):
    correct = 0
    for i in range(len(inputs)):
        if np.argmax(mlp.forward(inputs[i])) == np.argmax(targets[i]):
            correct += 1
    return correct / len(inputs)

lines.append(f"Training accuracy: {accuracy(train_inputs, train_targets):.4f}")
lines.append(f"Test accuracy: {accuracy(test_inputs, test_targets):.4f}")

# Test accuracy for each letter
lines.append("Test accuracy per letter:")
for k in range(26):
    rows = [i for i in range(len(test_inputs)) if np.argmax(test_targets[i]) == k]
    correct = sum(1 for i in rows if np.argmax(mlp.forward(test_inputs[i])) == k)
    lines.append(f"{chr(ord('A') + k)}: {correct}/{len(rows)} = {correct / len(rows):.4f}")

# Show the results and save them next to the error log
print("\n".join(lines))
with open(f"{results}/{run_id}_results.txt", "w") as f:
    f.write("\n".join(lines) + "\n")
