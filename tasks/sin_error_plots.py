#   _,-=._                /|_/|
#   `-.}   `'=._,.-=-._.-{  0 0.__,
#       `._.__,-,           __,.-'
# Andrew Fox     `mm-'`m'm"'

"""
Error graphs for the sin runs.

Usage:
    python -m tasks.sin_error_plots
"""

import matplotlib.pyplot as plt


def load(run_id):
    """Error for each epoch of a run."""
    return [float(line) for line in open(f"results/sin/{run_id}/{run_id}_error.txt")]


def epochs(errors):
    return range(1, len(errors) + 1)


# How often the weights are updated
plt.figure(figsize=(9, 5))
plt.plot(epochs(load("S-01")), load("S-01"), label="S-01: update every 1 (online)")
plt.plot(epochs(load("S-02")), load("S-02"), label="S-02: update every 10")
plt.plot(epochs(load("S-03")), load("S-03"), label="S-03: update every 40")
plt.plot(epochs(load("S-04")), load("S-04"), label="S-04: update every 400 (batch)")
plt.xlabel("Epoch")
plt.ylabel("Error (log scale)")
plt.yscale("log")
plt.title("sin: how often the weights are updated")
plt.legend()
plt.tight_layout()
plt.savefig("results/sin/sin_update_every.png", dpi=150)

# Number of hidden units (all lr 0.1)
plt.figure(figsize=(9, 5))
plt.plot(epochs(load("S-09")), load("S-09"), label="S-09: 1 hidden unit")
plt.plot(epochs(load("S-05")), load("S-05"), label="S-05: 3 hidden units")
plt.plot(epochs(load("S-11")), load("S-11"), label="S-11: 5 hidden units")
plt.plot(epochs(load("S-01")), load("S-01"), label="S-01: 10 hidden units")
plt.plot(epochs(load("S-06")), load("S-06"), label="S-06: 40 hidden units")
plt.xlabel("Epoch")
plt.ylabel("Error (log scale)")
plt.yscale("log")
plt.title("sin: number of hidden units")
plt.legend()
plt.tight_layout()
plt.savefig("results/sin/sin_hidden_units.png", dpi=150)

# Learning rate (colour = hidden units, dashed = lr 0.01)
plt.figure(figsize=(9, 5))
plt.plot(epochs(load("S-01")), load("S-01"), color="tab:blue", label="S-01: 10 hidden, lr 0.1")
plt.plot(epochs(load("S-08")), load("S-08"), color="tab:blue", linestyle="--", label="S-08: 10 hidden, lr 0.01")
plt.plot(epochs(load("S-06")), load("S-06"), color="tab:orange", label="S-06: 40 hidden, lr 0.1")
plt.plot(epochs(load("S-10")), load("S-10"), color="tab:orange", linestyle="--", label="S-10: 40 hidden, lr 0.01")
plt.xlabel("Epoch")
plt.ylabel("Error (log scale)")
plt.yscale("log")
plt.title("sin: learning rate")
plt.legend()
plt.tight_layout()
plt.savefig("results/sin/sin_learning_rate.png", dpi=150)

# tanh vs ReLU hidden units
plt.figure(figsize=(9, 5))
plt.plot(epochs(load("S-01")), load("S-01"), label="S-01: tanh")
plt.plot(epochs(load("S-07")), load("S-07"), label="S-07: ReLU")
plt.xlabel("Epoch")
plt.ylabel("Error (log scale)")
plt.yscale("log")
plt.title("sin: hidden activation functions")
plt.legend()
plt.tight_layout()
plt.savefig("results/sin/sin_activations.png", dpi=150)

print("Saved 4 graphs in results/sin/")
