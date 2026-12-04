#   _,-=._                /|_/|
#   `-.}   `'=._,.-=-._.-{  0 0.__,
#       `._.__,-,           __,.-'
# Andrew Fox     `mm-'`m'm"'

"""
Error graphs for the XOR runs.

Usage:
    python -m tasks.xor_error_plots
"""

import matplotlib.pyplot as plt


def load(run_id):
    """Error for each epoch of a run."""
    return [float(line) for line in open(f"results/xor/{run_id}/{run_id}_error.txt")]


def epochs(errors):
    return range(1, len(errors) + 1)


# With and without bias (colour = learning rate, dashed = bias)
plt.figure(figsize=(9, 5))
plt.plot(epochs(load("X-01")), load("X-01"), color="tab:blue", label="X-01: lr 0.1, no bias")
plt.plot(epochs(load("X-03")), load("X-03"), color="tab:blue", linestyle="--", label="X-03: lr 0.1, bias")
plt.plot(epochs(load("X-02")), load("X-02"), color="tab:orange", label="X-02: lr 0.5, no bias")
plt.plot(epochs(load("X-04")), load("X-04"), color="tab:orange", linestyle="--", label="X-04: lr 0.5, bias")
plt.xlabel("Epoch")
plt.ylabel("Error")
plt.ylim(bottom=0)
plt.title("XOR: with and without bias")
plt.legend()
plt.tight_layout()
plt.savefig("results/xor/xor_bias.png", dpi=150)

# Sigmoid vs tanh vs ReLU hidden units
plt.figure(figsize=(9, 5))
plt.plot(epochs(load("X-04")), load("X-04"), label="X-04: sigmoid")
plt.plot(epochs(load("X-05")), load("X-05"), label="X-05: tanh")
plt.plot(epochs(load("X-06")), load("X-06"), label="X-06: ReLU")
plt.xlabel("Epoch")
plt.ylabel("Error")
plt.ylim(bottom=0)
plt.title("XOR: hidden activation functions")
plt.legend()
plt.tight_layout()
plt.savefig("results/xor/xor_activations.png", dpi=150)

print("Saved results/xor/xor_bias.png and results/xor/xor_activations.png")
