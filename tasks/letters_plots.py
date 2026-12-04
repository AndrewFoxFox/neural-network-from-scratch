#   _,-=._                /|_/|
#   `-.}   `'=._,.-=-._.-{  0 0.__,
#       `._.__,-,           __,.-'
# Andrew Fox     `mm-'`m'm"'

"""
Graphs for the letters runs.

Usage:
    python -m tasks.letters_plots
"""

import matplotlib.pyplot as plt
import numpy as np


def load_error(run_id):
    """Error for each epoch of a run."""
    return [float(line) for line in open(f"results/letters/{run_id}/{run_id}_error.txt")]


def load_accuracy(run_id, name):
    """Read 'Training accuracy' or 'Test accuracy' from a run's results file, as a percentage."""
    for line in open(f"results/letters/{run_id}/{run_id}_results.txt"):
        if line.startswith(name + ":"):
            return float(line.split(":")[1]) * 100


def load_per_letter(run_id):
    """Test accuracy for each letter A-Z, as a percentage."""
    accuracy = []
    for line in open(f"results/letters/{run_id}/{run_id}_results.txt"):
        if len(line) > 2 and line[1] == ":" and line[0].isupper():
            accuracy.append(float(line.split("=")[1]) * 100)
    return accuracy


def epochs(errors):
    return range(1, len(errors) + 1)


# Output function and learning rate (10 hidden units)
plt.figure(figsize=(8, 5))
x = np.arange(2)
sigmoid = [load_accuracy("L-01", "Test accuracy"), load_accuracy("L-04", "Test accuracy")]
softmax = [load_accuracy("L-02", "Test accuracy"), load_accuracy("L-03", "Test accuracy")]
plt.bar(x - 0.2, sigmoid, width=0.4, label="sigmoid (L-01, L-04)")
plt.bar(x + 0.2, softmax, width=0.4, label="softmax (L-02, L-03)")
for i in range(2):
    # + 1e-9 so a value like 70.35 rounds up to 70.4, like in the report
    plt.text(x[i] - 0.2, sigmoid[i] + 0.5, f"{sigmoid[i] + 1e-9:.1f}", ha="center")
    plt.text(x[i] + 0.2, softmax[i] + 0.5, f"{softmax[i] + 1e-9:.1f}", ha="center")
plt.xticks(x, ["learning rate 0.1", "learning rate 0.01"])
plt.ylabel("Test accuracy (%)")
plt.ylim(50, 85)
plt.title("letters: output function and learning rate (10 hidden units)")
plt.legend()
plt.tight_layout()
plt.savefig("results/letters/letters_output_lr.png", dpi=150)

# Number of hidden units (learning rate 0.01)
plt.figure(figsize=(8, 5))
hidden = [10, 20, 40, 80]
softmax_runs = ["L-03", "L-05", "L-06", "L-09"]
sigmoid_runs = ["L-04", "L-07", "L-08", "L-12"]
plt.plot(hidden, [load_accuracy(r, "Test accuracy") for r in softmax_runs], "o-", color="tab:orange", label="softmax: test")
plt.plot(hidden, [load_accuracy(r, "Training accuracy") for r in softmax_runs], "o--", color="tab:orange", label="softmax: training")
plt.plot(hidden, [load_accuracy(r, "Test accuracy") for r in sigmoid_runs], "o-", color="tab:blue", label="sigmoid: test")
plt.plot(hidden, [load_accuracy(r, "Training accuracy") for r in sigmoid_runs], "o--", color="tab:blue", label="sigmoid: training")
plt.xscale("log")
plt.minorticks_off()
plt.xticks(hidden, [str(h) for h in hidden])
plt.xlabel("Hidden units")
plt.ylabel("Accuracy (%)")
plt.title("letters: number of hidden units (learning rate 0.01)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("results/letters/letters_hidden_units.png", dpi=150)

# tanh vs ReLU hidden units (40 hidden units, softmax)
plt.figure(figsize=(9, 5))
plt.plot(epochs(load_error("L-06")), load_error("L-06"), label="L-06: tanh, lr 0.01")
plt.plot(epochs(load_error("L-10")), load_error("L-10"), label="L-10: ReLU, lr 0.01")
plt.plot(epochs(load_error("L-11")), load_error("L-11"), label="L-11: ReLU, lr 0.001")
plt.xlabel("Epoch")
plt.ylabel("Error (log scale)")
plt.yscale("log")
plt.title("letters: hidden activation functions (40 hidden units, softmax)")
plt.legend()
plt.tight_layout()
plt.savefig("results/letters/letters_activations.png", dpi=150)

# Test accuracy for each letter: sigmoid vs softmax at each size (tanh, learning rate 0.01)
runs = ["L-04", "L-07", "L-08", "L-12", "L-03", "L-05", "L-06", "L-09"]
names = ["sigmoid, 10 hidden (L-04)", "sigmoid, 20 hidden (L-07)", "sigmoid, 40 hidden (L-08)", "sigmoid, 80 hidden (L-12)",
         "softmax, 10 hidden (L-03)", "softmax, 20 hidden (L-05)", "softmax, 40 hidden (L-06)", "softmax, 80 hidden (L-09)"]
accuracy = np.array([load_per_letter(r) for r in runs])
letters = [chr(ord("A") + i) for i in range(26)]
fig, ax = plt.subplots(figsize=(14, 5))
image = ax.imshow(accuracy, cmap="Blues", vmin=0, vmax=100, aspect="auto")
for i in range(len(runs)):
    for j in range(26):
        # white text on dark cells, black text on light cells
        colour = "white" if accuracy[i, j] > 60 else "black"
        ax.text(j, i, f"{accuracy[i, j]:.0f}", ha="center", va="center", fontsize=9, color=colour)
ax.axhline(3.5, color="black", linewidth=2) # line between the sigmoid and softmax runs
ax.set_xticks(range(26), letters)
ax.set_yticks(range(len(runs)), names, fontsize=9)
fig.colorbar(image, ax=ax, fraction=0.02, pad=0.01, label="Test accuracy (%)")
ax.set_title("letters: test accuracy (%) for each letter (tanh hidden units, learning rate 0.01)")
plt.tight_layout()
plt.savefig("results/letters/letters_per_letter.png", dpi=150)

print("Saved 4 graphs in results/letters/")
