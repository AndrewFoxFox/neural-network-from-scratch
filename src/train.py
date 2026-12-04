#   _,-=._                /|_/|
#   `-.}   `'=._,.-=-._.-{  0 0.__,
#       `._.__,-,           __,.-'
# Andrew Fox     `mm-'`m'm"'

"""
The training loop. Same for every task.

Usage:
    from src.train import train
"""


def train(mlp, inputs, targets, learningRate, epochs, update_every, log_path):
    """Train mlp on the data and write the error for each epoch to log_path."""
    with open(log_path, "w") as f: # "w" once, so a rerun replaces the old log
        for epoch in range(epochs):
            error = 0
            for i in range(len(inputs)):
                mlp.forward(inputs[i]) # Compute the output
                mlp.backwards(targets[i]) # Compute the error
                error += mlp.get_error()
                if (i + 1) % update_every == 0: # update weights every update_every examples
                    mlp.updateWeights(learningRate)

            print(f"Epoch {epoch+1}/{epochs}, Error: {error}")
            f.write(f"{error}\n")
