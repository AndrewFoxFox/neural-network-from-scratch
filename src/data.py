#   _,-=._                /|_/|
#   `-.}   `'=._,.-=-._.-{  0 0.__,
#       `._.__,-,           __,.-'
# Andrew Fox     `mm-'`m'm"'

"""
The data for each task (XOR, sin, letter recognition).

Usage:
    from src.data import xor_data, sin_data, letters_data
"""

import numpy as np
import pandas as pd


def xor_data():
    """The 4 XOR examples from the brief."""
    inputs = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    targets = np.array([[0], [1], [1], [0]])
    return inputs, targets


def sin_data():
    """500 random vectors in [-1, 1]; target sin(x1 - x2 + x3 - x4). First 400 train, last 100 test."""
    x = np.random.uniform(-1, 1, size=(500, 4))
    t = np.sin(x[:, 0] - x[:, 1] + x[:, 2] - x[:, 3]).reshape(-1, 1)
    return x[:400], t[:400], x[400:], t[400:]


def letters_data():
    """Read the UCI file from data/. Returns the letters and the attributes."""
    df = pd.read_csv("data/letter-recognition.data", header=None)
    letters = df[0].to_numpy()
    attributes = df.iloc[:, 1:].to_numpy()
    return letters, attributes
