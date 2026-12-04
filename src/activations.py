#   _,-=._                /|_/|
#   `-.}   `'=._,.-=-._.-{  0 0.__,
#       `._.__,-,           __,.-'
# Andrew Fox     `mm-'`m'm"'

"""
Activation functions and their derivatives for the MLP network.

Usage:
    from src.activations import get_activation
    f, df = get_activation("sigmoid")
"""

import numpy as np


def sigmoid(x):               
    return 1 / (1 + np.exp(-x)) # s(x) = 1 / (1 + e^(-x))

def sigmoid_derivative(x):    
    s = sigmoid(x)
    return s * (1 - s) # s'(x) = s(x)(1 - s(x))


def tanh(x):                  
    return np.tanh(x) # tanh(x) = (e^x - e^(-x)) / (e^x + e^(-x))

def tanh_derivative(x):       
    return 1 - np.tanh(x) ** 2 # tanh'(x) = 1 - tanh(x)^2


def relu(x):                  
    return np.maximum(0, x) # ReLU(x) = max(0, x)

def relu_derivative(x):       
    return (x > 0).astype(float) # ReLU'(x) = 1 if x > 0, else 0


def linear(x):                
    return x # f(x) = x

def linear_derivative(x):     
    return np.ones_like(x) # f'(x) = 1


def softmax(x):               
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True) # softmax(x)_i = e^(x_i) / sum_k e^(x_k)


ACTIVATIONS = {
    "sigmoid": (sigmoid, sigmoid_derivative),
    "tanh": (tanh, tanh_derivative),
    "relu": (relu, relu_derivative),
    "linear": (linear, linear_derivative),
    "softmax": (softmax, None),
}



def get_activation(name):
    """Return (function, derivative) for a name from the config, e.g "reLU" """
    return ACTIVATIONS[name.lower()]

