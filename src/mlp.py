#   _,-=._                /|_/|
#   `-.}   `'=._,.-=-._.-{  0 0.__,
#       `._.__,-,           __,.-'
# Andrew Fox     `mm-'`m'm"'

"""
The MLP network. Same for every task.

Usage:
    from src.mlp import MLP
"""

import numpy as np


import src.activations as act

"""
    Attributes:
        NI (number of inputs)
        NH (number of hidden units)
        NO (number of outputs)
        W1[][] (array containing the weights in the first layer)
        W2[][] (array containing the weights in the second layer)
        dW1[][] and dW2[][] (arrays containing the weight *changes* to be applied 
            onto W1 and W2)
        Z1[] (array containing the activations for the lower layer – will need to 
            keep track of these for when you have to compute deltas)
        Z2[] (array containing the activations for the upper layer – same as above)
        H[] (array where the values of the hidden neurons are stored – need these
            saved to compute dW2)
        O[] (array where the outputs are stored)
        I[] (array where the inputs are stored)
        t[] (array where the target outputs are stored)
        E[] (array where the errors are stored) 

"""

class MLP:
    """A multi-layer perceptron."""

    def __init__(self, NI, NH, NO, hidden_activation, output_activation, bias, init_range):
        """Create a new MLP with the given number of inputs, hidden units, and outputs."""
        self.NI = NI # number of input
        self.NH = NH # number of hidden units
        self.NO = NO # number of output
        self.f_hidden, self.df_hidden = act.get_activation(hidden_activation) # activation function for hidden layer
        self.f_output, self.df_output = act.get_activation(output_activation) # activation function for output layer
        self.output_activation = output_activation.lower() # name of the output function, e.g. "softmax"
        self.bias = bias # True or False: add a bias to each hidden and output unit
        self.init_range = init_range # range for initial weights

    def randomise(self):
        """Small random weights and biases; dW1, dW2, db1 and db2 set to zero."""
        self.W1 = np.random.uniform(-self.init_range, self.init_range, (self.NH, self.NI))
        self.W2 = np.random.uniform(-self.init_range, self.init_range, (self.NO, self.NH))
        if self.bias:
            self.b1 = np.random.uniform(-self.init_range, self.init_range, self.NH) # bias for each hidden unit
            self.b2 = np.random.uniform(-self.init_range, self.init_range, self.NO) # bias for each output
        else:
            self.b1 = np.zeros(self.NH) # no bias
            self.b2 = np.zeros(self.NO)
        self.dW1 = np.zeros((self.NH, self.NI))
        self.dW2 = np.zeros((self.NO, self.NH))
        self.db1 = np.zeros(self.NH)
        self.db2 = np.zeros(self.NO)

    def forward(self, I): # I is the input vector
        """Run input I through the network. Returns the output O."""
        self.I = I
        self.Z1 = np.dot(self.W1, I) + self.b1
        self.H = self.f_hidden(self.Z1)
        self.Z2 = np.dot(self.W2, self.H) + self.b2
        self.O = self.f_output(self.Z2)
        return self.O

    def backwards(self, t): # t is the target output
        """Add this example's weight and bias changes into dW1, dW2, db1 and db2. Returns its error."""
        self.t = t
        self.E = self.t - self.O
        if self.df_output is not None:
            delta2 = self.E * self.df_output(self.Z2)
        else:
            delta2 = self.E # for softmax
        self.dW2 += np.outer(delta2, self.H)
        self.db2 += delta2
        delta1 = np.dot(self.W2.T, delta2) * self.df_hidden(self.Z1)
        self.dW1 += np.outer(delta1, self.I)
        self.db1 += delta1
        return self.get_error()

    def updateWeights(self, learningRate):
        """W += learningRate * dW, b += learningRate * db"""
        self.W1 += learningRate*self.dW1
        self.W2 += learningRate*self.dW2
        if self.bias: # no bias: b1 and b2 stay at zero
            self.b1 += learningRate*self.db1
            self.b2 += learningRate*self.db2
        #Reset weight and bias changes to zero
        self.dW1 = np.zeros((self.NH, self.NI))
        self.dW2 = np.zeros((self.NO, self.NH))
        self.db1 = np.zeros(self.NH)
        self.db2 = np.zeros(self.NO)

    def get_error(self):
        """Return the error for this example."""
        if self.output_activation == "softmax":
            return -np.log(self.O[np.argmax(self.t)]) # relative entropy: minus log of the correct letter's output
        return np.sum(self.E ** 2) # sum of squared errors