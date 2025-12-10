import random

from .value import Value

class Module:
    """
    Base class for all neural network modules.
    Provides utilities shared by Neuron, Layer, and MLP.
    """

    def zero_grad(self):
        """
        Reset all gradients of all parameters (weights/biases) to zero.
        Called before performing a new backward pass.
        """
        for p in self.parameters():
            p.grad = 0

    def parameters(self):
        """
        Return all trainable parameters of this module.
        Subclasses override this.
        """
        return []


class Neuron(Module):
    """
    A single neuron:
        - has `nin` input weights
        - has one bias term
        - optionally applies a ReLU nonlinearity
    """

    def __init__(self, nin, nonlin=True):
        """
        nin: number of inputs
        nonlin: whether to apply ReLU activation
        """
        # randomly initialize learnable weights
        self.w = [Value(random.uniform(-1,1)) for _ in range(nin)]
        # bias starts at zero
        self.b = Value(0)
        self.nonlin = nonlin

    def __call__(self, x):
        """
        Forward pass of the neuron:
        Computes: act = w·x + b
        Then optionally applies ReLU activation.
        """
        # weighted sum of inputs + bias
        act = sum((wi*xi for wi,xi in zip(self.w, x)), self.b)
        return act.relu() if self.nonlin else act

    def parameters(self):
        """
        Return the neuron's trainable parameters: weights and bias.
        """
        return self.w + [self.b]

    def __repr__(self):
        return f"{'ReLU' if self.nonlin else 'Linear'}Neuron({len(self.w)})"


class Layer(Module):
    """
    A fully connected layer:
        - nout neurons
        - each neuron receives nin inputs
    """

    def __init__(self, nin, nout, **kwargs):
        """
        nin: number of inputs per neuron
        nout: number of output neurons
        kwargs: passed to Neuron constructor (e.g., nonlin=True/False)
        """
        self.neurons = [Neuron(nin, **kwargs) for _ in range(nout)]

    def __call__(self, x):
        """
        Forward pass:
        Apply each neuron to the input vector x.

        If the layer has 1 neuron, return the scalar output.
        Else return a list of outputs.
        """
        out = [n(x) for n in self.neurons]
        return out[0] if len(out) == 1 else out

    def parameters(self):
        """
        Return all parameters of all neurons in the layer.
        """
        return [p for n in self.neurons for p in n.parameters()]

    def __repr__(self):
        return f"Layer of [{', '.join(str(n) for n in self.neurons)}]"


class MLP(Module):
    """
    A Multi-Layer Perceptron (feedforward neural network).

    Example:
        MLP(3, [4, 4, 1])
        - input size = 3
        - two hidden layers of 4 neurons each
        - final layer outputs 1 value
    """

    def __init__(self, nin, nouts):
        """
        nin: size of input vector
        nouts: list, sizes of each layer (e.g. [4, 4, 1])
        """
        # layer sizes = [nin, nouts[0], nouts[1], ..., nouts[-1]]
        sz = [nin] + nouts

        # create the layers
        # nonlinearity is applied to every layer except the last
        self.layers = [
            Layer(sz[i], sz[i+1], nonlin=i != len(nouts)-1)
            for i in range(len(nouts))
        ]

    def __call__(self, x):
        """
        Forward pass:
        Feed input x through each layer successively.
        """
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        """
        Return all trainable parameters (weights/biases) in the network.
        """
        return [p for layer in self.layers for p in layer.parameters()]

    def __repr__(self):
        return f"MLP of [{', '.join(str(layer) for layer in self.layers)}]"
