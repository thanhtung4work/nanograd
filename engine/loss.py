import numpy as np

from .value import Value

def loss(model, X, y, batch_size=None):
    if batch_size is None:
        Xb, yb = X, y
    else:
        idx = np.random.permutation(len(X))[:batch_size]
        Xb, yb = X[idx], y[idx]

    inputs = [list(map(Value, row)) for row in Xb]
    scores = [model(inp) for inp in inputs]

    # hinge loss
    losses = [(1 + -yi * score).relu() for yi, score in zip(yb, scores)]
    data_loss = sum(losses) * (1.0 / len(losses))

    # L2 regularization
    alpha = 1e-4
    reg_loss = alpha * sum((p * p for p in model.parameters()))
    total_loss = data_loss + reg_loss

    acc = np.mean([(si.data > 0) == (yi > 0) for si, yi in zip(scores, yb)])
    return total_loss, acc