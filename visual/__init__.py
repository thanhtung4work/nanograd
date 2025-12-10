import matplotlib.pyplot as plt
import numpy as np

from engine import Value

def plot_decision_boundary(model, title, X, y):
    plt.figure(figsize=(6, 5))

    # Create a grid of points
    xx, yy = np.meshgrid(
        np.linspace(X[:, 0].min() - 1, X[:, 0].max() + 1, 200),
        np.linspace(X[:, 1].min() - 1, X[:, 1].max() + 1, 200),
    )

    grid = np.c_[xx.ravel(), yy.ravel()]
    preds = []

    for p in grid:
        v = [Value(p[0]), Value(p[1])]
        preds.append(model(v).data)

    Z = np.array(preds).reshape(xx.shape)

    # Contour line (decision boundary)
    plt.contourf(xx, yy, Z > 0, alpha=0.3, cmap='coolwarm')

    # Original dataset
    plt.scatter(X[:, 0], X[:, 1], c=(y > 0), cmap='coolwarm', edgecolors='k')
    plt.title(title)
    plt.show()