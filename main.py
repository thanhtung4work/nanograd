import numpy as np
from sklearn.datasets import make_moons

from engine import MLP, Value, loss
from visual import plot_decision_boundary, draw_graph

print("1. Collecting data...")
X, y = make_moons(200, noise=0.2)
y = y * 2 - 1  # convert 0/1 → -1/+1

print("2. Creating model...")
model = MLP(2, [8, 8, 1])

print("3. Plotting BEFORE training…")
plot_decision_boundary(model, "Decision Boundary (Before Training)", X, y)

print("4. Fitting data...")
for epoch in range(50):
    L, acc = loss(model, X, y)

    model.zero_grad()
    L.backward()

    lr = 0.1
    for p in model.parameters():
        p.data -= lr * p.grad

    if epoch % 10 == 0:
        print(f"Epoch {epoch} | Loss={L.data:.4f}, Acc={acc*100:.1f}%")

print("\n4. Plotting AFTER training…")
plot_decision_boundary(model, "Decision Boundary (After Training)", X, y)
