# Micrograd MLP – From-Scratch Neural Network + Autograd Engine

This project is a minimal neural-network implementation built on top of a tiny automatic-differentiation engine inspired by **Karpathy’s micrograd**.

It includes:
- A small neural network framework (Module, Neuron, Layer, MLP)
- A manual training loop using SGD
- Visualization of:
    - The dataset (Moons dataset)
    - The decision boundary before and after training
    - A runnable training demo in main.py

The project was created using uv.

## Project Structure
```
.
├── visual/
├── engine/
│   ├── value.py
│   ├── nn.py
│   ├── loss.py
├── main.py      # training + visualization script
├── README.md
├── uv.lock
├── pyproject.toml
```

## Installation

This project uses uv

To install dependencies, run
``` bash
uv sync
```

## Running the Demo

Simply run:
``` bash
uv run python main.py
```

This will:

1. Generate the Moons dataset
2. Visualize the dataset
3. Train an MLP on it
4. Display the decision boundary before and after training
5. Print training loss + accuracy every epoch

## Example Output

During training you will see something like:
```
step 0   loss: 1.46   acc: 53%
step 10  loss: 0.71   acc: 84%
step 50  loss: 0.23   acc: 97%
...
```
And the decision boundary plot updates accordingly.

## Acknowledgments

Inspired by Andréj Karpathy’s micrograd project.
This implementation expands it with visualization and training demos.