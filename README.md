# Neural Network DSL (nndsl)

A simple, readable Domain-Specific Language for defining, training, and running feed-forward neural networks.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Train on the Iris dataset
python main.py examples/iris.nn

# Train on XOR
python main.py examples/xor.nn
```

## The DSL

Write `.nn` files using 4 simple blocks:

### 1. `network` — Define Architecture

```
network MyModel {
    input 4              # 4 input features
    hidden 16 relu       # hidden layer: 16 neurons, ReLU activation
    hidden 8 relu        # another hidden layer
    output 3 softmax     # 3-class classification output
}
```

**Supported activations:** `relu`, `sigmoid`, `tanh`, `softmax`, `none`

### 2. `data` — Load CSV Data

```
data {
    file "data.csv"       # path to CSV file
    target "label"        # name of the target column
    normalize true        # z-score normalize features
    split 0.8             # 80% train / 20% test
}
```

- Categorical targets are auto-detected and one-hot encoded
- Numeric targets are treated as regression
- String feature columns are auto label-encoded

### 3. `train` — Train the Network

```
train {
    epochs 200
    learning_rate 0.01
    batch_size 32
    loss cross_entropy    # or: mse
    print_every 20        # print progress every N epochs
    save_weights "weights.json"
}
```

**Supported losses:** `cross_entropy` (classification), `mse` (regression)

### 4. `predict` — Run Inference

```
predict {
    load_weights "weights.json"
    input [5.1, 3.5, 1.4, 0.2]
}
```

## Complete Example

```
# Iris Classifier
network IrisNet {
    input 4
    hidden 16 relu
    hidden 8 relu
    output 3 softmax
}

data {
    file "iris.csv"
    target "species"
    normalize true
    split 0.8
}

train {
    epochs 200
    learning_rate 0.01
    batch_size 16
    loss cross_entropy
    print_every 20
    save_weights "iris_weights.json"
}

predict {
    load_weights "iris_weights.json"
    input [5.1, 3.5, 1.4, 0.2]
}
```

## How It Works

```
script.nn → Lexer → Parser → AST → Interpreter → NumPy Engine
```

1. **Lexer** tokenizes the `.nn` file
2. **Parser** builds an Abstract Syntax Tree (AST)
3. **Interpreter** walks the AST and calls the NumPy engine
4. **Engine** runs the actual forward/backward passes

## Project Structure

```
├── main.py                 # CLI entry point
├── nndsl/
│   ├── lexer.py            # Tokenizer
│   ├── parser.py           # AST builder
│   ├── interpreter.py      # Executes the AST
│   └── engine.py           # NumPy neural network
├── examples/
│   ├── iris.nn             # Iris classification example
│   ├── iris.csv            # Iris dataset
│   ├── xor.nn              # XOR example
│   └── xor.csv             # XOR dataset
└── requirements.txt
```

## Requirements

- Python 3.8+
- NumPy
- Pandas
