"""
Neural Network Engine — Pure NumPy Feed-Forward Network.

Implements forward pass, backpropagation, weight serialization,
and all supported activations/loss functions.
"""

import json
import os
from typing import List, Tuple, Dict

import numpy as np


# ---------------------------------------------------------------------------
# Activation Functions
# ---------------------------------------------------------------------------

def relu(z: np.ndarray) -> np.ndarray:
    """ReLU activation: max(0, z)."""
    return np.maximum(0, z)


def relu_derivative(z: np.ndarray) -> np.ndarray:
    """Derivative of ReLU."""
    return (z > 0).astype(z.dtype)


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    z_clipped = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z_clipped))


def sigmoid_derivative(z: np.ndarray) -> np.ndarray:
    """Derivative of sigmoid."""
    s = sigmoid(z)
    return s * (1.0 - s)


def tanh_activation(z: np.ndarray) -> np.ndarray:
    """Tanh activation."""
    return np.tanh(z)


def tanh_derivative(z: np.ndarray) -> np.ndarray:
    """Derivative of tanh."""
    return 1.0 - np.tanh(z) ** 2


def softmax(z: np.ndarray) -> np.ndarray:
    """Numerically stable softmax (operates on each row)."""
    shifted = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(shifted)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def identity(z: np.ndarray) -> np.ndarray:
    """Identity (no activation)."""
    return z


def identity_derivative(z: np.ndarray) -> np.ndarray:
    """Derivative of identity."""
    return np.ones_like(z)


# Registry: activation_name -> (forward_fn, derivative_fn)
ACTIVATIONS = {
    "relu": (relu, relu_derivative),
    "sigmoid": (sigmoid, sigmoid_derivative),
    "tanh": (tanh_activation, tanh_derivative),
    "softmax": (softmax, None),  # softmax gradient handled specially
    "none": (identity, identity_derivative),
}


# ---------------------------------------------------------------------------
# Loss Functions
# ---------------------------------------------------------------------------

def cross_entropy_loss(predictions: np.ndarray, targets: np.ndarray) -> float:
    """
    Cross-entropy loss for classification.

    Args:
        predictions: Softmax output (batch_size, num_classes)
        targets: One-hot encoded targets (batch_size, num_classes)
    """
    eps = 1e-12
    clipped = np.clip(predictions, eps, 1.0 - eps)
    return -np.mean(np.sum(targets * np.log(clipped), axis=1))


def cross_entropy_gradient(predictions: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """
    Gradient of cross-entropy + softmax combined.

    This is the simplified form: dL/dz = predictions - targets
    """
    return (predictions - targets) / predictions.shape[0]


def mse_loss(predictions: np.ndarray, targets: np.ndarray) -> float:
    """Mean squared error loss for regression."""
    return np.mean((predictions - targets) ** 2)


def mse_gradient(predictions: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Gradient of MSE loss."""
    return 2.0 * (predictions - targets) / predictions.shape[0]


LOSSES = {
    "cross_entropy": (cross_entropy_loss, cross_entropy_gradient),
    "mse": (mse_loss, mse_gradient),
}


# ---------------------------------------------------------------------------
# Layer
# ---------------------------------------------------------------------------

class Layer:
    """A single dense (fully connected) layer."""

    def __init__(self, input_size: int, output_size: int, activation: str = "relu"):
        self.input_size = input_size
        self.output_size = output_size
        self.activation_name = activation

        act_fns = ACTIVATIONS.get(activation)
        if act_fns is None:
            raise ValueError(f"Unknown activation: {activation}")
        self.activation_fn, self.activation_deriv = act_fns

        # Weight initialization
        if activation == "relu":
            # He initialization
            scale = np.sqrt(2.0 / input_size)
        else:
            # Xavier initialization
            scale = np.sqrt(2.0 / (input_size + output_size))

        self.weights = np.random.randn(input_size, output_size) * scale
        self.biases = np.zeros((1, output_size))

        # Cache for backpropagation
        self.z = None  # pre-activation
        self.a = None  # post-activation
        self.input_cache = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Forward pass through this layer.

        Args:
            x: Input array of shape (batch_size, input_size)

        Returns:
            Activated output of shape (batch_size, output_size)
        """
        self.input_cache = x
        self.z = x @ self.weights + self.biases
        self.a = self.activation_fn(self.z)
        return self.a

    def to_dict(self) -> dict:
        """Serialize layer weights to a dictionary."""
        return {
            "weights": self.weights.tolist(),
            "biases": self.biases.tolist(),
            "activation": self.activation_name,
            "input_size": self.input_size,
            "output_size": self.output_size,
        }

    def from_dict(self, data: dict):
        """Load layer weights from a dictionary."""
        self.weights = np.array(data["weights"])
        self.biases = np.array(data["biases"])


# ---------------------------------------------------------------------------
# Feed-Forward Network
# ---------------------------------------------------------------------------

class FeedForwardNetwork:
    """
    A feed-forward neural network built from a list of layer specifications.

    Usage:
        net = FeedForwardNetwork(layer_sizes=[4, 16, 8, 3],
                                 activations=["none", "relu", "relu", "softmax"])
        output = net.forward(input_data)
    """

    def __init__(self, layer_sizes: List[int], activations: List[str]):
        """
        Initialize the network.

        Args:
            layer_sizes: List of layer sizes, e.g. [4, 16, 8, 3]
            activations: Activation for each layer (index 0 is input, ignored).
                         e.g. ["none", "relu", "relu", "softmax"]
        """
        if len(layer_sizes) < 2:
            raise ValueError("Network must have at least 2 layers (input + output)")
        if len(layer_sizes) != len(activations):
            raise ValueError("layer_sizes and activations must have the same length")

        self.layer_sizes = layer_sizes
        self.activation_names = activations
        self.layers: List[Layer] = []

        # Create layers (connections between consecutive size pairs)
        for i in range(len(layer_sizes) - 1):
            layer = Layer(
                input_size=layer_sizes[i],
                output_size=layer_sizes[i + 1],
                activation=activations[i + 1],
            )
            self.layers.append(layer)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Forward pass through the entire network.

        Args:
            x: Input array of shape (batch_size, input_features)

        Returns:
            Output array of shape (batch_size, output_features)
        """
        current = x
        for layer in self.layers:
            current = layer.forward(current)
        return current

    def backward(self, loss_grad: np.ndarray, learning_rate: float):
        """
        Backpropagation and weight update via gradient descent.

        Args:
            loss_grad: Gradient of the loss w.r.t. the network output.
            learning_rate: Step size for gradient descent.
        """
        grad = loss_grad

        # Traverse layers in reverse
        for i in reversed(range(len(self.layers))):
            layer = self.layers[i]

            # For softmax + cross_entropy, the gradient is already computed
            # as (predictions - targets), so we skip the activation derivative
            if layer.activation_name == "softmax":
                delta = grad
            else:
                delta = grad * layer.activation_deriv(layer.z)

            # Gradients for weights and biases
            dw = layer.input_cache.T @ delta
            db = np.sum(delta, axis=0, keepdims=True)

            # Gradient to pass to the previous layer
            grad = delta @ layer.weights.T

            # Update weights and biases
            layer.weights -= learning_rate * dw
            layer.biases -= learning_rate * db

    def train_step(
        self,
        x: np.ndarray,
        y: np.ndarray,
        loss_name: str,
        learning_rate: float,
    ) -> float:
        """
        Perform one training step (forward + backward + update).

        Args:
            x: Input batch
            y: Target batch
            loss_name: Name of the loss function
            learning_rate: Learning rate

        Returns:
            The loss value for this step.
        """
        predictions = self.forward(x)

        loss_fn, grad_fn = LOSSES[loss_name]
        loss_val = loss_fn(predictions, y)
        loss_grad = grad_fn(predictions, y)

        self.backward(loss_grad, learning_rate)
        return loss_val

    def save_weights(self, filepath: str):
        """
        Save all network weights to a JSON file.

        Args:
            filepath: Path to the output JSON file.

        Raises:
            ValueError: If filepath has an unsafe extension.
        """
        # Security: validate file extension
        _validate_weight_path(filepath)

        data = {
            "layer_sizes": self.layer_sizes,
            "activation_names": self.activation_names,
            "layers": [layer.to_dict() for layer in self.layers],
        }

        # Write to a temporary file first, then rename for atomicity
        tmp_path = filepath + ".tmp"
        with open(tmp_path, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp_path, filepath)

        print(f"  [✓] Weights saved to: {filepath}")

    def load_weights(self, filepath: str):
        """
        Load network weights from a JSON file.

        Args:
            filepath: Path to the weights JSON file.

        Raises:
            ValueError: If filepath is unsafe or architecture mismatches.
        """
        _validate_weight_path(filepath)

        with open(filepath, "r") as f:
            data = json.load(f)

        # Validate architecture matches
        if data["layer_sizes"] != self.layer_sizes:
            raise ValueError(
                f"Architecture mismatch: file has {data['layer_sizes']} "
                f"but network has {self.layer_sizes}"
            )

        for i, layer_data in enumerate(data["layers"]):
            self.layers[i].from_dict(layer_data)

        print(f"  [✓] Weights loaded from: {filepath}")

    def compute_accuracy(self, x: np.ndarray, y: np.ndarray) -> float:
        """
        Compute classification accuracy.

        Args:
            x: Input data
            y: One-hot encoded targets

        Returns:
            Accuracy as a float between 0 and 1.
        """
        predictions = self.forward(x)
        pred_labels = np.argmax(predictions, axis=1)
        true_labels = np.argmax(y, axis=1)
        return np.mean(pred_labels == true_labels)

    def summary(self):
        """Print a human-readable summary of the network architecture."""
        print("┌─────────────────────────────────────────────┐")
        print("│           Network Architecture              │")
        print("├──────────┬───────────┬──────────┬───────────┤")
        print("│  Layer   │   Shape   │   Act.   │  Params   │")
        print("├──────────┼───────────┼──────────┼───────────┤")

        total_params = 0
        # Input layer
        print(f"│ {'input':<8} │ {str(self.layer_sizes[0]):<9} │ {'—':<8} │ {'0':<9} │")

        for i, layer in enumerate(self.layers):
            name = "hidden" if i < len(self.layers) - 1 else "output"
            shape = f"{layer.input_size}→{layer.output_size}"
            params = layer.weights.size + layer.biases.size
            total_params += params
            print(
                f"│ {name:<8} │ {shape:<9} │ "
                f"{layer.activation_name:<8} │ {params:<9} │"
            )

        print("├──────────┴───────────┴──────────┴───────────┤")
        print(f"│  Total parameters: {total_params:<24} │")
        print("└─────────────────────────────────────────────┘")


def load_network_from_weights(filepath: str) -> FeedForwardNetwork:
    """
    Create a FeedForwardNetwork from a saved weights file.

    This is used for inference-only workflows where no `network` block
    is defined — the architecture is inferred from the weight file.

    Args:
        filepath: Path to the weights JSON file.

    Returns:
        A FeedForwardNetwork with loaded weights.
    """
    _validate_weight_path(filepath)

    with open(filepath, "r") as f:
        data = json.load(f)

    net = FeedForwardNetwork(
        layer_sizes=data["layer_sizes"],
        activations=data["activation_names"],
    )

    for i, layer_data in enumerate(data["layers"]):
        net.layers[i].from_dict(layer_data)

    return net


# ---------------------------------------------------------------------------
# Security helpers
# ---------------------------------------------------------------------------

def _validate_weight_path(filepath: str):
    """
    Validate that a weight file path is safe.

    Prevents path traversal and restricts to .json extension.
    """
    # Normalize the path
    normalized = os.path.normpath(filepath)

    # Check for path traversal
    if ".." in normalized.split(os.sep):
        raise ValueError(
            f"Path traversal detected in weight file path: {filepath}"
        )

    # Check extension
    _, ext = os.path.splitext(normalized)
    if ext.lower() != ".json":
        raise ValueError(
            f"Weight files must have .json extension, got: {ext}"
        )
