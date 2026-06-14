"""
Interpreter for the Neural Network DSL.

Walks the AST and executes each block: builds the network,
loads data, trains, and runs inference.
"""

import os
import sys
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from .parser import Program, NetworkDef, DataBlock, TrainBlock, PredictBlock
from .engine import FeedForwardNetwork, load_network_from_weights, LOSSES


# ---------------------------------------------------------------------------
# Data loading & preparation
# ---------------------------------------------------------------------------

def _validate_csv_path(filepath: str):
    """Validate the CSV file path for safety."""
    normalized = os.path.normpath(filepath)
    if ".." in normalized.split(os.sep):
        raise ValueError(f"Path traversal detected in data file path: {filepath}")
    _, ext = os.path.splitext(normalized)
    if ext.lower() != ".csv":
        raise ValueError(f"Data files must have .csv extension, got: {ext}")


def _load_csv_data(
    data_block: DataBlock,
    base_dir: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list]:
    """
    Load and preprocess CSV data according to the DataBlock config.

    Args:
        data_block: Parsed data configuration from the DSL.
        base_dir: Base directory for resolving relative file paths.

    Returns:
        (X_train, X_test, y_train, y_test, class_names)
    """
    filepath = data_block.file
    _validate_csv_path(filepath)

    # Resolve relative paths against the script's directory
    if not os.path.isabs(filepath):
        filepath = os.path.join(base_dir, filepath)

    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Data file not found: {filepath}")

    print(f"  [→] Loading data from: {filepath}")
    df = pd.read_csv(filepath)
    print(f"  [✓] Loaded {len(df)} rows, {len(df.columns)} columns")

    # Separate features and target
    if data_block.target not in df.columns:
        available = ", ".join(df.columns.tolist())
        raise ValueError(
            f"Target column '{data_block.target}' not found. "
            f"Available columns: {available}"
        )

    target_col = df[data_block.target].copy()
    features_df = df.drop(columns=[data_block.target]).copy()

    # Convert features to float (handle non-numeric columns)
    for col in features_df.columns:
        # Try converting to numeric; if it fails, label-encode
        numeric_col = pd.to_numeric(features_df[col], errors="coerce")
        if numeric_col.isna().any() and not features_df[col].isna().any():
            # Column has non-numeric values — label-encode
            categories = sorted(features_df[col].astype(str).unique())
            cat_map = {cat: float(i) for i, cat in enumerate(categories)}
            features_df[col] = features_df[col].astype(str).map(cat_map)
        else:
            features_df[col] = numeric_col

    X = features_df.values.astype(np.float64)

    # Encode target: detect classification vs regression
    class_names = []
    target_numeric = pd.to_numeric(target_col, errors="coerce")
    is_categorical = target_numeric.isna().any() and not target_col.isna().any()

    if is_categorical:
        # Classification: label encode + one-hot
        classes = sorted(target_col.astype(str).unique())
        class_names = classes
        label_map = {cls: i for i, cls in enumerate(classes)}
        labels = target_col.astype(str).map(label_map).values
        y = np.eye(len(classes))[labels]
        print(f"  [✓] Classification target: {len(classes)} classes → {classes}")
    else:
        # Regression: keep as-is, reshape to (n, 1)
        y = target_col.values.astype(np.float64).reshape(-1, 1)
        print(f"  [✓] Regression target detected")

    # Normalize features
    if data_block.normalize:
        mean = np.mean(X, axis=0)
        std = np.std(X, axis=0)
        std[std == 0] = 1.0  # avoid division by zero
        X = (X - mean) / std
        print(f"  [✓] Features normalized (z-score)")

    # Shuffle and split
    n = len(X)
    indices = np.random.permutation(n)
    split_idx = int(n * data_block.split)

    X_train = X[indices[:split_idx]]
    X_test = X[indices[split_idx:]]
    y_train = y[indices[:split_idx]]
    y_test = y[indices[split_idx:]]

    print(f"  [✓] Split: {len(X_train)} train / {len(X_test)} test")
    return X_train, X_test, y_train, y_test, class_names


# ---------------------------------------------------------------------------
# Interpreter
# ---------------------------------------------------------------------------

class Interpreter:
    """
    Executes a parsed Program AST.

    Orchestrates network construction, data loading, training, and inference.

    Usage:
        interpreter = Interpreter(program, script_dir="/path/to/script")
        interpreter.run()
    """

    def __init__(self, program: Program, script_dir: str = "."):
        self.program = program
        self.script_dir = script_dir
        self.network: Optional[FeedForwardNetwork] = None
        self.class_names: list = []

    def run(self):
        """Execute the entire program."""
        print()
        print("=" * 50)
        print("  Neural Network DSL — Execution")
        print("=" * 50)

        # Step 1: Build network (if defined)
        if self.program.network:
            self._build_network(self.program.network)

        # Step 2: Load data (if defined)
        X_train = X_test = y_train = y_test = None
        if self.program.data:
            X_train, X_test, y_train, y_test, self.class_names = (
                _load_csv_data(self.program.data, self.script_dir)
            )

        # Step 3: Train (if defined)
        if self.program.train:
            if self.network is None:
                raise RuntimeError("Cannot train: no 'network' block defined")
            if X_train is None:
                raise RuntimeError("Cannot train: no 'data' block defined")
            self._train(self.program.train, X_train, y_train, X_test, y_test)

        # Step 4: Predict (if defined)
        if self.program.predict:
            self._predict(self.program.predict)

        print()
        print("=" * 50)
        print("  Done!")
        print("=" * 50)
        print()

    def _build_network(self, net_def: NetworkDef):
        """Build the FeedForwardNetwork from the network definition."""
        print()
        print(f"► Building network: {net_def.name}")
        print("-" * 50)

        layer_sizes = [layer.size for layer in net_def.layers]
        activations = [layer.activation for layer in net_def.layers]

        self.network = FeedForwardNetwork(layer_sizes, activations)
        self.network.summary()

    def _train(
        self,
        train_block: TrainBlock,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: Optional[np.ndarray],
        y_test: Optional[np.ndarray],
    ):
        """Run the training loop."""
        print()
        print("► Training")
        print("-" * 50)
        print(f"  Epochs:        {train_block.epochs}")
        print(f"  Learning rate: {train_block.learning_rate}")
        print(f"  Batch size:    {train_block.batch_size}")
        print(f"  Loss function: {train_block.loss}")
        print()

        n = len(X_train)
        is_classification = y_train.ndim == 2 and y_train.shape[1] > 1

        for epoch in range(1, train_block.epochs + 1):
            # Shuffle training data each epoch
            perm = np.random.permutation(n)
            X_shuffled = X_train[perm]
            y_shuffled = y_train[perm]

            # Mini-batch training
            epoch_loss = 0.0
            num_batches = 0

            for start in range(0, n, train_block.batch_size):
                end = min(start + train_block.batch_size, n)
                X_batch = X_shuffled[start:end]
                y_batch = y_shuffled[start:end]

                loss = self.network.train_step(
                    X_batch, y_batch,
                    train_block.loss,
                    train_block.learning_rate,
                )
                epoch_loss += loss
                num_batches += 1

            avg_loss = epoch_loss / num_batches

            # Print progress
            if epoch % train_block.print_every == 0 or epoch == 1:
                msg = f"  Epoch {epoch:>5}/{train_block.epochs}  │  loss: {avg_loss:.6f}"

                if is_classification and X_test is not None:
                    acc = self.network.compute_accuracy(X_test, y_test)
                    msg += f"  │  test_acc: {acc:.4f}"

                print(msg)

        # Final metrics
        print()
        if is_classification:
            train_acc = self.network.compute_accuracy(X_train, y_train)
            print(f"  Final train accuracy: {train_acc:.4f}")
            if X_test is not None and len(X_test) > 0:
                test_acc = self.network.compute_accuracy(X_test, y_test)
                print(f"  Final test accuracy:  {test_acc:.4f}")

        # Save weights
        if train_block.save_weights:
            weight_path = train_block.save_weights
            if not os.path.isabs(weight_path):
                weight_path = os.path.join(self.script_dir, weight_path)
            self.network.save_weights(weight_path)

    def _predict(self, predict_block: PredictBlock):
        """Run inference on the provided input."""
        print()
        print("► Prediction")
        print("-" * 50)

        # Load weights if specified
        if predict_block.load_weights:
            weight_path = predict_block.load_weights
            if not os.path.isabs(weight_path):
                weight_path = os.path.join(self.script_dir, weight_path)

            if self.network is None:
                # No network block — infer architecture from weights
                print(f"  [→] Loading network from weights file...")
                self.network = load_network_from_weights(weight_path)
            else:
                self.network.load_weights(weight_path)

        if self.network is None:
            raise RuntimeError(
                "Cannot predict: no network built and no weights loaded"
            )

        if not predict_block.input_data:
            raise RuntimeError("Cannot predict: no input data provided")

        # Run forward pass
        input_array = np.array([predict_block.input_data], dtype=np.float64)
        output = self.network.forward(input_array)

        print(f"  Input:  {predict_block.input_data}")
        print(f"  Output: {output[0].tolist()}")

        # If classification, show the predicted class
        if output.shape[1] > 1:
            pred_idx = int(np.argmax(output[0]))
            confidence = float(output[0][pred_idx])

            if self.class_names:
                pred_label = self.class_names[pred_idx]
                print(f"  Predicted class: {pred_label} (index {pred_idx}, confidence {confidence:.4f})")
            else:
                print(f"  Predicted class index: {pred_idx} (confidence {confidence:.4f})")
