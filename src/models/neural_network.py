"""
neural_network.py
A simple feedforward neural network for healthcare claims classification.
Built with scikit-learn's MLPClassifier so it requires no GPU.
"""
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def get_neural_network(
    hidden_layers: tuple = (128, 64, 32),
    dropout: float = 0.3,
    learning_rate: float = 0.001,
    max_iter: int = 300
) -> Pipeline:
    """
    Returns an MLP pipeline.
    Note: sklearn MLP does not support dropout natively.
    For dropout, see the TensorFlow version below.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(
            hidden_layer_sizes=hidden_layers,
            activation="relu",
            solver="adam",
            alpha=0.001,
            learning_rate_init=learning_rate,
            max_iter=max_iter,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=42,
            verbose=False
        ))
    ])


def get_tensorflow_model(input_dim: int):
    """
    Deep learning alternative using TensorFlow/Keras with Dropout.
    Only used when tensorflow is available.
    """
    try:
        import tensorflow as tf

        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(input_dim,)),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(1, activation="sigmoid")
        ])

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
            loss="binary_crossentropy",
            metrics=["accuracy", tf.keras.metrics.AUC(name="auc")]
        )
        return model

    except ImportError:
        print("[WARN] TensorFlow not found. Use get_neural_network() instead.")
        return None


if __name__ == "__main__":
    print("Sklearn MLP model:")
    print(get_neural_network())
