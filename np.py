"""
Feedforward neural network with SGD and backpropagation.

Implementation follows Michael Nielsen, *Neural Networks and Deep Learning*
(Chapter 1 `network.py` style): simple, readable, not optimized.
"""

import gzip
import random
import ssl
import struct
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

MNIST_BASE = "https://storage.googleapis.com/cvdf-datasets/mnist/"


def _download_mnist_file(name: str, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    path = dest_dir / name
    if path.is_file():
        return path
    url = MNIST_BASE + name
    print("Downloading", url)
    ctx = ssl.create_default_context()
    try:
        with urllib.request.urlopen(url, context=ctx, timeout=120) as resp:
            path.write_bytes(resp.read())
    except (ssl.SSLError, urllib.error.URLError) as e:
        # macOS / minimal installs may miss CA certs for HTTPS.
        if isinstance(e, urllib.error.URLError) and not isinstance(
            e.reason, ssl.SSLError
        ):
            raise
        ctx = ssl._create_unverified_context()
        with urllib.request.urlopen(url, context=ctx, timeout=120) as resp:
            path.write_bytes(resp.read())
    return path


def _load_images(gz_path: Path) -> np.ndarray:
    with gzip.open(gz_path, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(n, rows * cols)


def _load_labels(gz_path: Path) -> np.ndarray:
    with gzip.open(gz_path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    return labels


def vectorized_result(j: int) -> np.ndarray:
    e = np.zeros((10, 1))
    e[j] = 1.0
    return e


def load_mnist_wrapper(data_dir=None):
    """
    Same roles as the book's ``mnist_loader.load_data_wrapper``:
    training pairs (x, y) with y one-hot; test pairs with y an int label.
    """
    root = Path(data_dir) if data_dir else Path(__file__).resolve().parent / "data"
    files = [
        "train-images-idx3-ubyte.gz",
        "train-labels-idx1-ubyte.gz",
        "t10k-images-idx3-ubyte.gz",
        "t10k-labels-idx1-ubyte.gz",
    ]
    paths = [_download_mnist_file(f, root) for f in files]
    train_x = _load_images(paths[0]) / 255.0
    train_y = _load_labels(paths[1])
    test_x = _load_images(paths[2]) / 255.0
    test_y = _load_labels(paths[3])

    training_inputs = [np.reshape(x, (784, 1)) for x in train_x]
    training_results = [vectorized_result(int(y)) for y in train_y]
    training_data = list(zip(training_inputs, training_results))

    test_inputs = [np.reshape(x, (784, 1)) for x in test_x]
    test_data = list(zip(test_inputs, [int(t) for t in test_y]))

    return training_data, test_data


class Network:
    def __init__(self, sizes):
        """sizes: e.g. [784, 30, 10] — neuron counts per layer."""
        self.num_layers = len(sizes)
        self.sizes = sizes
        self.biases = [np.random.randn(y, 1) for y in sizes[1:]]
        self.weights = [
            np.random.randn(y, x) for x, y in zip(sizes[:-1], sizes[1:])
        ]

    def feedforward(self, a):
        for b, w in zip(self.biases, self.weights):
            a = sigmoid(np.dot(w, a) + b)
        return a

    def SGD(self, training_data, epochs, mini_batch_size, eta, test_data=None):
        n = len(training_data)
        if test_data is not None:
            n_test = len(test_data)
        for j in range(epochs):
            random.shuffle(training_data)
            mini_batches = [
                training_data[k : k + mini_batch_size]
                for k in range(0, n, mini_batch_size)
            ]
            for mini_batch in mini_batches:
                self.update_mini_batch(mini_batch, eta)
            if test_data is not None:
                print(
                    "Epoch %s: %s / %s"
                    % (j, self.evaluate(test_data), n_test)
                )
            else:
                print("Epoch %s complete" % j)

    def update_mini_batch(self, mini_batch, eta):
        if not mini_batch:
            return
        nabla_b = [np.zeros(b.shape) for b in self.biases]
        nabla_w = [np.zeros(w.shape) for w in self.weights]
        for x, y in mini_batch:
            delta_nabla_b, delta_nabla_w = self.backprop(x, y)
            nabla_b = [nb + dnb for nb, dnb in zip(nabla_b, delta_nabla_b)]
            nabla_w = [nw + dnw for nw, dnw in zip(nabla_w, delta_nabla_w)]
        self.weights = [
            w - (eta / len(mini_batch)) * nw
            for w, nw in zip(self.weights, nabla_w)
        ]
        self.biases = [
            b - (eta / len(mini_batch)) * nb
            for b, nb in zip(self.biases, nabla_b)
        ]

    def backprop(self, x, y):
        nabla_b = [np.zeros(b.shape) for b in self.biases]
        nabla_w = [np.zeros(w.shape) for w in self.weights]
        activation = x
        activations = [x]
        zs = []
        for b, w in zip(self.biases, self.weights):
            z = np.dot(w, activation) + b
            zs.append(z)
            activation = sigmoid(z)
            activations.append(activation)
        delta = self.cost_derivative(activations[-1], y) * sigmoid_prime(zs[-1])
        nabla_b[-1] = delta
        nabla_w[-1] = np.dot(delta, activations[-2].transpose())
        for l in range(2, self.num_layers):
            z = zs[-l]
            sp = sigmoid_prime(z)
            delta = np.dot(self.weights[-l + 1].transpose(), delta) * sp
            nabla_b[-l] = delta
            nabla_w[-l] = np.dot(delta, activations[-l - 1].transpose())
        return (nabla_b, nabla_w)

    def evaluate(self, test_data):
        return sum(
            int(np.argmax(self.feedforward(x)) == y)
            for (x, y) in test_data
        )

    def cost_derivative(self, output_activations, y):
        return output_activations - y


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_prime(z):
    return sigmoid(z) * (1 - sigmoid(z))


def main():
    """MNIST digit recognition (book Ch. 1 example: [784, 30, 10], SGD)."""
    training_data, test_data = load_mnist_wrapper()
    net = Network([784, 30, 10])
    net.SGD(training_data, epochs=30, mini_batch_size=10, eta=3.0, test_data=test_data)


if __name__ == "__main__":
    main()
