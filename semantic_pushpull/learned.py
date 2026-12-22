"""Learned pull policy: a neural network that predicts the controller's error.

The network sees only what the edge controller knows. Its target is the error of
the candidate command, expressed as an angle: |K (x - x_hat)| / |K_3| in degrees.
A measurement is pulled when the predicted error exceeds a threshold.

Author: Rajib Dash
"""

from dataclasses import dataclass

import numpy as np

FEATURE_NAMES = ("log AoI controller", "log AoI actuator", "angle since last measurement",
                 "|angle estimate|", "|angular velocity estimate|", "pending command change",
                 "log SER", "class 0", "class 1", "class 2")


# Larger errors all mean "pull now". Capping them keeps rare extremes from
# dominating the fit.
ERROR_CAP_DEG = 5.0


def controller_features(cls, K, aoi_c, aoi_a, x_hat, theta_last, u, ser):
    """Feature matrix with one row per plant."""
    deg = np.rad2deg
    gain = np.abs(K[:, 2])
    change = deg(np.abs(np.sum(K * x_hat, axis=1) - u) / gain)
    return np.column_stack([
        np.log(aoi_c), np.log(aoi_a), deg(np.abs(x_hat[:, 2] - theta_last)),
        deg(np.abs(x_hat[:, 2])), deg(np.abs(x_hat[:, 3])), change,
        np.log1p(ser), cls == 0, cls == 1, cls == 2]).astype(float)


def command_error_deg(K, x, x_hat):
    """Training target: command error divided by the angle gain, in degrees, capped."""
    error = np.rad2deg(np.abs(np.sum(K * (x - x_hat), axis=1)) / np.abs(K[:, 2]))
    return np.minimum(error, ERROR_CAP_DEG)


class ErrorModel:
    """Fully connected network with tanh layers and one linear output."""

    def __init__(self, sizes, rng):
        self.weights = [rng.normal(0, np.sqrt(1 / a), (a, b))
                        for a, b in zip(sizes[:-1], sizes[1:])]
        self.biases = [np.zeros(b) for b in sizes[1:]]
        self.x_mean, self.x_std = np.zeros(sizes[0]), np.ones(sizes[0])
        self.y_mean, self.y_std = 0.0, 1.0

    @property
    def parameters(self):
        return self.weights + self.biases

    def fit_scaling(self, x, y):
        self.x_mean, self.x_std = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-8)
        self.y_mean, self.y_std = float(y.mean()), max(float(y.std()), 1e-8)

    def _forward(self, x):
        layers = [(x - self.x_mean) / self.x_std]
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = layers[-1] @ w + b
            layers.append(z if i == len(self.weights) - 1 else np.tanh(z))
        return layers

    def predict(self, x):
        """Predicted command error in degrees, never negative."""
        return np.maximum(self._forward(x)[-1][:, 0] * self.y_std + self.y_mean, 0.0)

    def loss_and_gradients(self, x, y):
        """Mean squared error in scaled units, with gradients by backpropagation."""
        layers = self._forward(x)
        residual = layers[-1][:, 0] - (y - self.y_mean) / self.y_std
        delta = (2 * residual / len(y))[:, None]
        grad_w, grad_b = [], []
        for i in reversed(range(len(self.weights))):
            grad_w.append(layers[i].T @ delta)
            grad_b.append(delta.sum(axis=0))
            if i:
                delta = (delta @ self.weights[i].T) * (1 - layers[i] ** 2)
        return float(np.mean(residual**2)), grad_w[::-1] + grad_b[::-1]

    def save(self, path):
        arrays = {f"w{i}": w for i, w in enumerate(self.weights)}
        arrays |= {f"b{i}": b for i, b in enumerate(self.biases)}
        np.savez(path, x_mean=self.x_mean, x_std=self.x_std, y_mean=self.y_mean,
                 y_std=self.y_std, **arrays)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            model = cls.__new__(cls)
            n = sum(name.startswith("w") for name in data.files)
            model.weights = [data[f"w{i}"] for i in range(n)]
            model.biases = [data[f"b{i}"] for i in range(n)]
            model.x_mean, model.x_std = data["x_mean"], data["x_std"]
            model.y_mean, model.y_std = float(data["y_mean"]), float(data["y_std"])
        return model


@dataclass(frozen=True)
class LearnedPull:
    """Pull rule used by the simulator."""

    model: ErrorModel
    threshold_deg: float

    def priority(self, features):
        """Above 1 means pull. The scale matches the push priority of Eq. (13)."""
        return self.model.predict(features) / self.threshold_deg


def train(x, y, x_val, y_val, *, hidden=(64, 64), epochs=30, batch=1024, lr=2e-3,
          patience=5, seed=0):
    """Fit with Adam and a decaying step size, and keep the weights that did best on the validation runs."""
    rng = np.random.default_rng(seed)
    model = ErrorModel((x.shape[1], *hidden, 1), rng)
    model.fit_scaling(x, y)
    first = [np.zeros_like(p) for p in model.parameters]
    second = [np.zeros_like(p) for p in model.parameters]
    best, best_loss, stale, step, history = None, np.inf, 0, 0, []
    for epoch in range(1, epochs + 1):
        order, total = rng.permutation(len(y)), 0.0
        rate = lr * 0.5 * (1 + np.cos(np.pi * (epoch - 1) / epochs))
        for start in range(0, len(y), batch):
            idx = order[start:start + batch]
            loss, grads = model.loss_and_gradients(x[idx], y[idx])
            total += loss * len(idx)
            step += 1
            for p, g, m, v in zip(model.parameters, grads, first, second):
                m += 0.1 * (g - m)
                v += 0.001 * (g * g - v)
                p -= rate * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
        val_loss, _ = model.loss_and_gradients(x_val, y_val)
        history.append({"epoch": epoch, "train_loss": total / len(y), "val_loss": val_loss})
        if val_loss < best_loss:
            best, best_loss, stale = [p.copy() for p in model.parameters], val_loss, 0
        else:
            stale += 1
            if stale >= patience:
                break
    for p, saved in zip(model.parameters, best):
        p[...] = saved
    return model, history


class AgeTable:
    """Reference predictor: mean error for each plant class and measurement age."""

    def __init__(self, x, y, max_age=100):
        self.max_age = max_age
        cls, age = self._key(x)
        total, count = np.zeros((3, max_age + 1)), np.zeros((3, max_age + 1))
        np.add.at(total, (cls, age), y)
        np.add.at(count, (cls, age), 1)
        self.table = np.where(count > 0, total / np.maximum(count, 1), y.mean())

    def _key(self, x):
        age = np.rint(np.exp(x[:, 0])).astype(int)
        return np.argmax(x[:, 7:10], axis=1), np.minimum(age, self.max_age)

    def predict(self, x):
        return self.table[self._key(x)]


def regression_scores(y, prediction):
    residual = y - prediction
    return {"mae_deg": float(np.mean(np.abs(residual))),
            "rmse_deg": float(np.sqrt(np.mean(residual**2))),
            "r2": float(1 - np.sum(residual**2) / np.sum((y - y.mean()) ** 2))}
