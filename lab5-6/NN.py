import json
import os
import numpy as np

CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

# ----------------------------------------------------------------------------
# Дані
# ----------------------------------------------------------------------------
def load_fashion_mnist(n_train=10000, n_val=5000, seed=42, cache="fashion_mnist.npz"):
    if os.path.exists(cache):
        d = np.load(cache)
        X, y = d["X"], d["y"]
    else:
        from sklearn.datasets import fetch_openml
        ds = fetch_openml("Fashion-MNIST", version=1, as_frame=False)
        X, y = ds.data.astype(np.uint8), ds.target.astype(np.int64)
        np.savez_compressed(cache, X=X, y=y)

    X = X[:60000].astype(np.float64) / 255.0
    y = y[:60000].astype(np.int64)

    idx = np.random.default_rng(seed).permutation(len(X))
    tr, va = idx[:n_train], idx[n_train:n_train + n_val]
    return X[tr], y[tr], X[va], y[va]


# ----------------------------------------------------------------------------
# Нейронна мережа
# ----------------------------------------------------------------------------
class NeuralNetwork:
    def __init__(self, layer_sizes, init="he", seed=0, dropout=0.0,
                 l1=0.0, l2=0.0, weight_clip=None, grad_clip=None):
        self.layer_sizes = [int(s) for s in layer_sizes]
        self.num_layers = len(self.layer_sizes) - 1
        self.init = init
        self.seed = seed

        self.dropout = dropout
        self.l1 = l1
        self.l2 = l2
        self.weight_clip = weight_clip
        self.grad_clip = grad_clip

        self.weights, self.biases = self._init_params()
        # копія початкових ваг — для порівняння розподілів до/після навчання
        self.initial_weights = [W.copy() for W in self.weights]

        # окремий генератор для dropout (щоб не впливав на ініціалізацію)
        self._drop_rng = np.random.default_rng(seed + 1)

        self.activations, self.z_values, self.masks = [], [], []

    # ---------------- ініціалізація ----------------
    def _init_params(self):
        rng = np.random.default_rng(self.seed)
        weights, biases = [], []
        for n_in, n_out in zip(self.layer_sizes[:-1], self.layer_sizes[1:]):
            if self.init == "he":                      # N(0, 2/n_in)
                W = rng.normal(0.0, np.sqrt(2.0 / n_in), size=(n_in, n_out))
            elif self.init == "xavier":                # U(-a, a), a = sqrt(6/(n_in+n_out))
                a = np.sqrt(6.0 / (n_in + n_out))
                W = rng.uniform(-a, a, size=(n_in, n_out))
            else:
                raise ValueError(f"Невідомий метод ініціалізації: {self.init}")
            weights.append(W)
            biases.append(np.zeros(n_out))
        return weights, biases

    # ---------------- прямий прохід ----------------
    def forward(self, X, training=False):
        self.activations = [X]
        self.z_values = []
        self.masks = []

        A = X
        for W, b in zip(self.weights[:-1], self.biases[:-1]):
            Z = A @ W + b
            A = np.maximum(0.0, Z)                     # ReLU
            self.z_values.append(Z)

            if training and self.dropout > 0.0:        # inverted dropout
                keep = 1.0 - self.dropout
                M = (self._drop_rng.random(A.shape) < keep) / keep
                A = A * M
                self.masks.append(M)
            else:
                self.masks.append(None)
            self.activations.append(A)

        Z = A @ self.weights[-1] + self.biases[-1]     # логіти
        self.z_values.append(Z)

        Z = Z - np.max(Z, axis=1, keepdims=True)       # чисельна стабільність softmax
        exp_Z = np.exp(Z)
        P = exp_Z / np.sum(exp_Z, axis=1, keepdims=True)
        self.activations.append(P)
        return P

    # ---------------- функція втрат ----------------
    @staticmethod
    def cross_entropy(P, y_true):
        n = y_true.shape[0]
        return float(-np.mean(np.log(np.clip(P[np.arange(n), y_true], 1e-12, None))))

    def reg_loss(self):
        r = 0.0
        if self.l1:
            r += self.l1 * sum(np.abs(W).sum() for W in self.weights)
        if self.l2:
            r += 0.5 * self.l2 * sum((W ** 2).sum() for W in self.weights)
        return float(r)

    def total_loss(self, P, y_true):
        return self.cross_entropy(P, y_true) + self.reg_loss()

    # ---------------- зворотне поширення ----------------
    def backward(self, y_true):
        n = y_true.shape[0]
        grads_W = [None] * self.num_layers
        grads_b = [None] * self.num_layers

        # Softmax + Cross-Entropy: dL/dZ = (P - Y) / N
        delta = self.activations[-1].copy()
        delta[np.arange(n), y_true] -= 1.0
        delta /= n

        for l in reversed(range(self.num_layers)):
            A_prev = self.activations[l]

            gW = A_prev.T @ delta
            if self.l2:
                gW += self.l2 * self.weights[l]
            if self.l1:
                gW += self.l1 * np.sign(self.weights[l])   # субградієнт: sign(0) = 0
            grads_W[l] = gW
            grads_b[l] = np.sum(delta, axis=0)

            if l > 0:
                delta = delta @ self.weights[l].T
                if self.masks[l - 1] is not None:           # dropout-маска
                    delta = delta * self.masks[l - 1]
                delta = delta * (self.z_values[l - 1] > 0)  # ReLU'
        return grads_W, grads_b

    # ---------------- навчання ----------------
    def fit(self, X, y, X_val, y_val, epochs=30, lr=0.1, batch_size=128, seed=0, verbose=True):
        rng = np.random.default_rng(seed)
        n = X.shape[0]
        h = {k: [] for k in ["train_loss", "val_loss", "train_acc", "val_acc"]}
        h["step_loss"], h["grad_norm"], h["clipped"] = [], [], []

        for epoch in range(epochs):
            perm = rng.permutation(n)                       # перемішування
            for s in range(0, n, batch_size):               # міні-батчі
                idx = perm[s:s + batch_size]
                Xb, yb = X[idx], y[idx]

                P = self.forward(Xb, training=True)         # forward
                h["step_loss"].append(self.cross_entropy(P, yb))   # loss
                gW, gb = self.backward(yb)                  # backward

                # глобальна L2-норма градієнта
                gnorm = float(np.sqrt(sum((g ** 2).sum() for g in gW + gb)))
                h["grad_norm"].append(gnorm)
                was_clipped = False
                if self.grad_clip is not None and gnorm > self.grad_clip:
                    scale = self.grad_clip / gnorm          # g * min(1, c/||g||)
                    gW = [g * scale for g in gW]
                    gb = [g * scale for g in gb]
                    was_clipped = True
                h["clipped"].append(was_clipped)

                for l in range(self.num_layers):            # SGD
                    self.weights[l] -= lr * gW[l]
                    self.biases[l] -= lr * gb[l]
                    if self.weight_clip is not None:
                        np.clip(self.weights[l], -self.weight_clip,
                                self.weight_clip, out=self.weights[l])

            tl, ta = self.evaluate(X, y)                    # оцінювання
            vl, va = self.evaluate(X_val, y_val)
            h["train_loss"].append(tl); h["train_acc"].append(ta)
            h["val_loss"].append(vl);   h["val_acc"].append(va)
            if verbose:
                print(f"epoch {epoch + 1:3d}/{epochs} | train loss {tl:.4f} acc {ta:.4f}"
                      f" | val loss {vl:.4f} acc {va:.4f}")
        return h

    # ---------------- інференс ----------------
    def predict_proba(self, X):
        return self.forward(X, training=False)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

    def evaluate(self, X, y, batch_size=5000):
        loss_sum, correct = 0.0, 0
        for s in range(0, X.shape[0], batch_size):
            P = self.forward(X[s:s + batch_size], training=False)
            yb = y[s:s + batch_size]
            loss_sum += self.cross_entropy(P, yb) * len(yb)
            correct += int(np.sum(np.argmax(P, axis=1) == yb))
        return loss_sum / X.shape[0], correct / X.shape[0]

    # ---------------- діагностика ----------------
    def dead_neurons(self, X):
        self.forward(X, training=False)
        out = []
        for l, Z in enumerate(self.z_values[:-1]):
            dead = int(np.sum(Z.max(axis=0) <= 0))
            total = Z.shape[1]
            out.append({"layer": l + 1, "dead": dead, "neurons": total,
                        "pct": 100.0 * dead / total})
        return out

    def hidden_weights(self, initial=False):
        src = self.initial_weights if initial else self.weights
        return np.concatenate([W.ravel() for W in src[:-1]])

    def sparsity(self, threshold=0.01):
        w = self.hidden_weights()
        return 100.0 * float(np.mean(np.abs(w) < threshold))

    def weights_at_bounds(self, c, tol=1e-9):
        w = self.hidden_weights()
        k = int(np.sum(np.abs(w) >= c - tol))
        return k, 100.0 * k / w.size

    # ---------------- збереження / відновлення ----------------
    def get_config(self):
        return {"layer_sizes": self.layer_sizes, "init": self.init, "seed": self.seed,
                "dropout": self.dropout, "l1": self.l1, "l2": self.l2,
                "weight_clip": self.weight_clip, "grad_clip": self.grad_clip}

    def save_weights(self, path):
        data = {f"W_{i}": W for i, W in enumerate(self.weights)}
        data.update({f"b_{i}": b for i, b in enumerate(self.biases)})
        data["layer_sizes"] = np.array(self.layer_sizes, dtype=np.int64)
        data["config"] = np.array(json.dumps(self.get_config()))
        np.savez(path, **data)

    def load_weights(self, path):
        data = np.load(path)
        saved_sizes = data["layer_sizes"].tolist()
        if saved_sizes != self.layer_sizes:
            raise ValueError(f"Архітектура не збігається: файл {saved_sizes}, "
                             f"мережа {self.layer_sizes}")
        self.weights = [data[f"W_{i}"].copy() for i in range(self.num_layers)]
        self.biases = [data[f"b_{i}"].copy() for i in range(self.num_layers)]
        return self

    @classmethod
    def from_file(cls, path):
        data = np.load(path)
        cfg = json.loads(str(data["config"]))
        net = cls(**cfg)
        return net.load_weights(path)


# ----------------------------------------------------------------------------
# Перевірка градієнтів
# ----------------------------------------------------------------------------
def gradient_check(net, X, y, n_checks=5, eps=1e-5, seed=0):
    assert net.dropout == 0.0, "Для gradient check вимкніть dropout"
    rng = np.random.default_rng(seed)

    def loss():
        return net.total_loss(net.forward(X, training=False), y)

    net.forward(X, training=True)
    gW, gb = net.backward(y)

    records = []
    for l in range(net.num_layers):
        for kind, params, grads in (("W", net.weights, gW), ("b", net.biases, gb)):
            P = params[l]
            for _ in range(n_checks):
                pos = tuple(int(rng.integers(0, s)) for s in P.shape)
                old = P[pos]
                P[pos] = old + eps; lp = loss()
                P[pos] = old - eps; lm = loss()
                P[pos] = old
                g_num = (lp - lm) / (2 * eps)
                g_ana = grads[l][pos]
                err = abs(g_ana - g_num) / max(1e-8, abs(g_ana) + abs(g_num))
                records.append({"param": f"{kind}{l + 1}{list(pos)}",
                                "analytic": g_ana, "numeric": g_num, "rel_error": err})
    return records


# ----------------------------------------------------------------------------
# Один експеримент
# ----------------------------------------------------------------------------
def run_experiment(name, data, layer_sizes, epochs=30, lr=0.1, batch_size=128, seed=0, train_seed=0, verbose=False, **reg):
    X_tr, y_tr, X_val, y_val = data
    net = NeuralNetwork(layer_sizes, seed=seed, **reg)
    hist = net.fit(X_tr, y_tr, X_val, y_val, epochs=epochs, lr=lr,
                   batch_size=batch_size, seed=train_seed, verbose=verbose)

    dead = net.dead_neurons(X_tr)                       # діагностика на тренувальній вибірці
    total_dead = sum(d["dead"] for d in dead)
    total_neurons = sum(d["neurons"] for d in dead)

    res = {
        "name": name,
        "reg": reg,
        "history": hist,
        "dead_layers": dead,
        "dead_pct": 100.0 * total_dead / total_neurons,
        "sparsity": net.sparsity(0.01),
        "val_acc": hist["val_acc"][-1],
        "val_loss": hist["val_loss"][-1],
        "train_acc": hist["train_acc"][-1],
        "train_loss": hist["train_loss"][-1],
        "weights": net.hidden_weights(),
        "init_weights": net.hidden_weights(initial=True),
        "mean_abs_w": float(np.mean(np.abs(net.hidden_weights()))),
        "at_bounds": None,
        "clipped_pct": None,
        "net": net,
    }
    if net.weight_clip is not None:
        res["at_bounds"] = net.weights_at_bounds(net.weight_clip)
    if net.grad_clip is not None:
        res["clipped_pct"] = 100.0 * float(np.mean(hist["clipped"]))
    return res