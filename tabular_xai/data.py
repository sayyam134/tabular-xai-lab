import numpy as np
from sklearn.model_selection import train_test_split

FEATURES = ("signal_a", "signal_b", "signal_c", "proxy_a", "noise_a", "noise_b")


def make_data(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, len(FEATURES)))
    a, b, c = x[:, :3].T
    x[:, 3] = a + rng.normal(0, 0.2, n)
    score = 1.4 * a + 1.7 * b * c + 0.65 * (c**2 - 1) + rng.normal(0, 0.65, n)
    return x, (score > 0).astype(np.int64)


def split_data(x: np.ndarray, y: np.ndarray, seed: int) -> list[np.ndarray]:
    return train_test_split(x, y, test_size=0.25, stratify=y, random_state=seed)
