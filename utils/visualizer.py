# Visualization utilities
"""Small helpers to visualize embeddings or simple metrics. Uses matplotlib
and keeps styling default.
"""
import matplotlib.pyplot as plt
import numpy as np


def plot_embeddings(X: np.ndarray, labels=None, title: str = None):
    plt.figure(figsize=(6, 4))
    if X.shape[1] > 2:
        # reduce dimension
        from sklearn.decomposition import PCA
        Xp = PCA(n_components=2).fit_transform(X)
    else:
        Xp = X
    plt.scatter(Xp[:, 0], Xp[:, 1], c=(labels if labels is not None else None))
    if title:
        plt.title(title)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    X = np.random.randn(100, 8)
    plot_embeddings(X, None)