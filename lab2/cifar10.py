import pickle
import numpy as np
import os


def load_batch(filepath):
    with open(filepath, "rb") as f:
        batch = pickle.load(f, encoding="bytes")
    # Raw data: shape (N, 3072) — flat R/G/B channels
    data = batch[b"data"]  # (N, 3072)
    labels = batch[b"labels"]  # list of N ints

    # Reshape to (N, 3, 32, 32): 3 channels, each 32x32
    data = data.reshape(-1, 3, 32, 32)

    # Transpose to (N, 32, 32, 3): HWC / RGB ordering
    data = data.transpose(0, 2, 3, 1)

    return data.astype(np.uint8), np.array(labels, dtype=np.int64)


def load_cifar10(data_dir="cifar-10-batches-py"):

    # Load the 5 training batches
    train_images, train_labels = [], []
    for i in range(1, 6):
        path = os.path.join(data_dir, f"data_batch_{i}")
        imgs, lbls = load_batch(path)
        train_images.append(imgs)
        train_labels.append(lbls)

    X_train = np.concatenate(train_images, axis=0)  # (50000, 32, 32, 3)
    y_train = np.concatenate(train_labels, axis=0)  # (50000,)

    # Load the test batch
    X_test, y_test = load_batch(os.path.join(data_dir, "test_batch"))

    return X_train, y_train, X_test, y_test


if __name__ == "__main__":
    X_train, y_train, X_test, y_test = load_cifar10()

    print("X_train shape:", X_train.shape)   # (50000, 32, 32, 3)
    print("y_train shape:", y_train.shape)   # (50000,)
    print("X_test  shape:", X_test.shape)    # (10000, 32, 32, 3)
    print("y_test  shape:", y_test.shape)    # (10000,)
    print("dtype  :", X_train.dtype)         # uint8
    print("value range: [{}, {}]".format(X_train.min(), X_train.max()))
