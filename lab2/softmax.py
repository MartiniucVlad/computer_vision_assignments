import torch
import pickle
import numpy as np


class SoftmaxClassifier:
    def __init__(self, input_size, num_classes):
        '''
        :param input_size: H * W * 3 + 1
        :param num_classes:
        '''
        self.input_size = input_size
        self.num_classes = num_classes
        self.W = None
        self.initialize()

    def initialize(self):
        self.W = torch.randn(self.input_size + 1, self.num_classes) * 0.001
        self.W.requires_grad = True

    def log_softmax(self, x):
        return x - torch.log(torch.exp(x).sum(dim=1, keepdim=True))

    def cross_entropy_loss(self, log_probs, y):
        N = log_probs.shape[0]
        return -log_probs[range(N), y].mean()

    def fit(self, X_train, y_train, lr=0.05, reg=0.0, epochs=32, bs=32):
        for epoch in range(epochs):
            for ii in range((X_train.shape[0] - 1) // bs + 1):
                start_idx = ii * bs
                end_idx = start_idx + bs

                xb = X_train[start_idx:end_idx]
                yb = y_train[start_idx:end_idx]

                pred = self.predict_proba(xb)

                # FIX 1: Convert to .long() for indexing
                loss = self.cross_entropy_loss(pred, torch.from_numpy(yb).long())

                # FIX 2: Add L2 Regularization (rho)
                loss += 0.5 * reg * torch.sum(self.W ** 2)

                loss.backward()

                with torch.no_grad():
                    self.W = self.W - self.W.grad * lr
                    self.W.requires_grad = True

    def predict(self, X):
        '''
        this will just return the predicted class label.
         So you just need to compute the dot product
          and take the argmax of the result.
        '''
        N = X.shape[0]
        X_bias = np.hstack([X, np.ones((N, 1))])
        X_tensor = torch.from_numpy(X_bias).float()
        with torch.no_grad():
            scores = X_tensor @ self.W
            predictions = torch.max(scores, 1)[1]

        return predictions.numpy()

    def predict_proba(self, X):
        '''
        this will return the class probabilities.
         So after computing the dot product, you also need to apply the softmax function
         on the result to normalize it to a probability distribution.
        '''
        N = X.shape[0]
        X_bias = np.hstack([X, np.ones((N, 1))])
        X_tensor = torch.from_numpy(X_bias).float()
        scores = X_tensor @ self.W

        return self.log_softmax(scores)

    def save(self, path):
        """Dump the weight matrix W to the given file path."""
        with open(path, 'wb') as f:
            pickle.dump(self.W.detach().numpy(), f)

    def load(self, path):
        """Load the weight matrix W from the given file path."""
        with open(path, 'rb') as f:
            W_np = pickle.load(f)
        self.W = torch.from_numpy(W_np).float()
        self.W.requires_grad_(True)
