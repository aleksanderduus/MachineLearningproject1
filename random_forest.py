import numpy as np

from decision_tree_jogga import DecisionTree 



class RandomForest:
    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 5,
        criterion: str = "entropy",
        max_features: None | str = "sqrt",
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.criterion = criterion
        self.max_features = max_features
        self.trees: list[DecisionTree] | None = None

    def bootstrap_indices(self, n_samples: int) -> np.ndarray:
        return np.random.choice(n_samples, size=n_samples, replace=True)

    def train_single_tree(self, X_boot: np.ndarray, y_boot: np.ndarray) -> DecisionTree:
        tree = DecisionTree(
            max_depth=self.max_depth,
            criterion=self.criterion,
            max_features=self.max_features,
        )
        tree.fit(X_boot, y_boot)
        return tree

    def collect_predictions(self, X: np.ndarray) -> np.ndarray:
        preds = []
        for tree in self.trees:
            preds.append(tree.predict(X))
        return np.vstack(preds)

    def majority_vote(self, all_preds: np.ndarray) -> np.ndarray:
        n_samples = all_preds.shape[1]
        votes = np.empty(n_samples, dtype=all_preds.dtype)
        for i in range(n_samples):
            labels, counts = np.unique(all_preds[:, i], return_counts=True)
            votes[i] = labels[np.argmax(counts)]
        return votes

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X)
        y = np.asarray(y)

        n_samples = X.shape[0]
        if n_samples == 0:
            self.trees = []
            return self

        trees: list[DecisionTree] = []
        for _ in range(self.n_estimators):
            indices = self.bootstrap_indices(n_samples)
            X_boot, y_boot = X[indices], y[indices]
            tree = self.train_single_tree(X_boot, y_boot)
            trees.append(tree)

        self.trees = trees
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        all_preds = self.collect_predictions(X)
        return self.majority_vote(all_preds)


if __name__ == "__main__":
    # Test the RandomForest class on a synthetic dataset
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score

    seed = 0

    np.random.seed(seed)

    X, y = make_classification(
        n_samples=100, n_features=10, random_state=seed, n_classes=2
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.3, random_state=seed, shuffle=True
    )

    rf = RandomForest(
        n_estimators=20, max_depth=5, criterion="entropy", max_features="sqrt"
    )
    rf.fit(X_train, y_train)

    print(f"Training accuracy: {accuracy_score(y_train, rf.predict(X_train))}")
    print(f"Validation accuracy: {accuracy_score(y_val, rf.predict(X_val))}")
