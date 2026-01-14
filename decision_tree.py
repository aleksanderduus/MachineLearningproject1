import numpy as np
from typing import Self

def count(y: np.ndarray) -> np.ndarray:
    """
    Count unique values in y and return the proportions of each class sorted by label in ascending order.
    Example:
        count(np.array([3, 0, 0, 1, 1, 1, 2, 2, 2, 2])) -> np.array([0.2, 0.3, 0.4, 0.1])
    """
    if len(y) == 0:
        return np.array([])
    labels, counts = np.unique(y, return_counts=True)
    probs = counts / len(y)
    return probs
 
   


def gini_index(y: np.ndarray) -> float:
    """
    Return the Gini Index of a given NumPy array y.
    The forumla for the Gini Index is 1 - sum(probs^2), where probs are the proportions of each class in y.
    Example:
        gini_index(np.array([1, 1, 2, 2, 3, 3, 4, 4])) -> 0.75
    """
    probs = count(y)
    return 1.0 - np.sum(probs ** 2)
    


def entropy(y: np.ndarray) -> float:
    """
    Return the entropy of a given NumPy array y.
    """
    if len(y) == 0:
        return 0.0
    probs = count(y)
    return -np.sum(probs * np.log2(probs))

    

def split(x: np.ndarray, value: float) -> np.ndarray:
    """
    Return a boolean mask for the elements of x satisfying x <= value.
    Example:
        split(np.array([1, 2, 3, 4, 5, 2]), 3) -> np.array([True, True, True, False, False, True])
    """
    return x <= value
    


def most_common(y: np.ndarray) -> int:
    """
    Return the most common element in y.
    Example:
        most_common(np.array([1, 2, 2, 3, 3, 3, 4, 4, 4, 4])) -> 4
    """
    if len(y) == 0:
        return None
    labels, counts = np.unique(y, return_counts=True)
    return labels[np.argmax(counts)]


class Node:
    """
    A class to represent a node in a decision tree.
    If value != None, then it is a leaf node and predicts that value, otherwise it is an internal node (or root).
    The attribute feature is the index of the feature to split on, threshold is the value to split at,
    and left and right are the left and right child nodes.
    """

    def __init__(
        self,
        feature: int = 0,
        threshold: float = 0.0,
        left: int | Self | None = None,
        right: int | Self | None = None,
        value: int | None = None,
    ) -> None:
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value

    def is_leaf(self) -> bool:
        # Return True iff the node is a leaf node
        return self.value is not None


class DecisionTree:
    def __init__(
        self,
        max_depth: int | None = None,
        criterion: str = "entropy",
        max_features: str | int | None = None,
    ) -> None:
        self.root = None
        self.criterion = criterion
        self.max_depth = max_depth
        self.max_features = max_features

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ):
        """
        This functions learns a decision tree given (continuous) features X and (integer) labels y.
        """
        self.root = self.build_tree(X, y, depth=0)

    
    def build_tree(self, X: np.ndarray, y: np.ndarray, depth: int) -> Node:
        #If all labels are the same → leaf
        if len(set(y)) == 1:
            return Node(value=y[0])

        #If all feature rows are identical, return leaf with most common label
        if np.all(X == X[0, :]):
            return Node(value=most_common(y))

        #If max depth reached, return leaf
        if self.max_depth is not None and depth >= self.max_depth:
            return Node(value=most_common(y))

        #Otherwise, try to split
        feature, threshold = self.find_best_split(X, y)
        if feature is None:  # No valid split found
            return Node(value=most_common(y))
        
        #Mask decides what samples/observations go to the left side of the treshold
        mask = split(X[:, feature], threshold) 
        left = self.build_tree(X[mask], y[mask], depth + 1)
        right = self.build_tree(X[mask==False], y[mask==False], depth + 1)

        return Node(feature=feature, threshold=threshold, left=left, right=right)

    
    def get_impurity_func(self):
        if self.criterion == 'entropy':
            return entropy
        elif self.criterion == 'gini':
            return gini_index
        else:
            raise ValueError(f"Unknown criterion: {self.criterion}")        

    def get_candidate_thresholds(self, feature_values: np.ndarray) -> float:
        values = np.unique(feature_values)
        if len(values) == 1:
            return np.array([])
        return (values[:-1] + values[1:]) / 2

    def is_valid_split(self, mask: np.ndarray, n_samples: int) -> bool:
        return mask.sum() != 0 and mask.sum() != n_samples

    def calculate_gain(self, y: np.ndarray, left_y: np.ndarray, right_y: np.ndarray, impurity_func) -> float:
        n_samples = len(y)
        n_left, n_right = len(left_y), len(right_y)
        parent_impurity = impurity_func(y)
        
        child_impurity = (
            (n_left / n_samples) * impurity_func(left_y)
            + (n_right / n_samples) * impurity_func(right_y)
        )   
        return parent_impurity - child_impurity


    def find_best_split(self, X: np.ndarray, y: np.ndarray):
        """Choose feature and threshold that maximizes information gain (ID3)."""
        best_gain = -1
        best_feature, best_threshold = None, None

        impurity_func = self.get_impurity_func()
        n_samples, n_features = X.shape

        if self.max_features is None:
            features = range(n_features)
        elif self.max_features == "sqrt":
            m = max(1,int(np.sqrt(n_features)))
            features = np.random.choice(n_features, m, replace=False)
        elif self.max_features == "log2":
            m = max(1,int(np.log2(n_features)))
            features = np.random.choice(n_features, m, replace=False)
        elif isinstance(self.max_features, int):
            m = min(self.max_features, n_features)
            features = np.random.choice(n_features, m, replace=False)
        else:
            raise ValueError("Invalid max_features value")


        for feature in features:
            thresholds = self.get_candidate_thresholds(X[:, feature])
            for threshold in thresholds:
                mask = split(X[:, feature], threshold)
                if not self.is_valid_split(mask, n_samples):
                    continue

                left_y, right_y = y[mask], y[mask==False]
                gain = self.calculate_gain(y, left_y, right_y, impurity_func)

                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature
                    best_threshold = threshold

        return best_feature, best_threshold


    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Given a NumPy array X of features, return a NumPy array of predicted integer labels.
        """
        predictions = []
        for i in range(len(X)):
            x = X[i]
            pred = self.predict_single(x, self.root)
            predictions.append(pred)
        return np.array(predictions)
    
    def predict_single(self, x: np.ndarray, node: Node) -> int:
        """
        Traverse the tree for one sample x until reaching a leaf node.
        """
        # If node is a leaf, return its value
        if node.is_leaf():
            return node.value

        # Decide whether to go left or right
        if x[node.feature] <= node.threshold:
            return self.predict_single(x, node.left)
        else:
            return self.predict_single(x, node.right)

if __name__ == "__main__":
    # Test the DecisionTree class on a synthetic dataset
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score

    seed = 2

    np.random.seed(seed)

    X, y = make_classification(
        n_samples=100, n_features=10, random_state=seed, n_classes=2
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.3, random_state=seed, shuffle=True
    )

    # Expect the training accuracy to be 1.0 when max_depth=None
    rf = DecisionTree(max_depth=None, criterion="entropy")
    #rf = DecisionTree(max_depth=None, criterion="gini_index")
    rf.fit(X_train, y_train)

    print(f"Training accuracy: {accuracy_score(y_train, rf.predict(X_train))}")
    print(f"Validation accuracy: {accuracy_score(y_val, rf.predict(X_val))}")


