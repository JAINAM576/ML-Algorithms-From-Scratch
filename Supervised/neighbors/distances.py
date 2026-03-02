import numpy as np 
def euclidean_distance(X1, X2):
    X1 = np.asarray(X1)
    X2 = np.asarray(X2)

    if X1.shape[1] != X2.shape[1]:
        raise ValueError("Feature dimensions must match")

    n1 = X1.shape[0]
    n2 = X2.shape[0]

    distances = np.zeros((n1, n2))

    for i in range(n1):
        for j in range(n2):
            distances[i, j] = np.sqrt(np.sum((X1[i] - X2[j]) ** 2))

    return distances

def manhattan_distance(X1, X2):
    X1 = np.asarray(X1)
    X2 = np.asarray(X2)

    if X1.shape[1] != X2.shape[1]:
        raise ValueError("Feature dimensions must match")

    n1 = X1.shape[0]
    n2 = X2.shape[0]

    distances = np.zeros((n1, n2))

    for i in range(n1):
        for j in range(n2):
            distances[i, j] = np.sum(np.abs(X1[i] - X2[j]))

    return distances

def minkowski_distance(X1, X2, p=2):
    if p <= 0:
        raise ValueError("p must be positive")

    X1 = np.asarray(X1)
    X2 = np.asarray(X2)

    if X1.shape[1] != X2.shape[1]:
        raise ValueError("Feature dimensions must match")

    n1 = X1.shape[0]
    n2 = X2.shape[0]

    distances = np.zeros((n1, n2))

    for i in range(n1):
        for j in range(n2):
            distances[i, j] = np.sum(np.abs(X1[i] - X2[j]) ** p) ** (1 / p)

    return distances
