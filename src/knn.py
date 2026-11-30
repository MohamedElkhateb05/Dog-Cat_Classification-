import numpy as np


def standardize_features(X_train, X_other):
    """Fit standardization on TRAIN and apply it to another split."""
    X_train = np.asarray(X_train, dtype=np.float32)
    X_other = np.asarray(X_other, dtype=np.float32)

    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1.0

    X_train_scaled = (X_train - mean) / std
    X_other_scaled = (X_other - mean) / std

    return X_train_scaled, X_other_scaled


def pairwise_distances(X_train, X_query, metric="euclidean", batch_size=128):
    """Compute query-to-training distances with vectorized NumPy operations."""
    X_train = np.asarray(X_train, dtype=np.float32)
    X_query = np.asarray(X_query, dtype=np.float32)

    if metric not in ("euclidean", "cosine"):
        raise ValueError("metric must be 'euclidean' or 'cosine'")

    distances = np.empty((len(X_query), len(X_train)), dtype=np.float32)
    train_squared_norms = np.sum(X_train * X_train, axis=1)

    if metric == "cosine":
        train_norms = np.sqrt(train_squared_norms)
        train_unit = X_train / np.maximum(train_norms[:, None], 1e-12)

    for start in range(0, len(X_query), batch_size):
        end = min(start + batch_size, len(X_query))
        query_batch = X_query[start:end]

        if metric == "euclidean":
            query_squared_norms = np.sum(
                query_batch * query_batch, axis=1, keepdims=True
            )
            batch_distances = (
                query_squared_norms
                + train_squared_norms[None, :]
                - 2.0 * (query_batch @ X_train.T)
            )
            np.maximum(batch_distances, 0.0, out=batch_distances)
            np.sqrt(batch_distances, out=batch_distances)
            distances[start:end] = batch_distances
        else:
            query_norms = np.linalg.norm(
                query_batch, axis=1, keepdims=True
            )
            query_unit = query_batch / np.maximum(query_norms, 1e-12)
            similarities = query_unit @ train_unit.T
            distances[start:end] = 1.0 - similarities

    return distances


def predict_from_distances(distance_matrix, y_train, k=1):
    """Predict with uniform voting; ties are resolved by the nearest neighbor."""
    y_train = np.asarray(y_train)

    if k < 1 or k > len(y_train):
        raise ValueError("k must be between 1 and the number of training samples")

    predictions = []

    for row in distance_matrix:
        nearest_indices = np.argsort(row)[:k]
        nearest_labels = y_train[nearest_indices]

        labels, counts = np.unique(nearest_labels, return_counts=True)
        tied_labels = labels[counts == counts.max()]

        if len(tied_labels) == 1:
            prediction = tied_labels[0]
        else:
            tied_label_set = set(tied_labels.tolist())
            prediction = next(
                y_train[index]
                for index in nearest_indices
                if y_train[index] in tied_label_set
            )

        predictions.append(prediction)

    return np.asarray(predictions)


def accuracy_score(y_true, y_pred):
    """Compute classification accuracy."""
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def classification_metrics(y_true, y_pred):
    """Return accuracy, macro-F1, class labels, and the confusion matrix."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = np.unique(np.concatenate((y_true, y_pred)))

    true_indices = np.searchsorted(labels, y_true)
    pred_indices = np.searchsorted(labels, y_pred)

    confusion = np.zeros((len(labels), len(labels)), dtype=np.int64)
    np.add.at(confusion, (true_indices, pred_indices), 1)

    true_positive = np.diag(confusion).astype(np.float64)
    actual_count = confusion.sum(axis=1)
    predicted_count = confusion.sum(axis=0)

    precision = np.divide(
        true_positive,
        predicted_count,
        out=np.zeros_like(true_positive),
        where=predicted_count != 0,
    )
    recall = np.divide(
        true_positive,
        actual_count,
        out=np.zeros_like(true_positive),
        where=actual_count != 0,
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) != 0,
    )

    accuracy = float(true_positive.sum() / confusion.sum())
    macro_f1 = float(f1.mean())

    return accuracy, macro_f1, labels, confusion
