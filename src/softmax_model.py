"""NumPy Softmax Regression core for the CSC311 project.

This module intentionally accepts an already-preprocessed numeric feature
matrix. Feature construction, scaling, hyperparameter tuning, and evaluation
remain separate from the model implementation.

Typical reporting usage after the teammate has scaled the relevant features::

    model.fit(X_train, y_train, verbose=True, print_every=100)
    train_results = model.evaluate(X_train, y_train, split_name="Training")
    validation_results = model.evaluate(
        X_validation, y_validation, split_name="Validation"
    )

Call ``evaluate`` on the held-out test set only after the configuration has
been selected and locked.
"""

from __future__ import annotations

import numpy as np


def _as_finite_float_array(values, name: str) -> np.ndarray:
    """Convert an array-like input to finite floating-point values."""
    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must contain numeric values.") from error

    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")
    return array


def stable_softmax(logits) -> np.ndarray:
    """Return row-wise Softmax probabilities without exponential overflow."""
    logits_array = _as_finite_float_array(logits, "logits")
    if logits_array.ndim != 2:
        raise ValueError("logits must be a two-dimensional array.")
    if logits_array.shape[0] == 0 or logits_array.shape[1] == 0:
        raise ValueError("logits must contain at least one row and one class.")

    shifted_logits = logits_array - np.max(
        logits_array, axis=1, keepdims=True
    )
    exponentials = np.exp(shifted_logits)
    return exponentials / np.sum(exponentials, axis=1, keepdims=True)


def softmax_loss_and_gradient(
    X,
    y_one_hot,
    weights,
    bias,
    l2_strength: float = 0.0,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute regularized cross-entropy and gradients for one full batch.

    The objective is the mean multiclass cross-entropy plus
    ``l2_strength / 2 * ||weights||_F^2``. The bias is not regularized.
    """
    X_array = _as_finite_float_array(X, "X")
    target_array = _as_finite_float_array(y_one_hot, "y_one_hot")
    weight_array = _as_finite_float_array(weights, "weights")
    bias_array = _as_finite_float_array(bias, "bias")

    if X_array.ndim != 2 or X_array.shape[0] == 0:
        raise ValueError("X must be a non-empty two-dimensional array.")
    if target_array.ndim != 2:
        raise ValueError("y_one_hot must be a two-dimensional array.")
    if weight_array.ndim != 2:
        raise ValueError("weights must be a two-dimensional array.")
    if bias_array.ndim != 1:
        raise ValueError("bias must be a one-dimensional array.")

    n_samples, n_features = X_array.shape
    if target_array.shape[0] != n_samples:
        raise ValueError("X and y_one_hot must have the same sample count.")
    n_classes = target_array.shape[1]
    if n_classes == 0:
        raise ValueError("y_one_hot must contain at least one class.")
    if weight_array.shape != (n_features, n_classes):
        raise ValueError(
            "weights must have shape (n_features, n_classes)."
        )
    if bias_array.shape != (n_classes,):
        raise ValueError("bias must have shape (n_classes,).")
    if np.any(target_array < 0) or not np.allclose(
        np.sum(target_array, axis=1), 1.0
    ):
        raise ValueError("each y_one_hot row must be a probability vector.")
    if not np.isfinite(l2_strength) or l2_strength < 0:
        raise ValueError("l2_strength must be a finite non-negative number.")

    with np.errstate(over="ignore", invalid="ignore"):
        logits = X_array @ weight_array + bias_array
    if not np.all(np.isfinite(logits)):
        raise FloatingPointError(
            "logits became non-finite; reduce feature magnitude or parameter size."
        )

    shifted_logits = logits - np.max(logits, axis=1, keepdims=True)
    log_normalizer = np.log(
        np.sum(np.exp(shifted_logits), axis=1, keepdims=True)
    )
    log_probabilities = shifted_logits - log_normalizer
    probabilities = np.exp(log_probabilities)

    cross_entropy = -np.sum(target_array * log_probabilities) / n_samples
    if l2_strength == 0.0:
        regularization = 0.0
    else:
        with np.errstate(over="ignore", invalid="ignore"):
            regularization = l2_strength * np.sum(weight_array**2) / 2.0
    loss = float(cross_entropy + regularization)

    probability_error = probabilities - target_array
    with np.errstate(over="ignore", invalid="ignore"):
        weight_gradient = (
            X_array.T @ probability_error / n_samples
            + l2_strength * weight_array
        )
    bias_gradient = np.mean(probability_error, axis=0)
    if (
        not np.isfinite(loss)
        or not np.all(np.isfinite(weight_gradient))
        or not np.all(np.isfinite(bias_gradient))
    ):
        raise FloatingPointError(
            "loss or gradient became non-finite; reduce the learning rate, "
            "regularization strength, or feature magnitude."
        )
    return loss, weight_gradient, bias_gradient


def relative_loss_improvement(
    previous_loss: float, current_loss: float
) -> float:
    """Return the proposal's scale-safe relative objective improvement."""
    if not np.isfinite(previous_loss) or not np.isfinite(current_loss):
        raise ValueError("loss values must be finite.")
    return float(
        (previous_loss - current_loss) / max(1.0, abs(previous_loss))
    )


def next_early_stopping_count(
    previous_loss: float,
    current_loss: float,
    current_count: int,
    tolerance: float,
) -> int:
    """Update the count of consecutive small non-negative improvements."""
    if (
        not isinstance(current_count, (int, np.integer))
        or isinstance(current_count, (bool, np.bool_))
        or current_count < 0
    ):
        raise ValueError("current_count must be a non-negative integer.")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be a finite non-negative number.")

    improvement = relative_loss_improvement(previous_loss, current_loss)
    if 0.0 <= improvement < tolerance:
        return int(current_count) + 1
    return 0


class SoftmaxRegression:
    """Multiclass linear classifier trained by full-batch gradient descent."""

    def __init__(
        self,
        learning_rate: float = 0.01,
        l2_strength: float = 0.0,
        max_iter: int = 3000,
        tolerance: float = 1e-6,
        patience: int = 20,
    ) -> None:
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be a finite positive number.")
        if not np.isfinite(l2_strength) or l2_strength < 0:
            raise ValueError("l2_strength must be a finite non-negative number.")
        if (
            not isinstance(max_iter, (int, np.integer))
            or isinstance(max_iter, (bool, np.bool_))
            or max_iter <= 0
        ):
            raise ValueError("max_iter must be a positive integer.")
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("tolerance must be a finite non-negative number.")
        if (
            not isinstance(patience, (int, np.integer))
            or isinstance(patience, (bool, np.bool_))
            or patience <= 0
        ):
            raise ValueError("patience must be a positive integer.")

        self.learning_rate = float(learning_rate)
        self.l2_strength = float(l2_strength)
        self.max_iter = int(max_iter)
        self.tolerance = float(tolerance)
        self.patience = int(patience)

    def fit(
        self,
        X,
        y,
        verbose: bool = False,
        print_every: int = 100,
    ) -> "SoftmaxRegression":
        """Fit weights and biases using deterministic full-batch updates.

        Set ``verbose=True`` to print the configuration, periodic optimization
        state, and final training summary. ``print_every`` controls the update
        interval used for progress lines.
        """
        if not isinstance(verbose, (bool, np.bool_)):
            raise ValueError("verbose must be a boolean.")
        if (
            not isinstance(print_every, (int, np.integer))
            or isinstance(print_every, (bool, np.bool_))
            or print_every <= 0
        ):
            raise ValueError("print_every must be a positive integer.")

        X_array = _as_finite_float_array(X, "X")
        if X_array.ndim != 2 or X_array.shape[0] == 0:
            raise ValueError("X must be a non-empty two-dimensional array.")
        if X_array.shape[1] == 0:
            raise ValueError("X must contain at least one feature.")

        label_array = np.asarray(y)
        if label_array.ndim != 1:
            raise ValueError("y must be a one-dimensional array.")
        if label_array.shape[0] != X_array.shape[0]:
            raise ValueError("X and y must have the same sample count.")
        if label_array.dtype.kind in "fc" and not np.all(
            np.isfinite(label_array)
        ):
            raise ValueError("y must not contain missing or non-finite labels.")
        if label_array.dtype.kind == "O" and any(
            label is None
            or (
                isinstance(label, (float, np.floating))
                and not np.isfinite(label)
            )
            for label in label_array
        ):
            raise ValueError("y must not contain missing or non-finite labels.")

        try:
            classes, encoded_labels = np.unique(
                label_array, return_inverse=True
            )
        except TypeError as error:
            raise ValueError("y labels must have mutually comparable types.") from error
        if classes.size < 2:
            raise ValueError("y must contain at least two classes.")

        n_samples, n_features = X_array.shape
        n_classes = classes.size
        one_hot_targets = np.zeros((n_samples, n_classes), dtype=float)
        one_hot_targets[np.arange(n_samples), encoded_labels] = 1.0

        weights = np.zeros((n_features, n_classes), dtype=float)
        bias = np.zeros(n_classes, dtype=float)
        loss, weight_gradient, bias_gradient = softmax_loss_and_gradient(
            X_array,
            one_hot_targets,
            weights,
            bias,
            self.l2_strength,
        )
        loss_history = [loss]
        relative_improvement_history = []
        small_improvement_count = 0

        self.converged_ = False
        self.stopping_reason_ = "max_iter"
        self.n_iter_ = 0

        if verbose:
            print("Softmax Training Configuration")
            print(
                f"learning_rate={self.learning_rate}, "
                f"l2_strength={self.l2_strength}, "
                f"max_iter={self.max_iter}, tolerance={self.tolerance}, "
                f"patience={self.patience}"
            )
            print(
                f"n_samples={n_samples}, n_features={n_features}, "
                f"n_classes={n_classes}"
            )
            print(f"iteration=0 loss={loss:.10f}")

        for iteration in range(1, self.max_iter + 1):
            updated_weights = weights - self.learning_rate * weight_gradient
            updated_bias = bias - self.learning_rate * bias_gradient
            (
                updated_loss,
                updated_weight_gradient,
                updated_bias_gradient,
            ) = softmax_loss_and_gradient(
                X_array,
                one_hot_targets,
                updated_weights,
                updated_bias,
                self.l2_strength,
            )

            loss_history.append(updated_loss)
            improvement = relative_loss_improvement(loss, updated_loss)
            relative_improvement_history.append(improvement)
            small_improvement_count = next_early_stopping_count(
                previous_loss=loss,
                current_loss=updated_loss,
                current_count=small_improvement_count,
                tolerance=self.tolerance,
            )
            weights = updated_weights
            bias = updated_bias
            loss = updated_loss
            weight_gradient = updated_weight_gradient
            bias_gradient = updated_bias_gradient
            self.n_iter_ = iteration

            should_stop = small_improvement_count >= self.patience
            if verbose and (
                iteration % print_every == 0
                or iteration == self.max_iter
                or should_stop
            ):
                print(
                    f"iteration={iteration} loss={updated_loss:.10f} "
                    f"relative_improvement={improvement:.3e} "
                    f"small_improvement_count={small_improvement_count}"
                )

            if should_stop:
                self.converged_ = True
                self.stopping_reason_ = "relative_loss_tolerance"
                break

        self.classes_ = classes
        self.weights_ = weights
        self.bias_ = bias
        self.loss_history_ = np.asarray(loss_history)
        self.relative_improvement_history_ = np.asarray(
            relative_improvement_history
        )
        self.early_stopping_count_ = small_improvement_count
        self.n_samples_fit_ = n_samples
        self.n_features_in_ = n_features
        if verbose:
            self.print_training_summary()
        return self

    def training_summary(self) -> dict:
        """Return hyperparameters and final optimization state for one run."""
        if not hasattr(self, "weights_"):
            raise RuntimeError("fit must be called before requesting a summary.")

        return {
            "learning_rate": self.learning_rate,
            "l2_strength": self.l2_strength,
            "max_iter": self.max_iter,
            "tolerance": self.tolerance,
            "patience": self.patience,
            "n_samples": self.n_samples_fit_,
            "n_features": self.n_features_in_,
            "n_classes": int(self.classes_.size),
            "classes": self.classes_.copy(),
            "weights_shape": self.weights_.shape,
            "bias_shape": self.bias_.shape,
            "weight_l2_norm": float(np.linalg.norm(self.weights_)),
            "weight_l2_norm_by_class": np.linalg.norm(
                self.weights_, axis=0
            ),
            "bias_l2_norm": float(np.linalg.norm(self.bias_)),
            "bias_values": self.bias_.copy(),
            "initial_loss": float(self.loss_history_[0]),
            "final_loss": float(self.loss_history_[-1]),
            "loss_reduction": float(
                self.loss_history_[0] - self.loss_history_[-1]
            ),
            "n_iter": self.n_iter_,
            "converged": self.converged_,
            "stopping_reason": self.stopping_reason_,
            "early_stopping_count": self.early_stopping_count_,
        }

    def print_training_summary(self) -> None:
        """Print a compact, readable summary for one fitted configuration."""
        summary = self.training_summary()
        print("Model Parameters")
        print(f"{'parameter':<28} value")
        print(f"{'learning_rate':<28} {summary['learning_rate']}")
        print(f"{'l2_strength':<28} {summary['l2_strength']}")
        print(f"{'max_iter':<28} {summary['max_iter']}")
        print(f"{'tolerance':<28} {summary['tolerance']}")
        print(f"{'patience':<28} {summary['patience']}")
        print(f"{'n_samples':<28} {summary['n_samples']}")
        print(f"{'n_features':<28} {summary['n_features']}")
        print(f"{'n_classes':<28} {summary['n_classes']}")
        print(f"{'weights_shape':<28} {summary['weights_shape']}")
        print(f"{'bias_shape':<28} {summary['bias_shape']}")

        print("Training Status")
        print(f"{'metric':<28} value")
        print(f"{'initial_loss':<28} {summary['initial_loss']:.10f}")
        print(f"{'final_loss':<28} {summary['final_loss']:.10f}")
        print(f"{'loss_reduction':<28} {summary['loss_reduction']:.10f}")
        print(f"{'n_iter':<28} {summary['n_iter']}")
        print(f"{'converged':<28} {summary['converged']}")
        print(f"{'stopping_reason':<28} {summary['stopping_reason']}")
        print(
            f"{'early_stopping_count':<28} "
            f"{summary['early_stopping_count']}"
        )
        print(f"{'weight_l2_norm':<28} {summary['weight_l2_norm']:.10f}")
        print(f"{'bias_l2_norm':<28} {summary['bias_l2_norm']:.10f}")

        print("Learned Parameters by Class")
        print(f"{'class':<20} {'weight_l2_norm':>16} {'bias':>16}")
        for class_index, label in enumerate(summary["classes"]):
            print(
                f"{str(label):<20} "
                f"{summary['weight_l2_norm_by_class'][class_index]:>16.10f} "
                f"{summary['bias_values'][class_index]:>16.10f}"
            )

    def _validated_prediction_features(self, X) -> np.ndarray:
        if not hasattr(self, "weights_"):
            raise RuntimeError("fit must be called before prediction.")

        X_array = _as_finite_float_array(X, "X")
        if X_array.ndim != 2:
            raise ValueError("X must be a two-dimensional array.")
        if X_array.shape[0] == 0:
            raise ValueError("X must contain at least one sample.")
        if X_array.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X must contain {self.n_features_in_} features per sample."
            )
        return X_array

    def decision_function(self, X) -> np.ndarray:
        """Return one unnormalized class score per sample and class."""
        X_array = self._validated_prediction_features(X)
        return X_array @ self.weights_ + self.bias_

    def predict_proba(self, X) -> np.ndarray:
        """Return stable class probabilities in ``classes_`` order."""
        return stable_softmax(self.decision_function(X))

    def predict(self, X) -> np.ndarray:
        """Return the highest-probability original label for each sample."""
        class_indices = np.argmax(self.decision_function(X), axis=1)
        return self.classes_[class_indices]

    def evaluate(
        self,
        X,
        y,
        split_name: str = "Evaluation",
        print_results: bool = True,
    ) -> dict:
        """Return and optionally print classification metrics for one split.

        The confusion matrix uses true classes as rows and predicted classes
        as columns, both in ``classes_`` order.
        """
        if not isinstance(split_name, str) or not split_name.strip():
            raise ValueError("split_name must be a non-empty string.")
        if not isinstance(print_results, (bool, np.bool_)):
            raise ValueError("print_results must be a boolean.")

        predictions = self.predict(X)
        label_array = np.asarray(y)
        if label_array.ndim != 1:
            raise ValueError("y must be a one-dimensional array.")
        if label_array.shape[0] != predictions.shape[0]:
            raise ValueError("X and y must have the same sample count.")

        true_indices = np.empty(label_array.shape[0], dtype=int)
        for row_index, label in enumerate(label_array):
            matches = np.flatnonzero(self.classes_ == label)
            if matches.size != 1:
                raise ValueError(
                    f"evaluation label {label!r} was not seen during training."
                )
            true_indices[row_index] = matches[0]

        predicted_indices = np.argmax(self.decision_function(X), axis=1)
        n_classes = self.classes_.size
        confusion_matrix = np.zeros((n_classes, n_classes), dtype=int)
        np.add.at(
            confusion_matrix,
            (true_indices, predicted_indices),
            1,
        )

        per_class = {}
        f1_scores = []
        for class_index, label in enumerate(self.classes_):
            true_positive = int(confusion_matrix[class_index, class_index])
            predicted_count = int(confusion_matrix[:, class_index].sum())
            support = int(confusion_matrix[class_index, :].sum())
            precision = (
                true_positive / predicted_count if predicted_count else 0.0
            )
            recall = true_positive / support if support else 0.0
            f1 = (
                2.0 * precision * recall / (precision + recall)
                if precision + recall
                else 0.0
            )
            key = label.item() if isinstance(label, np.generic) else label
            per_class[key] = {
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "support": support,
            }
            f1_scores.append(f1)

        accuracy = float(np.trace(confusion_matrix) / label_array.size)
        results = {
            "split_name": split_name,
            "accuracy": accuracy,
            "macro_f1": float(np.mean(f1_scores)),
            "classes": self.classes_.copy(),
            "per_class": per_class,
            "confusion_matrix": confusion_matrix,
            "predictions": predictions,
        }
        if print_results:
            self._print_evaluation_results(results)
        return results

    @staticmethod
    def _print_evaluation_results(results: dict) -> None:
        """Render the dictionary returned by :meth:`evaluate`."""
        print(f"{results['split_name']} Results")
        print(f"Accuracy: {results['accuracy']:.6f}")
        print(f"Macro-F1: {results['macro_f1']:.6f}")
        print("Class                 precision    recall        f1   support")
        for label in results["classes"]:
            key = label.item() if isinstance(label, np.generic) else label
            metrics = results["per_class"][key]
            print(
                f"{str(key):<20} {metrics['precision']:>9.6f} "
                f"{metrics['recall']:>9.6f} {metrics['f1']:>9.6f} "
                f"{metrics['support']:>9d}"
            )

        print("Confusion Matrix (rows=true, columns=predicted)")
        print("class_order=", results["classes"].tolist())
        print(results["confusion_matrix"])


# from data exploration file: the existing encoding produces 339 features,
# including 300 TF-IDF coordinates, and the exploration found class-related
# differences in ease, seasons, colours, music, and payment responses.
METHODOLOGY_NOTES = r"""
Softmax regression was chosen as the regularized linear model because the
encoded dataset is high-dimensional relative to the number of training
responses. It can combine many additive signals from numerical, binary, and
TF-IDF features, while L2 regularization limits the size of the learned
weights and helps control overfitting.

For sample i and class k, the model computes a linear score
z_ik = x_i^T w_k + b_k and converts all class scores to probabilities using
p_ik = exp(z_ik) / sum_c exp(z_ic). Before exponentiation, the largest score
in each row is subtracted for numerical stability. Training minimizes mean
multiclass cross-entropy plus (lambda / 2) ||W||_F^2. Therefore,
grad_W = X^T(P - Y) / n + lambda W and grad_b = mean(P - Y). The bias is not
regularized.

The NumPy implementation uses zero initialization, deterministic full-batch
gradient descent, a fixed learning rate, and no momentum. It records the
initial objective and the objective after every update. Training runs for at
most 3,000 updates. It stops early only when the non-negative relative
training-loss improvement is below 1e-6 for 20 consecutive updates; a loss
increase resets the counter. This rule uses no validation data, leaving the
validation split available for the teammate's scaling, tuning, and evaluation
workflow.
""".strip()


def run_softmax_experiment(
    X_train,
    y_train,
    X_validation,
    y_validation,
    *,
    X_test=None,
    y_test=None,
    include_test: bool = False,
    learning_rate: float = 0.01,
    l2_strength: float = 0.0,
    max_iter: int = 3000,
    tolerance: float = 1e-6,
    patience: int = 20,
    print_every: int = 100,
) -> tuple[SoftmaxRegression, dict]:
    """Fit one configuration and print terminal tables for supplied splits."""
    if not isinstance(include_test, (bool, np.bool_)):
        raise ValueError("include_test must be a boolean.")
    if include_test and (X_test is None or y_test is None):
        raise ValueError(
            "X_test and y_test are required when include_test is True."
        )

    model = SoftmaxRegression(
        learning_rate=learning_rate,
        l2_strength=l2_strength,
        max_iter=max_iter,
        tolerance=tolerance,
        patience=patience,
    )
    model.fit(
        X_train,
        y_train,
        verbose=True,
        print_every=print_every,
    )
    results = {
        "Training": model.evaluate(
            X_train, y_train, split_name="Training", print_results=True
        ),
        "Validation": model.evaluate(
            X_validation,
            y_validation,
            split_name="Validation",
            print_results=True,
        ),
    }
    if include_test:
        results["Test"] = model.evaluate(
            X_test, y_test, split_name="Test", print_results=True
        )
    else:
        print(
            "Held-out Test Results: not evaluated "
            "(use --include-test only after model selection)."
        )
    return model, results


def run_project_experiment(
    *,
    learning_rate: float = 0.01,
    l2_strength: float = 0.0,
    max_iter: int = 3000,
    tolerance: float = 1e-6,
    patience: int = 20,
    print_every: int = 100,
    include_test: bool = False,
) -> tuple[SoftmaxRegression, dict]:
    """Load Stage 1 features, scale selected columns, and print one run."""
    from pathlib import Path

    import pandas as pd

    from preprocessing import DATA_FILE, numeric_cols, prepare_datasets

    data_path = Path(__file__).with_name(DATA_FILE)
    dataframe = pd.read_csv(data_path)
    (
        train_features,
        validation_features,
        test_features,
        y_train,
        y_validation,
        y_test,
    ) = prepare_datasets(dataframe)

    train_features = train_features.copy()
    validation_features = validation_features.copy()
    test_features = test_features.copy()

    # from data exploration file: numeric_cols contains Ease, the three
    # Likert encodings, and parsed payment, which the proposal says to scale.
    training_means = train_features[numeric_cols].mean()
    training_standard_deviations = train_features[numeric_cols].std(ddof=0)
    training_standard_deviations = training_standard_deviations.mask(
        training_standard_deviations == 0.0, 1.0
    )
    for features in (
        train_features,
        validation_features,
        test_features,
    ):
        features[numeric_cols] = (
            features[numeric_cols] - training_means
        ) / training_standard_deviations

    return run_softmax_experiment(
        train_features.to_numpy(dtype=float),
        y_train.to_numpy(),
        validation_features.to_numpy(dtype=float),
        y_validation.to_numpy(),
        X_test=test_features.to_numpy(dtype=float),
        y_test=y_test.to_numpy(),
        include_test=include_test,
        learning_rate=learning_rate,
        l2_strength=l2_strength,
        max_iter=max_iter,
        tolerance=tolerance,
        patience=patience,
        print_every=print_every,
    )


def main(argv=None) -> None:
    """Command-line entry point for the table-style project report."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Train one Softmax configuration and print its results."
    )
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--l2-strength", type=float, default=0.0)
    parser.add_argument("--max-iter", type=int, default=3000)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--print-every", type=int, default=100)
    parser.add_argument(
        "--include-test",
        action="store_true",
        default=False,
        help="Evaluate the held-out test split after model selection.",
    )
    arguments = parser.parse_args(argv)
    run_project_experiment(
        learning_rate=arguments.learning_rate,
        l2_strength=arguments.l2_strength,
        max_iter=arguments.max_iter,
        tolerance=arguments.tolerance,
        patience=arguments.patience,
        print_every=arguments.print_every,
        include_test=arguments.include_test,
    )


if __name__ == "__main__":
    main()
