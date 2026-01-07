"""ExtraTrees implementation that uses TabPFN at the leaf nodes."""


from __future__ import annotations

import logging
import time

import numpy as np
import torch
# Import ExtraTrees instead of RandomForest
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.utils.multiclass import unique_labels
# Import BaseEnsemble for tag compatibility if needed, or rely on ET inheritance
# from sklearn.ensemble._base import BaseEnsemble
from sklearn.utils.validation import check_is_fitted # For checking fit status

from tabpfn_extensions.misc.sklearn_compat import validate_data

# Assuming this import points to the same file containing the
# DecisionTreeTabPFN classes provided previously.
# Make sure this path is correct in your environment
# e.g., from your_module.sklearn_based_decision_tree_tabpfn import ...
from .sklearn_based_decision_tree_tabpfn import (
    DecisionTreeTabPFNClassifier,
    DecisionTreeTabPFNRegressor,
)

logging.basicConfig(
    format="%(asctime)s %(levelname)-8s %(message)s",
    level=logging.INFO,
    datefmt="%Y-%m-%d %H:%M:%S",
)
# Update logger name
logger = logging.getLogger("ET-PFN")


def softmax_numpy(logits: np.ndarray) -> np.ndarray:
    """Apply softmax to numpy array of logits with improved numerical stability.

    Args:
        logits: Input logits array

    Returns:
        Probabilities after softmax
    """
    # Ensure input is float to avoid potential overflow/underflow with exp
    logits = logits.astype(np.float64)
    # Subtract max logit for numerical stability
    exp_logits = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    sum_exp_logits = np.sum(
        exp_logits,
        axis=-1,
        keepdims=True,
    )
    # Add a small epsilon to the denominator to prevent division by zero
    return exp_logits / (sum_exp_logits + 1e-10)


# Base class name updated for clarity, though functionality is similar
class ExtraTreesTabPFNBase:
    """Base Class for common functionalities for ExtraTreesTabPFN."""

    # Define task_type in subclasses
    task_type: str

    # Define tabpfn in subclasses
    tabpfn = None

    # Define parameters inherited from ExtraTrees in subclasses
    n_estimators: int
    max_depth: int | None
    max_samples: int | float | None
    bootstrap: bool # Important: Default is False for ExtraTrees

    def get_n_estimators(self, X: np.ndarray) -> int:
        """Get the number of estimators to use.

        Args:
            X: Input features

        Returns:
            Number of estimators
        """
        # Ensure n_estimators is treated as an integer
        return int(self.n_estimators)

    def _validate_tabpfn(self):
        """Validate that tabpfn is not None and is of the correct type.

        Raises:
            ValueError: If tabpfn is None
            TypeError: If tabpfn is not of the expected type
        """
        if self.tabpfn is None:
            raise ValueError(
                f"The tabpfn parameter cannot be None. Please provide a TabPFN{'Classifier' if self.task_type == 'multiclass' else 'Regressor'} instance.",
            )

        if self.task_type == "multiclass":
            # For classifier, check for predict_proba method
            if not hasattr(self.tabpfn, "predict_proba"):
                raise TypeError(
                    f"Expected a TabPFNClassifier instance with predict_proba method, but got {type(self.tabpfn).__name__}",
                )
        else: # regression
            # For regressor, check for predict method but no predict_proba
            if not hasattr(self.tabpfn, "predict"):
                raise TypeError(
                    f"Expected a TabPFNRegressor instance with predict method, but got {type(self.tabpfn).__name__}",
                )
            # Check specifically that it's not a classifier passed to the regressor
            if hasattr(self.tabpfn, "predict_proba"):
                raise TypeError(
                    "Expected a TabPFNRegressor instance, but got a classifier with predict_proba method. "
                    "Please use TabPFNRegressor with ExtraTreesTabPFNRegressor.",
                )

    # This fit method assumes the underlying DecisionTreeTabPFN handles the actual tree fitting logic.
    # It primarily manages the ensemble aspects (sampling, looping through estimators).
    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None):
        """Fits ExtraTreesTabPFN.

        Args:
            X: Feature training data
            y: Label training data
            sample_weight: Weights of each sample (Note: ExtraTrees might not use sample_weight in splits)

        Returns:
            Fitted model (self)

        Raises:
            ValueError: If n_estimators is not positive
            ValueError: If tabpfn is None
            TypeError: If tabpfn is not of the expected type
        """
        # Validate tabpfn parameter first
        self._validate_tabpfn()

        # Initialize the base estimator template (used for cloning)
        # Note: We don't fit this template directly.
        self.estimator_ = self.init_base_estimator() # Renamed to estimator_ to follow sklearn convention

        # Validate and prepare input data
        # Allow NaNs as TabPFN might handle them internally or the DecisionTreeTabPFN handles imputation
        X, y = validate_data(
            self, # Pass self to validate_data if using sklearn > 1.0
            X,
            y,
            accept_sparse=False, # TabPFN typically works best with dense data
            dtype=np.float32, # TabPFN often prefers float32
            ensure_all_finite=False, # Allow NaN if TabPFN or DT handles it
            multi_output=False, # Assuming single output tasks for now
        )

        # Store number of features seen during fit
        self.n_features_in_ = X.shape[1]

        # Store classes for classification tasks
        if self.task_type == "multiclass":
            self.classes_, y = np.unique(y, return_inverse=True) # Store classes and get integer labels
            self.n_classes_ = len(self.classes_)
            # Store n_outputs_ for compatibility
            self.n_outputs_ = 1 # Assuming single output classification

        elif self.task_type == "regression":
             # Store n_outputs_ for compatibility
            self.n_outputs_ = 1 # Assuming single output regression

        # Handle max_depth=0 case: Use TabPFN directly
        if self.max_depth == 0:
            logger.info("max_depth=0, fitting TabPFN directly on the whole dataset.")
            # Ensure TabPFN's fit method is compatible
            if hasattr(self.tabpfn, 'fit'):
                 self.tabpfn.fit(X, y) # Fit the provided TabPFN instance
                 self._fitted = True # Mark as fitted
                 # Store the TabPFN instance as the only "estimator" for prediction
                 self.estimators_ = [self.tabpfn]
            else:
                raise AttributeError("Provided TabPFN instance does not have a 'fit' method.")
            return self

        # Get the integer number of estimators
        n_estimators = self.get_n_estimators(X)
        if n_estimators <= 0:
            raise ValueError(
                f"n_estimators must be greater than zero, got {n_estimators}",
            )

        # Initialize estimators list
        self.estimators_ = []

        # --- Ensemble fitting loop ---
        n_samples = X.shape[0]

        for i in range(n_estimators):
            # Clone the base estimator for this tree
            # Important: Use sklearn's clone mechanism if available and compatible,
            # otherwise ensure init_base_estimator creates a fresh instance.
            # tree = clone(self.estimator_) # If using sklearn's clone
            tree = self.init_base_estimator() # Assuming this creates a new instance

            # Determine indices for training this tree
            if self.bootstrap:
                # Bootstrap sampling (with replacement)
                if self.max_samples is None:
                    sample_size = n_samples
                elif isinstance(self.max_samples, int):
                    sample_size = min(self.max_samples, n_samples)
                else: # float
                    sample_size = int(self.max_samples * n_samples)

                indices = np.random.choice(n_samples, size=sample_size, replace=True)
            else:
                # No bootstrap (sampling without replacement if max_samples is set)
                if self.max_samples is None:
                    indices = np.arange(n_samples) # Use all samples
                elif isinstance(self.max_samples, int):
                    sample_size = min(self.max_samples, n_samples)
                    indices = np.random.choice(n_samples, size=sample_size, replace=False)
                else: # float
                    sample_size = int(self.max_samples * n_samples)
                    indices = np.random.choice(n_samples, size=sample_size, replace=False)


            # Select data for the current tree
            # Handle potential pandas DataFrame input gracefully
            if hasattr(X, "iloc"): # Check if it looks like a pandas DataFrame
                 X_boot = X.iloc[indices].values if hasattr(X, "values") else X.iloc[indices]
                 # Ensure y is numpy array for consistent indexing
                 y_np = y if isinstance(y, np.ndarray) else np.array(y)
                 y_boot = y_np[indices]
            else: # Assume numpy array or similar
                 X_boot = X[indices]
                 y_boot = y[indices]

            # Fit the individual DecisionTreeTabPFN estimator
            # The heavy lifting (tree building + TabPFN at leaves) happens here.
            if self.verbose > 0:
                logger.info(f"Fitting tree {i+1}/{n_estimators}...")
            tree.fit(X_boot, y_boot) # sample_weight is not typically used by ExtraTrees splits

            # Add the fitted tree to the ensemble
            self.estimators_.append(tree)

        # Set flag to indicate successful fit
        self._fitted = True
        logger.info(f"Finished fitting {len(self.estimators_)} trees.")
        return self

    # Need to define init_base_estimator in subclasses
    def init_base_estimator(self):
        raise NotImplementedError("Subclasses must implement init_base_estimator")


# Inherit from ExtraTreesTabPFNBase and the corresponding scikit-learn class
class ExtraTreesTabPFNClassifier(ExtraTreesTabPFNBase, ExtraTreesClassifier):
    """ExtraTreesTabPFNClassifier implements Extra Trees using TabPFN at leaf nodes.

    This classifier combines extremely randomized trees with TabPFN models at the
    leaf nodes for improved performance on tabular data. It extends scikit-learn's
    ExtraTreesClassifier with TabPFN's neural network capabilities at the leaves.

    Parameters inherited from ExtraTreesClassifier (e.g., n_estimators, criterion,
    max_depth, min_samples_split, min_samples_leaf, max_features, bootstrap, etc.)
    are used to control the tree structure and ensemble generation.

    Additional Parameters:
        tabpfn: TabPFNClassifier instance to use at leaf nodes. **Required.**
        categorical_features: List of categorical feature indices (passed to DecisionTreeTabPFN).
        show_progress: Whether to display progress during fitting (passed to DecisionTreeTabPFN).
        verbose: Verbosity level (controls logging and potentially DT verbosity).
        adaptive_tree: Whether to use adaptive tree-based method (passed to DT).
        fit_nodes: Whether to fit the leaf node models (passed to DT). Should generally be True.
        adaptive_tree_overwrite_metric: Metric for adaptive node fitting (passed to DT).
        adaptive_tree_test_size: Test size for adaptive node fitting (passed to DT).
        adaptive_tree_min_train_samples: Min samples for training leaf nodes (passed to DT).
        adaptive_tree_max_train_samples: Max samples for training leaf nodes (passed to DT).
        adaptive_tree_min_valid_samples_fraction_of_train: Min fraction for validation (passed to DT).
        preprocess_X_once: Whether to preprocess X only once (passed to DT).
        max_predict_time: Maximum time allowed for prediction (seconds) for the *ensemble*.
        rf_average_logits: Whether to average logits instead of probabilities across trees.
        dt_average_logits: Whether to average logits within decision trees (passed to DT).
        adaptive_tree_skip_class_missing: Whether to skip classes missing in nodes (passed to DT).
    """

    task_type = "multiclass"

    def __init__(
        self,
        # --- TabPFN specific ---
        tabpfn=None, # Must be provided
        categorical_features=None,
        show_progress=False,
        # verbose is also an ExtraTrees parameter, handled by super().__init__
        adaptive_tree=True,
        fit_nodes=True,
        adaptive_tree_overwrite_metric="log_loss",
        adaptive_tree_test_size=0.2,
        adaptive_tree_min_train_samples=100,
        adaptive_tree_max_train_samples=5000, # Corresponds to TabPFN limit potentially
        adaptive_tree_min_valid_samples_fraction_of_train=0.2,
        preprocess_X_once=False, # Passed down to DT-TabPFN
        max_predict_time=60, # Timeout for ensemble prediction
        rf_average_logits=True, # Averaging strategy for the ensemble
        dt_average_logits=True, # Averaging strategy within the DT-TabPFN
        adaptive_tree_skip_class_missing=True, # Passed down

        # --- ExtraTrees parameters (provide defaults or rely on sklearn's) ---
        n_estimators=100,
        criterion="gini", # Default for ExtraTreesClassifier
        max_depth=5, # User-defined default, consider None for full trees
        min_samples_split=2, # Default for ExtraTreesClassifier
        min_samples_leaf=1, # Default for ExtraTreesClassifier
        min_weight_fraction_leaf=0.0,
        max_features="sqrt", # Default for ExtraTreesClassifier ('sqrt' was 'auto' before 1.1)
        max_leaf_nodes=None,
        min_impurity_decrease=0.0,
        bootstrap=False, # *** Default for ExtraTreesClassifier is False ***
        oob_score=False, # Requires bootstrap=True
        n_jobs=None, # Use None to potentially use all cores
        random_state=None,
        verbose=0,
        warm_start=False,
        class_weight=None,
        ccp_alpha=0.0,
        max_samples=None, # Default for ExtraTreesClassifier
    ):
        # Initialize the scikit-learn ExtraTreesClassifier part first
        super().__init__(
            n_estimators=n_estimators,
            criterion=criterion,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            min_weight_fraction_leaf=min_weight_fraction_leaf,
            max_features=max_features,
            max_leaf_nodes=max_leaf_nodes,
            min_impurity_decrease=min_impurity_decrease,
            bootstrap=bootstrap,
            oob_score=oob_score,
            n_jobs=n_jobs,
            random_state=random_state,
            verbose=verbose, # Pass verbose here
            warm_start=warm_start,
            class_weight=class_weight,
            ccp_alpha=ccp_alpha,
            max_samples=max_samples,
        )

        # Now store the TabPFN specific parameters
        self.tabpfn = tabpfn # Crucial: Store the passed TabPFN instance
        self.categorical_features = categorical_features
        self.show_progress = show_progress
        # self.verbose = verbose # Already set by super().__init__
        self.adaptive_tree = adaptive_tree
        self.fit_nodes = fit_nodes
        self.adaptive_tree_overwrite_metric = adaptive_tree_overwrite_metric
        self.adaptive_tree_test_size = adaptive_tree_test_size
        self.adaptive_tree_min_train_samples = adaptive_tree_min_train_samples
        self.adaptive_tree_max_train_samples = adaptive_tree_max_train_samples
        self.adaptive_tree_min_valid_samples_fraction_of_train = (
            adaptive_tree_min_valid_samples_fraction_of_train
        )
        self.preprocess_X_once = preprocess_X_once
        self.max_predict_time = max_predict_time
        self.rf_average_logits = rf_average_logits # Use rf_ prefix for ensemble averaging
        self.dt_average_logits = dt_average_logits
        self.adaptive_tree_skip_class_missing = adaptive_tree_skip_class_missing

        # Explicitly set n_estimators again on self if needed, though super() should handle it
        self.n_estimators = n_estimators

        # Perform validation early
        if tabpfn is None:
             raise ValueError(
                 "The tabpfn parameter cannot be None. Please provide a TabPFNClassifier instance.",
             )
        if not hasattr(tabpfn, "predict_proba"):
             raise TypeError(
                 f"Expected a TabPFNClassifier instance with predict_proba method, but got {type(tabpfn).__name__}",
             )


    # Override sklearn tags if necessary
    def _more_tags(self):
        # Inherit tags from ExtraTreesClassifier and potentially override
        tags = super()._more_tags()
        tags["allow_nan"] = True # Allow NaNs if TabPFN/DT handles them
        return tags

    # Optional: Define __sklearn_tags__ if _more_tags is not sufficient
    # def __sklearn_tags__(self):
    #     tags = super().__sklearn_tags__()
    #     # Allow NaN values in input
    #     tags['allow_nan'] = True
    #     return tags


    def init_base_estimator(self):
        """Initialize a base DecisionTreeTabPFNClassifier estimator.

        This creates an instance of the decision tree that uses TabPFN at its leaves,
        configured with parameters from the main ExtraTreesTabPFNClassifier.

        Returns:
            A new DecisionTreeTabPFNClassifier instance.
        """
        # Ensure random_state is handled correctly if needed by DecisionTreeTabPFN
        # Scikit-learn ensembles often manage random state for base estimators internally.
        # If DecisionTreeTabPFN needs its own random state derived from the ensemble's,
        # logic might be needed here (e.g., self.random_state + tree_index).
        # However, we pass self.random_state for now, assuming DT handles it or ignores if None.

        return DecisionTreeTabPFNClassifier(
            tabpfn=self.tabpfn, # Pass the stored TabPFN instance
            # Pass relevant parameters from ExtraTrees to the Decision Tree
            criterion=self.criterion, # Pass criterion if DT uses it
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            min_weight_fraction_leaf=self.min_weight_fraction_leaf,
            max_features=self.max_features, # Let DT handle feature selection per split
            max_leaf_nodes=self.max_leaf_nodes,
            min_impurity_decrease=self.min_impurity_decrease,
            random_state=self.random_state, # Pass random state
            ccp_alpha=self.ccp_alpha, # Pass ccp_alpha if DT uses it

            # Pass TabPFN-specific parameters for the leaf node logic
            categorical_features=self.categorical_features,
            show_progress=self.show_progress, # For progress within DT fitting
            adaptive_tree=self.adaptive_tree,
            fit_nodes=self.fit_nodes,
            verbose=self.verbose, # Pass verbosity level
            adaptive_tree_test_size=self.adaptive_tree_test_size,
            adaptive_tree_overwrite_metric=self.adaptive_tree_overwrite_metric,
            adaptive_tree_min_train_samples=self.adaptive_tree_min_train_samples,
            adaptive_tree_max_train_samples=self.adaptive_tree_max_train_samples,
            adaptive_tree_min_valid_samples_fraction_of_train=self.adaptive_tree_min_valid_samples_fraction_of_train,
            average_logits=self.dt_average_logits, # Use dt_average_logits for DT internal logic
            adaptive_tree_skip_class_missing=self.adaptive_tree_skip_class_missing,
        )

    # predict method can often be inherited if predict_proba is implemented correctly
    # and the base class handles the argmax logic. Check sklearn's ExtraTreesClassifier source.
    # However, reimplementing for clarity or specific logic is fine.
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class for X.

        The predicted class of an input sample is typically the class with
        the highest mean probability estimate across the trees.

        Parameters:
            X: {array-like, sparse matrix} of shape (n_samples, n_features)
               The input samples. Internally converted to dense numpy array.

        Returns:
            y: ndarray of shape (n_samples,)
               The predicted classes.
        """
        # Use the predict_proba method to get probabilities
        proba = self.predict_proba(X)
        # Return the class with the highest probability
        return self.classes_.take(np.argmax(proba, axis=1), axis=0)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities for X.

        The predicted class probabilities of an input sample are computed as
        the mean predicted class probabilities (or mean logits converted back
        to probabilities) of the trees in the forest.

        Parameters:
            X: {array-like, sparse matrix} of shape (n_samples, n_features)
               The input samples.

        Returns:
            p: ndarray of shape (n_samples, n_classes)
               The class probabilities of the input samples. The order of the
               classes corresponds to that in the attribute `classes_`.

        Raises:
            ValueError: If model is not fitted.
        """
        # Check if fitted using sklearn's utility
        check_is_fitted(self, 'estimators_') # Check if estimators_ list exists and is populated

        # Validate input X, allow NaN
        X = validate_data(
            self, # Pass self for compatibility
            X,
            accept_sparse=False,
            dtype=np.float32,
            ensure_all_finite=False, # Allow NaN
            reset=False # Don't reset n_features_in_
        )

        # Handle potential torch tensor input
        if torch.is_tensor(X):
            try:
                X = X.cpu().numpy() # Ensure it's on CPU and convert to numpy
            except Exception as e:
                raise ValueError(f"Could not convert input Torch tensor to NumPy array: {e}")


        # Special case for depth 0 - prediction uses the single fitted TabPFN
        if self.max_depth == 0:
            if hasattr(self.tabpfn, 'predict_proba'):
                 # Ensure the stored TabPFN instance is used
                 if hasattr(self, 'estimators_') and len(self.estimators_) == 1 and self.estimators_[0] is self.tabpfn:
                      return self.estimators_[0].predict_proba(X)
                 else:
                      # Fallback or raise error if state is inconsistent
                      logger.warning("max_depth=0 but estimator state seems inconsistent. Using self.tabpfn directly.")
                      return self.tabpfn.predict_proba(X)

            else:
                raise AttributeError("Stored TabPFN instance for max_depth=0 does not have predict_proba method.")


        # --- Ensemble prediction ---
        n_samples = X.shape[0]
        # Initialize based on whether averaging logits or probabilities
        if self.rf_average_logits:
            # Initialize with zeros for accumulating logits
            all_predictions = np.zeros((n_samples, self.n_classes_), dtype=np.float64)
        else:
            # Initialize with zeros for accumulating probabilities
            all_predictions = np.zeros((n_samples, self.n_classes_), dtype=np.float64)

        # Accumulate predictions from trees
        start_time = time.time()
        evaluated_estimators = 0

        if not hasattr(self, 'classes_'):
             # This should ideally be set during fit, but as a fallback:
             logger.warning("Attribute 'classes_' not found during predict_proba. Trying to infer from estimators.")
             all_classes_sets = [set(getattr(est, 'classes_', [])) for est in self.estimators_]
             valid_classes = [s for s in all_classes_sets if s] # Filter out empty sets
             if not valid_classes:
                  raise ValueError("Cannot determine classes for prediction.")
             all_classes = sorted(set().union(*valid_classes))
             self.classes_ = np.array(all_classes)
             self.n_classes_ = len(self.classes_)


        for estimator in self.estimators_:
            # Ensure the estimator is fitted and has necessary attributes
            if not hasattr(estimator, 'predict_proba') or not hasattr(estimator, 'classes_'):
                 logger.warning(f"Skipping an estimator during prediction: Missing methods or attributes.")
                 continue # Skip this estimator

            # Get predictions (probabilities) from this tree's TabPFN leaves
            # The predict_proba of DecisionTreeTabPFNClassifier handles the leaf logic
            proba = estimator.predict_proba(X)

            # Align probabilities to the ensemble's classes_ array
            aligned_proba = np.zeros((n_samples, self.n_classes_), dtype=np.float64)
            try:
                # Find indices of the estimator's classes within the ensemble's classes
                _, est_class_indices, ensemble_class_indices = np.intersect1d(
                    estimator.classes_, self.classes_, return_indices=True
                )
                # Place probabilities in the correct columns
                aligned_proba[:, ensemble_class_indices] = proba[:, est_class_indices]
            except Exception as e:
                 logger.warning(f"Could not align classes for an estimator: {e}. Skipping.")
                 continue # Skip if alignment fails

            # Convert to logits if averaging logits
            if self.rf_average_logits:
                # Add epsilon before log to prevent log(0)
                prediction = np.log(aligned_proba + 1e-10)
            else:
                prediction = aligned_proba

            # Accumulate
            all_predictions += prediction
            evaluated_estimators += 1

            # Check timeout if enabled
            time_elapsed = time.time() - start_time
            if self.max_predict_time is not None and self.max_predict_time > 0 and time_elapsed > self.max_predict_time:
                logger.warning(f"Prediction timed out after {time_elapsed:.2f}s, using {evaluated_estimators} estimators.")
                break

        # Check if any estimators were evaluated
        if evaluated_estimators == 0:
             # Handle cases where no estimators could be used (e.g., all failed class alignment)
             # Return uniform probabilities or raise an error
             logger.error("No estimators could be used for prediction.")
             # Return uniform probability as a fallback
             return np.ones((n_samples, self.n_classes_), dtype=np.float64) / self.n_classes_


        # Average the accumulated predictions
        all_predictions /= evaluated_estimators

        # Convert back from logits to probabilities if needed
        if self.rf_average_logits:
            final_proba = softmax_numpy(all_predictions)
        else:
            final_proba = all_predictions

        # Ensure probabilities sum to 1 (handle potential floating point inaccuracies)
        final_proba /= np.sum(final_proba, axis=1, keepdims=True)

        return final_proba


# --- Regressor Implementation ---
class ExtraTreesTabPFNRegressor(ExtraTreesTabPFNBase, ExtraTreesRegressor):
    """ExtraTreesTabPFNRegressor implements Extra Trees using TabPFN at leaf nodes.

    This regressor combines extremely randomized trees with TabPFN models at the
    leaf nodes for improved regression performance on tabular data. It extends
    scikit-learn's ExtraTreesRegressor with TabPFN's neural network capabilities
    at the leaves.

    Parameters inherited from ExtraTreesRegressor (e.g., n_estimators, criterion,
    max_depth, min_samples_split, min_samples_leaf, max_features, bootstrap, etc.)
    are used to control the tree structure and ensemble generation.

    Additional Parameters:
        tabpfn: TabPFNRegressor instance to use at leaf nodes. **Required.**
        categorical_features: List of categorical feature indices (passed to DecisionTreeTabPFN).
        show_progress: Whether to display progress during fitting (passed to DecisionTreeTabPFN).
        verbose: Verbosity level (controls logging and potentially DT verbosity).
        adaptive_tree: Whether to use adaptive tree-based method (passed to DT).
        fit_nodes: Whether to fit the leaf node models (passed to DT). Should generally be True.
        adaptive_tree_overwrite_metric: Metric for adaptive node fitting (passed to DT).
        adaptive_tree_test_size: Test size for adaptive node fitting (passed to DT).
        adaptive_tree_min_train_samples: Min samples for training leaf nodes (passed to DT).
        adaptive_tree_max_train_samples: Max samples for training leaf nodes (passed to DT).
        adaptive_tree_min_valid_samples_fraction_of_train: Min fraction for validation (passed to DT).
        preprocess_X_once: Whether to preprocess X only once (passed to DT).
        max_predict_time: Maximum time allowed for prediction (seconds) for the *ensemble*.
        # rf_average_logits: Not typically applicable for regression averaging.
    """

    task_type = "regression"

    def __init__(
        self,
        # --- TabPFN specific ---
        tabpfn=None, # Must be provided
        categorical_features=None,
        show_progress=False,
        # verbose is also an ExtraTrees parameter, handled by super().__init__
        adaptive_tree=True,
        fit_nodes=True,
        adaptive_tree_overwrite_metric="rmse", # Default metric for regression
        adaptive_tree_test_size=0.2,
        adaptive_tree_min_train_samples=100,
        adaptive_tree_max_train_samples=5000, # Corresponds to TabPFN limit potentially
        adaptive_tree_min_valid_samples_fraction_of_train=0.2,
        preprocess_X_once=False, # Passed down to DT-TabPFN
        max_predict_time=60, # Timeout for ensemble prediction
        # rf_average_logits=False, # Not used for regressor averaging

        # --- ExtraTrees parameters (provide defaults or rely on sklearn's) ---
        n_estimators=100,
        criterion="squared_error", # Default for ExtraTreesRegressor ('mse' before 1.0)
        max_depth=5, # User-defined default, consider None for full trees
        min_samples_split=2, # Default for ExtraTreesRegressor
        min_samples_leaf=1, # Default for ExtraTreesRegressor
        min_weight_fraction_leaf=0.0,
        max_features=1.0, # Default for ExtraTreesRegressor ('auto'/'sqrt' before 1.1, now 1.0)
        max_leaf_nodes=None,
        min_impurity_decrease=0.0,
        bootstrap=False, # *** Default for ExtraTreesRegressor is False ***
        oob_score=False, # Requires bootstrap=True
        n_jobs=None, # Use None to potentially use all cores
        random_state=None,
        verbose=0,
        warm_start=False,
        ccp_alpha=0.0,
        max_samples=None, # Default for ExtraTreesRegressor
    ):
        # Initialize the scikit-learn ExtraTreesRegressor part first
        super().__init__(
            n_estimators=n_estimators,
            criterion=criterion,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            min_weight_fraction_leaf=min_weight_fraction_leaf,
            max_features=max_features,
            max_leaf_nodes=max_leaf_nodes,
            min_impurity_decrease=min_impurity_decrease,
            bootstrap=bootstrap,
            oob_score=oob_score,
            n_jobs=n_jobs,
            random_state=random_state,
            verbose=verbose, # Pass verbose here
            warm_start=warm_start,
            ccp_alpha=ccp_alpha,
            max_samples=max_samples,
        )

        # Now store the TabPFN specific parameters
        self.tabpfn = tabpfn # Crucial: Store the passed TabPFN instance
        self.categorical_features = categorical_features
        self.show_progress = show_progress
        # self.verbose = verbose # Already set by super().__init__
        self.adaptive_tree = adaptive_tree
        self.fit_nodes = fit_nodes
        self.adaptive_tree_overwrite_metric = adaptive_tree_overwrite_metric
        self.adaptive_tree_test_size = adaptive_tree_test_size
        self.adaptive_tree_min_train_samples = adaptive_tree_min_train_samples
        self.adaptive_tree_max_train_samples = adaptive_tree_max_train_samples
        self.adaptive_tree_min_valid_samples_fraction_of_train = (
            adaptive_tree_min_valid_samples_fraction_of_train
        )
        self.preprocess_X_once = preprocess_X_once
        self.max_predict_time = max_predict_time
        # self.rf_average_logits = rf_average_logits # Not applicable here

        # Explicitly set n_estimators again on self if needed
        self.n_estimators = n_estimators

        # Perform validation early
        if tabpfn is None:
             raise ValueError(
                 "The tabpfn parameter cannot be None. Please provide a TabPFNRegressor instance.",
             )
        if not hasattr(tabpfn, "predict"):
             raise TypeError(
                 f"Expected a TabPFNRegressor instance with predict method, but got {type(tabpfn).__name__}",
             )
        if hasattr(tabpfn, "predict_proba"):
             raise TypeError(
                 "Expected a TabPFNRegressor instance, but got a classifier with predict_proba method.",
             )


    # Override sklearn tags if necessary
    def _more_tags(self):
        tags = super()._more_tags()
        tags["allow_nan"] = True # Allow NaNs if TabPFN/DT handles them
        return tags

    # Optional: Define __sklearn_tags__ if _more_tags is not sufficient
    # def __sklearn_tags__(self):
    #     tags = super().__sklearn_tags__()
    #     # Allow NaN values in input
    #     tags['allow_nan'] = True
    #     return tags

    def init_base_estimator(self):
        """Initialize a base DecisionTreeTabPFNRegressor estimator.

        This creates an instance of the decision tree that uses TabPFN at its leaves,
        configured with parameters from the main ExtraTreesTabPFNRegressor.

        Returns:
            A new DecisionTreeTabPFNRegressor instance.
        """
        # Pass relevant parameters from ExtraTreesRegressor to the DecisionTreeTabPFNRegressor
        return DecisionTreeTabPFNRegressor(
            tabpfn=self.tabpfn, # Pass the stored TabPFN instance
            # Pass relevant parameters from ExtraTrees to the Decision Tree
            criterion=self.criterion, # Pass criterion
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            min_weight_fraction_leaf=self.min_weight_fraction_leaf,
            max_features=self.max_features, # Let DT handle feature selection per split
            max_leaf_nodes=self.max_leaf_nodes,
            min_impurity_decrease=self.min_impurity_decrease,
            random_state=self.random_state, # Pass random state
            ccp_alpha=self.ccp_alpha, # Pass ccp_alpha

            # Pass TabPFN-specific parameters for the leaf node logic
            categorical_features=self.categorical_features,
            show_progress=self.show_progress, # For progress within DT fitting
            adaptive_tree=self.adaptive_tree,
            fit_nodes=self.fit_nodes,
            verbose=self.verbose, # Pass verbosity level
            adaptive_tree_test_size=self.adaptive_tree_test_size,
            adaptive_tree_overwrite_metric=self.adaptive_tree_overwrite_metric,
            adaptive_tree_min_train_samples=self.adaptive_tree_min_train_samples,
            adaptive_tree_max_train_samples=self.adaptive_tree_max_train_samples,
            adaptive_tree_min_valid_samples_fraction_of_train=self.adaptive_tree_min_valid_samples_fraction_of_train,
            # average_logits is not typically used in regression DTs
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict regression target for X.

        The predicted regression target of an input sample is computed as the
        mean predicted regression targets of the trees in the forest.

        Parameters:
            X: {array-like, sparse matrix} of shape (n_samples, n_features)
               The input samples.

        Returns:
            y: ndarray of shape (n_samples,)
               The predicted values.

        Raises:
            ValueError: If model is not fitted.
        """
        # Check if fitted using sklearn's utility
        check_is_fitted(self, 'estimators_')

        # Validate input X, allow NaN
        X = validate_data(
            self,
            X,
            accept_sparse=False,
            dtype=np.float32,
            ensure_all_finite=False, # Allow NaN
            reset=False
        )

        # Handle potential torch tensor input
        if torch.is_tensor(X):
             try:
                 X = X.cpu().numpy()
             except Exception as e:
                 raise ValueError(f"Could not convert input Torch tensor to NumPy array: {e}")

        # Special case for depth 0 - prediction uses the single fitted TabPFN
        if self.max_depth == 0:
            if hasattr(self.tabpfn, 'predict'):
                 # Ensure the stored TabPFN instance is used
                 if hasattr(self, 'estimators_') and len(self.estimators_) == 1 and self.estimators_[0] is self.tabpfn:
                      return self.estimators_[0].predict(X)
                 else:
                      logger.warning("max_depth=0 but estimator state seems inconsistent. Using self.tabpfn directly.")
                      return self.tabpfn.predict(X)
            else:
                raise AttributeError("Stored TabPFN instance for max_depth=0 does not have predict method.")


        # --- Ensemble prediction ---
        n_samples = X.shape[0]
        # Initialize output array for accumulating predictions
        y_hat = np.zeros(n_samples, dtype=np.float64)

        # Accumulate predictions from trees
        start_time = time.time()
        evaluated_estimators = 0

        for estimator in self.estimators_:
             # Ensure the estimator is fitted and has predict method
            if not hasattr(estimator, 'predict'):
                 logger.warning(f"Skipping an estimator during prediction: Missing 'predict' method.")
                 continue # Skip this estimator

            # Get predictions from this tree's TabPFN leaves
            # The predict of DecisionTreeTabPFNRegressor handles the leaf logic
            try:
                pred = estimator.predict(X)
                # Ensure prediction is a 1D array
                if pred.ndim > 1:
                     # Handle multi-output if necessary, but assume single output for now
                     if pred.shape[1] == 1:
                          pred = pred.ravel()
                     else:
                          logger.warning(f"Estimator returned multi-output prediction ({pred.shape}), averaging not directly supported. Skipping.")
                          continue
                # Accumulate
                y_hat += pred
                evaluated_estimators += 1
            except Exception as e:
                 logger.warning(f"Prediction failed for an estimator: {e}. Skipping.")
                 continue # Skip if prediction fails


            # Check timeout if enabled
            time_elapsed = time.time() - start_time
            if self.max_predict_time is not None and self.max_predict_time > 0 and time_elapsed > self.max_predict_time:
                logger.warning(f"Prediction timed out after {time_elapsed:.2f}s, using {evaluated_estimators} estimators.")
                break

        # Check if any estimators were evaluated
        if evaluated_estimators == 0:
             logger.error("No estimators could be used for prediction.")
             # Return array of NaNs or zeros, or raise error
             return np.full(n_samples, np.nan, dtype=np.float64)


        # Average the accumulated predictions
        y_hat /= evaluated_estimators

        return y_hat


# Note: The _accumulate_prediction function might need adjustments if used with joblib
#       for parallel prediction, depending on how ExtraTreesClassifier/Regressor handle it.
#       However, the provided code uses a simple loop for prediction accumulation.
#       If using n_jobs > 1, sklearn's internal parallelization might be used,
#       which should ideally work with the custom estimators if they are picklable.

# Example Usage (Conceptual - requires the DecisionTreeTabPFN classes and a TabPFN instance)
# if __name__ == "__main__":
#     from sklearn.datasets import make_classification, make_regression
#     # Assuming TabPFNClassifier and TabPFNRegressor are available and initialized
#     # from tabpfn.scripts.transformer_prediction_interface import TabPFNClassifier
#     # tabpfn_classifier_instance = TabPFNClassifier(device='cpu', N_ensemble_configurations=4)
#     # tabpfn_regressor_instance = ... # Initialize TabPFNRegressor similarly if available
#
#     # --- Classification Example ---
#     print("--- Classification Example ---")
#     X_c, y_c = make_classification(n_samples=500, n_features=20, n_informative=10, n_redundant=5,
#                                  n_classes=3, random_state=42)
#
#     # !!! Replace with your actual initialized TabPFNClassifier instance !!!
#     # This is a placeholder - you need a real TabPFN model
#     mock_tabpfn_classifier = lambda: None # Placeholder
#     mock_tabpfn_classifier.predict_proba = lambda x: np.random.rand(x.shape[0], 3) # Mock method
#     mock_tabpfn_classifier.fit = lambda x, y: None # Mock method
#
#     et_tabpfn_clf = ExtraTreesTabPFNClassifier(
#         tabpfn=mock_tabpfn_classifier, # Pass the actual TabPFN instance here
#         n_estimators=10,
#         max_depth=3,
#         random_state=42,
#         verbose=1,
#         # Set bootstrap=True if you want bootstrapping (default is False for ET)
#         # bootstrap=True,
#         # max_samples=0.8 # Example: use 80% of samples per tree
#     )
#
#     try:
#         et_tabpfn_clf.fit(X_c, y_c)
#         print("Classifier Fitting complete.")
#         # Make predictions
#         y_pred_c = et_tabpfn_clf.predict(X_c[:10])
#         y_proba_c = et_tabpfn_clf.predict_proba(X_c[:10])
#         print("Sample Predictions (Class):", y_pred_c)
#         print("Sample Probabilities:\n", y_proba_c)
#         print("Classes:", et_tabpfn_clf.classes_)
#     except Exception as e:
#         print(f"Classifier example failed: {e}")
#         import traceback
#         traceback.print_exc()
#
#
#     # --- Regression Example ---
#     print("\n--- Regression Example ---")
#     X_r, y_r = make_regression(n_samples=500, n_features=15, n_informative=8, random_state=42)
#
#     # !!! Replace with your actual initialized TabPFNRegressor instance !!!
#     mock_tabpfn_regressor = lambda: None # Placeholder
#     mock_tabpfn_regressor.predict = lambda x: np.random.rand(x.shape[0]) * 100 # Mock method
#     mock_tabpfn_regressor.fit = lambda x, y: None # Mock method
#
#     et_tabpfn_reg = ExtraTreesTabPFNRegressor(
#         tabpfn=mock_tabpfn_regressor, # Pass the actual TabPFN instance here
#         n_estimators=10,
#         max_depth=3,
#         random_state=42,
#         verbose=1,
#     )
#
#     try:
#         et_tabpfn_reg.fit(X_r, y_r)
#         print("Regressor Fitting complete.")
#         # Make predictions
#         y_pred_r = et_tabpfn_reg.predict(X_r[:10])
#         print("Sample Predictions (Regression):", y_pred_r)
#     except Exception as e:
#         print(f"Regressor example failed: {e}")
#         import traceback
#         traceback.print_exc()

