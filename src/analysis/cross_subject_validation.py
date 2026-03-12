import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneGroupOut
import warnings

def perform_cross_subject_validation(features, labels, subject_ids):
    """
    Implements leave-one-subject-out cross-validation to test how predictive the features are on unseen subjects.
    
    Args:
        features (np.ndarray): Feature matrix (n_samples, n_features).
        labels (np.ndarray): The target cluster or ground-truth labels.
        subject_ids (list or np.ndarray): Identifiers for which subject each sample came from.
        
    Returns:
        float: The average classification accuracy across the cross-validation folds.
    """
    if len(set(subject_ids)) < 2:
        warnings.warn("Need at least 2 distinct subjects to perform cross-subject validation.")
        return 0.0

    logo = LeaveOneGroupOut()
    model = RandomForestClassifier(n_estimators=50, random_state=42)
    
    accuracies = []
    
    for train_idx, test_idx in logo.split(features, labels, groups=subject_ids):
        X_train, X_test = features[train_idx], features[test_idx]
        y_train, y_test = labels[train_idx], labels[test_idx]
        
        # Skip if a fold doesn't have multiple classes in the training set
        if len(set(y_train)) < 2:
            continue
            
        model.fit(X_train, y_train)
        score = model.score(X_test, y_test)
        accuracies.append(score)
        
    if not accuracies:
        return 0.0
        
    return float(np.mean(accuracies))
