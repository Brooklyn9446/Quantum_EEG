import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif

def rank_feature_importance(features, labels):
    """
    Computes feature importance using variance, RandomForest Gini importance, and mutual information.
    
    Args:
        features (np.ndarray): The feature matrix (n_samples, n_features).
        labels (np.ndarray): Cluster labels.
        
    Returns:
        dict: A dictionary containing the ranked top feature indices for each method.
    """
    n_features = features.shape[1]
    importance_report = {}
    
    # 1. Variance Ranking (unsupervised)
    variances = np.var(features, axis=0)
    variance_ranking = np.argsort(variances)[::-1]
    importance_report['variance_ranking'] = variance_ranking.tolist()
    
    # Needs at least 2 classes for supervised methods
    if len(set(labels)) >= 2:
        # 2. RandomForest Importance
        rf = RandomForestClassifier(n_estimators=50, random_state=42)
        rf.fit(features, labels)
        rf_ranking = np.argsort(rf.feature_importances_)[::-1]
        importance_report['rf_importance'] = rf_ranking.tolist()
        
        # 3. Mutual Information
        mi_scores = mutual_info_classif(features, labels, random_state=42)
        mi_ranking = np.argsort(mi_scores)[::-1]
        importance_report['mutual_information'] = mi_ranking.tolist()
    else:
        importance_report['rf_importance'] = []
        importance_report['mutual_information'] = []
        
    return importance_report
