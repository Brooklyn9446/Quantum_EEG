import numpy as np
from scipy.stats import ttest_ind

def validate_biomarker(features, labels, biomarker_idx):
    """
    Performs a statistical validation (independent t-test) on the selected biomarker.
    
    Args:
        features (np.ndarray): The feature matrix of shape (n_samples, n_features).
        labels (np.ndarray): An array of cluster labels for each sample.
        biomarker_idx (int): The index of the feature to validate.
        
    Returns:
        tuple: (t_stat, p_value)
            - t_stat (float): The computed t-statistic.
            - p_value (float): The computed p-value denoting statistical significance.
    """
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2:
        raise ValueError("Need at least 2 distinct clusters to perform statistical validation.")
        
    # As with detection, focus on the two main clusters
    cluster_counts = {label: np.sum(labels == label) for label in unique_labels}
    top_labels = sorted(cluster_counts, key=cluster_counts.get, reverse=True)[:2]
    
    cluster_0 = top_labels[0]
    cluster_1 = top_labels[1]
    
    # Extract only the biomarker feature column for each cluster
    b_features_c0 = features[labels == cluster_0, biomarker_idx]
    b_features_c1 = features[labels == cluster_1, biomarker_idx]
    
    # Perform independent t-test
    t_stat, p_value = ttest_ind(b_features_c0, b_features_c1, equal_var=False)
    
    return float(t_stat), float(p_value)
