import numpy as np

def detect_biomarker(features, labels):
    """
    Detects the most discriminative feature between two main clusters.
    
    Args:
        features (np.ndarray): The feature matrix of shape (n_samples, n_features).
        labels (np.ndarray): An array of cluster labels for each sample.
        
    Returns:
        tuple: (best_feature_idx, max_diff)
            - best_feature_idx (int): The index of the most discriminative feature.
            - max_diff (float): The absolute difference in means between the two clusters for this feature.
            
    Raises:
        ValueError: If there are fewer than 2 distinct clusters found in the labels.
    """
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2:
        raise ValueError("Need at least 2 distinct clusters to perform biomarker detection.")
        
    # We focus on the two largest/main clusters for simplicity in a binary-like comparison.
    # Count occurrences of each label
    cluster_counts = {label: np.sum(labels == label) for label in unique_labels}
    # Sort labels by count descending to get the top 2
    top_labels = sorted(cluster_counts, key=cluster_counts.get, reverse=True)[:2]
    
    cluster_0 = top_labels[0]
    cluster_1 = top_labels[1]

    # Extract features for each cluster
    features_c0 = features[labels == cluster_0]
    features_c1 = features[labels == cluster_1]
    
    # Calculate the mean of each feature across samples within the cluster
    mean_c0 = np.mean(features_c0, axis=0)
    mean_c1 = np.mean(features_c1, axis=0)
    
    # Calculate the absolute difference between the means for each feature
    diffs = np.abs(mean_c0 - mean_c1)
    
    # Find the index of the feature with the maximum difference
    best_feature_idx = np.argmax(diffs)
    max_diff = diffs[best_feature_idx]
    
    return int(best_feature_idx), float(max_diff)
