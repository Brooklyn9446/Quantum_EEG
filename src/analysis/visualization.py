import os
import numpy as np
import matplotlib.pyplot as plt

def plot_biomarker(features, labels, biomarker_idx, output_dir="output"):
    """
    Generates and saves visualisations for the discovered biomarker.
    
    Args:
        features (np.ndarray): The feature matrix of shape (n_samples, n_features).
        labels (np.ndarray): An array of cluster labels for each sample.
        biomarker_idx (int): The index of the feature to plot.
        output_dir (str): Directory where the plots will be saved.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    unique_labels = np.unique(labels)
    
    # 1. Histogram comparing feature distributions between clusters
    plt.figure(figsize=(10, 6))
    for label in unique_labels:
        cluster_data = features[labels == label, biomarker_idx]
        plt.hist(cluster_data, bins=20, alpha=0.6, label=f'Cluster {label}', density=True)
        
    plt.title(f'Distribution of Biomarker Feature (Index {biomarker_idx})')
    plt.xlabel('Feature Value')
    plt.ylabel('Density')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    hist_path = os.path.join(output_dir, f'biomarker_hist_feature_{biomarker_idx}.png')
    plt.savefig(hist_path, bbox_inches='tight')
    plt.close()
    
    # 2. Scatter plot mapping the sample index to feature value colored by cluster
    plt.figure(figsize=(10, 6))
    for label in unique_labels:
        indices = np.where(labels == label)[0]
        cluster_data = features[indices, biomarker_idx]
        plt.scatter(indices, cluster_data, label=f'Cluster {label}', alpha=0.7, s=50)
        
    plt.title(f'Scatter Plot of Biomarker Feature (Index {biomarker_idx})')
    plt.xlabel('Sample Index')
    plt.ylabel('Feature Value')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    scatter_path = os.path.join(output_dir, f'biomarker_scatter_feature_{biomarker_idx}.png')
    plt.savefig(scatter_path, bbox_inches='tight')
    plt.close()
    
    print(f"Visualizations saved to {output_dir}/")
