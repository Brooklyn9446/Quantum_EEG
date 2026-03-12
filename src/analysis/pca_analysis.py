import os
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

def perform_pca_analysis(features, labels, output_dir="output"):
    """
    Performs PCA down to 2 components, saving a scatter plot and returning the explained variance.
    
    Args:
        features (np.ndarray): The feature matrix (n_samples, n_features).
        labels (np.ndarray): Cluster labels.
        output_dir (str): Directory where the PCA plot will be saved.
        
    Returns:
        list: The explained variance ratio of the two principal components.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Number of components cannot exceed number of features or samples
    n_components = min(2, features.shape[0], features.shape[1])
    
    pca = PCA(n_components=n_components, random_state=42)
    pca_features = pca.fit_transform(features)
    
    variance_ratio = pca.explained_variance_ratio_.tolist()
    
    if n_components >= 2:
        plt.figure(figsize=(10, 6))
        scatter = plt.scatter(pca_features[:, 0], pca_features[:, 1], c=labels, cmap='viridis', alpha=0.8, s=60)
        plt.xlabel(f'Principal Component 1 ({variance_ratio[0]*100:.1f}%)')
        plt.ylabel(f'Principal Component 2 ({variance_ratio[1]*100:.1f}%)')
        plt.title('PCA of Quantum Features')
        plt.colorbar(scatter, label='Cluster Labels')
        plt.grid(True, alpha=0.3)
        
        pca_path = os.path.join(output_dir, 'pca_scatter.png')
        plt.savefig(pca_path, bbox_inches='tight')
        plt.close()
        
        print(f"PCA scatter plot saved to {output_dir}/")
        
    return variance_ratio
