from sklearn.cluster import KMeans

def cluster_features(features, n_clusters=3):
    model = KMeans(n_clusters=n_clusters)
    labels = model.fit_predict(features)
    return labels, model