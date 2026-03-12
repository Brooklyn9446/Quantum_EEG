from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
import warnings

def evaluate_classifiers(features, labels):
    """
    Trains and evaluates standard classifiers (SVM, RF, LR) to compute performance metrics.
    
    Args:
        features (np.ndarray): The extracted feature matrix.
        labels (np.ndarray): The target cluster or ground truth labels.
        
    Returns:
        dict: A dictionary of classification metrics for each model.
    """
    metrics_report = {}
    
    # Check if we have enough distinct samples to split
    if len(features) < 10 or len(set(labels)) < 2:
        warnings.warn("Dataset too small or lacks multiple classes for meaningful train-test split.")
        return metrics_report

    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.3, random_state=42, stratify=labels)

    models = {
        'SVM': SVC(kernel='linear', random_state=42),
        'RandomForest': RandomForestClassifier(n_estimators=50, random_state=42),
        'LogisticRegression': LogisticRegression(max_iter=1000, random_state=42)
    }

    for name, model in models.items():
        # Train the model
        model.fit(X_train, y_train)
        
        # Predict
        y_pred = model.predict(X_test)
        
        # Compute metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        
        metrics_report[name] = {
            'accuracy': acc,
            'precision': prec,
            'recall': rec,
            'f1_score': f1
        }
        
    return metrics_report
