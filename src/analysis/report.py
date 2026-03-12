def generate_biomarker_report(
    clusters, biomarker_idx, p_value, 
    quantum_metrics, classical_metrics,
    cross_val_acc, feature_rankings
):
    """
    Generates and prints a comprehensive, scientifically-styled interpretation report.
    """
    print("\\n" + "="*60)
    print(" "*10 + "FINAL BIOMARKER DISCOVERY REPORT")
    print("="*60)
    
    print(f"\\nDiscovered Clusters:           {clusters}")
    print(f"Candidate Biomarker Feature:   Index {biomarker_idx}")
    print(f"Statistical Significance:      p = {p_value:.4e}")
    
    print("\\n--- Classification Performance ---")
    print("Quantum Feature Models:")
    for model_name, metrics in quantum_metrics.items():
        print(f"  - {model_name:<18}: Acc = {metrics['accuracy']:.2f}, F1 = {metrics['f1_score']:.2f}")

    if classical_metrics:
        print("\\nClassical Baseline Models:")
        for model_name, metrics in classical_metrics.items():
             print(f"  - {model_name:<18}: Acc = {metrics['accuracy']:.2f}, F1 = {metrics['f1_score']:.2f}")
             
    print(f"\\nCross-Subject Validation Acc:  {cross_val_acc:.2%}")
    
    print("\\n--- Feature Importance Rankings (Top 3) ---")
    for method, ranks in feature_rankings.items():
        top_n = ranks[:3] if ranks else "N/A"
        print(f"  - {method:<18}: {top_n}")
        
    print("\\n" + "="*60)
    print("INTERPRETATION:")
    
    is_significant = p_value < 0.05
    is_accurate_enough = quantum_metrics and any(m['accuracy'] > 0.60 for m in quantum_metrics.values())
    
    if is_significant and is_accurate_enough:
        print(">> The discovered biomarker feature is statistically significant and provides predictive value.")
        print(">> The quantum features demonstrate capability in separating the clinical profiles.")
    elif is_significant and not is_accurate_enough:
        print(">> The biomarker feature has statistically significant mean differences between groups, ")
        print(">> but standalone classifiers struggled to build highly robust boundaries.")
    else:
        print(">> The candidate biomarker does NOT reach standard statistical significance (p >= 0.05).")
        print(">> Results should be interpreted with caution. More samples may be required.")
        
    if classical_metrics and quantum_metrics:
        q_acc = quantum_metrics.get('RandomForest', {}).get('accuracy', 0)
        c_acc = classical_metrics.get('RandomForest', {}).get('accuracy', 0)
        if q_acc > c_acc:
             print(">> Quantum features outperformed the baseline classical EEG metrics.")
        elif q_acc < c_acc:
             print(">> Classical EEG metrics outperformed the quantum features for this dataset.")
        else:
             print(">> Quantum features performed comparably to baseline classical EEG metrics.")
    print("="*60 + "\\n")
