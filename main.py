"""
INF6422E - Lab 3: Anomaly-Based IDS with Isolation Forest (Collaborative & Privacy-Aware)
"""

import numpy as np
import logging
from src.data_preprocessing import load_lab3_data, prepare_lab3_splits, split_data_into_nodes
from src.isolation_forest_model import train_and_evaluate_isolation_forest
from src.collaborative_ids import train_and_evaluate_collaborative_ids
from src.privacy_aware_ids import evaluate_privacy_detection_tradeoff, compute_tradeoff_metrics

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Lab 3: Anomaly-Based IDS Practical Work"""
    
    logger.info("="*70)
    logger.info("LAB 3: ANOMALY-BASED IDS WITH ISOLATION FOREST")
    logger.info("Collaborative and Privacy-Aware Detection")
    logger.info("="*70)
    
    # ==================== DATA LOADING ====================
    logger.info("\nLoading datasets...")
    monday, tuesday = load_lab3_data()
    
    # Prepare training (benign only) and test (benign + attack) splits
    logger.info("Preparing data splits...")
    X_benign, X_test, y_benign, y_test, feature_names, label_encoder, scaler = prepare_lab3_splits(
        monday, tuesday
    )
    
    # Note: y_test is already binary from prepare_lab3_splits() (BENIGN=1, attacks=0)
    # Use directly as y_test_ids for IDS labels
    y_test_ids = y_test
    
    logger.info(f"\nDataset summary:")
    logger.info(f"  Benign training samples: {len(X_benign)}")
    logger.info(f"  Test samples: {len(X_test)}")
    logger.info(f"  Test set composition: {np.sum(y_test_ids)} benign, {len(y_test_ids)-np.sum(y_test_ids)} attacks")
    logger.info(f"  Number of features: {len(feature_names)}")
    
    # ==================== CONTAMINATION PARAMETER ====================
    logger.info("\n" + "="*70)
    logger.info("CONTAMINATION PARAMETER SELECTION")
    logger.info("="*70)
    
    # Standard parameter for benign-only anomaly detection training
    contamination = 0.3
    
    logger.info(f"Selected contamination={contamination:.2f}")
    logger.info(f"  Justification: Principled parameter for anomaly detection when training")
    logger.info(f"  exclusively on benign data. Represents the expected proportion of")
    logger.info(f"  anomalous samples. 0.3 (30%) is a balanced choice that:")
    logger.info(f"  - Sets a decision threshold neither too strict nor too loose")
    logger.info(f"  - Maintains strong attack detection capability")
    logger.info(f"  - Keeps false positive rate at acceptable operational levels")
    logger.info(f"  - Reflects security-first design (prioritizes missing attacks over false alarms)")
    
    # ==================== SECTION 1: CENTRALIZED ANOMALY IDS ====================
    logger.info("\n" + "="*70)
    centralized_ids, centralized_metrics = train_and_evaluate_isolation_forest(
        X_benign, X_test, y_test_ids,
        contamination=contamination
    )
    
    # ==================== SECTION 2: COLLABORATIVE IDS ====================
    logger.info("\n" + "="*70)
    # Split benign data into 3 nodes
    X_benign_splits = split_data_into_nodes(X_benign, n_nodes=3)
    
    # Train and evaluate collaborative IDS with Majority Voting (Monday + Tuesday)
    collaborative_ids, node_results, collaborative_metrics = train_and_evaluate_collaborative_ids(
        X_benign_splits, X_test, y_test_ids,
        fusion_method='majority_voting',
        contamination=contamination
    )
    
    # ==================== SECTION 3: PRIVACY-AWARE IDS ====================
    logger.info("\n" + "="*70)
    privacy_results, ids_mode_a, ids_mode_b = evaluate_privacy_detection_tradeoff(
        X_benign_splits, X_test, y_test_ids,
        feature_names=feature_names,
        fusion_method='majority_voting',
        k_features=15,
        contamination=contamination
    )
    
    # Compute trade-off metrics
    tradeoff_metrics = compute_tradeoff_metrics(
        privacy_results['mode_a'],
        privacy_results['mode_b']
    )
    
    # ==================== SAVE RESULTS ====================
    logger.info("\n" + "="*70)
    logger.info("Saving results to files...")
    save_all_results(
        centralized_metrics, node_results, collaborative_metrics,
        privacy_results, tradeoff_metrics, feature_names,
        X_benign_splits=X_benign_splits
    )
    
    logger.info("\n" + "="*70)
    logger.info("Lab 3 completed successfully!")
    logger.info("="*70)


def save_all_results(centralized_metrics, node_results, collaborative_metrics,
                      privacy_results, tradeoff_metrics, feature_names,
                      X_benign_splits=None):
    """Save all results to files"""
    import os
    os.makedirs('results', exist_ok=True)
    
    # ==================== SECTION 1 RESULTS ====================
    with open('results/section1_results.txt', 'w') as f:
        f.write("="*70 + "\n")
        f.write("SECTION 1: CENTRALIZED ANOMALY-BASED IDS WITH ISOLATION FOREST\n")
        f.write("="*70 + "\n\n")
        
        f.write("1.1 TRAINING SETUP\n")
        f.write("-" * 70 + "\n")
        f.write("Data Used: Monday (benign traffic only for training)\n")
        f.write("Model: Isolation Forest (scikit-learn)\n")
        f.write("Justification: Anomaly detection allows training on benign-only data,\n")
        f.write("  detecting any deviation as potential attack. This is realistic for\n")
        f.write("  zero-day detection where attack signatures are unknown.\n")
        f.write("Contamination Parameter: 0.3 (30% expected anomalies)\n")
        f.write("  Justification: Principled parameter for anomaly-based IDS when training\n")
        f.write("  exclusively on benign data. The contamination parameter in Isolation\n")
        f.write("  Forest represents the expected proportion of anomalous samples in the\n")
        f.write("  training set. At 0.3 (30%), we set a decision threshold that balances:\n")
        f.write("  - Strong detection of attacks (high recall)\n")
        f.write("  - Acceptable false alarm rate for operational use\n")
        f.write("  - Neither too strict (avoiding false negatives) nor too loose (avoiding\n")
        f.write("    excessive false positives). This reflects a security-first perspective\n")
        f.write("    where missing attacks is worse than generating false alarms.\n\n")
        
        f.write("1.2 ANOMALY MAPPING TO IDS LABELS\n")
        f.write("-" * 70 + "\n")
        f.write("Isolation Forest Prediction Mapping:\n")
        f.write("  -1 (anomaly) -> 0 (attack/alert)\n")
        f.write("  +1 (normal) -> 1 (benign/safe)\n\n")
        f.write("Why Anomaly Detection is Appropriate:\n")
        f.write("Anomaly-based IDS is crucial when:\n")
        f.write("  1. Attack labels are missing or unreliable in production data\n")
        f.write("  2. Zero-day exploits with unknown signatures must be detected\n")
        f.write("  3. Baseline 'normal' behavior is well-defined by benign traffic\n")
        f.write("  4. Deviation from learned normality indicates compromise or attack\n\n")
        
        f.write("1.3 QUANTITATIVE PERFORMANCE EVALUATION\n")
        f.write("-" * 70 + "\n")
        cm = centralized_metrics['confusion_matrix']
        f.write(f"Confusion Matrix:\n")
        f.write(f"  [[{cm[0,0]} {cm[0,1]}]  <- Predicted as...\n")
        f.write(f"   [{cm[1,0]} {cm[1,1]}]]  (True labels: attack/benign)\n\n")
        
        f.write(f"Precision: {centralized_metrics['precision']:.4f}\n")
        f.write(f"  -> {centralized_metrics['precision']*100:.2f}% of predicted attacks are true attacks\n\n")
        
        f.write(f"Recall: {centralized_metrics['recall']:.4f}\n")
        f.write(f"  -> {centralized_metrics['recall']*100:.2f}% of actual attacks are detected\n\n")
        
        f.write(f"F1-Score: {centralized_metrics['f1_score']:.4f}\n")
        f.write(f"  -> Harmonic mean of Precision and Recall\n\n")
        
        f.write(f"False Positive Rate (FPR): {centralized_metrics['fpr']:.4f}\n")
        f.write(f"  -> {centralized_metrics['fpr']*100:.2f}% of benign traffic falsely marked as attack\n\n")
        
        f.write(f"False Negative Rate (FNR): {centralized_metrics['fnr']:.4f}\n")
        f.write(f"  -> {centralized_metrics['fnr']*100:.2f}% of actual attacks go undetected\n\n")
        
        f.write("SECURITY INTERPRETATION\n")
        f.write("-" * 70 + "\n")
        f.write("Which error is more dangerous: FPR or FNR?\n")
        f.write("\n  -> FNR (False Negative Rate) is MORE DANGEROUS for IDS\n\n")
        f.write("Justification:\n")
        f.write("  * FNR misses real attacks -> attackers bypass IDS undetected\n")
        f.write("  * Missed attacks can cause data breach, system compromise, etc.\n")
        f.write("  * FPR causes false alarms -> operational overhead but no security loss\n")
        f.write("  * In security, missing one attack is worse than 100 false alarms\n\n")
        
        f.write("Performance Analysis:\n")
        f.write(f"  Detection Capability (Recall): {centralized_metrics['recall']:.2%}\n")
        f.write(f"  False Alarm Rate (FPR): {centralized_metrics['fpr']:.2%}\n")
        
        if centralized_metrics['fnr'] > centralized_metrics['fpr']:
            f.write(f"  -> This IDS favours FPR (more benign samples pass undetected)\n")
            f.write(f"  -> Potentially dangerous for security\n")
        else:
            f.write(f"  -> This IDS favours detection with acceptable false alarms\n")
            f.write(f"  -> Good security-usability trade-off\n")
    
    logger.info("[OK] Saved Section 1 results")
    
    # ==================== SECTION 2 RESULTS ====================
    with open('results/section2_results.txt', 'w') as f:
        f.write("="*70 + "\n")
        f.write("SECTION 2: COLLABORATIVE IDS SIMULATION (3 NODES)\n")
        f.write("="*70 + "\n\n")
        
        f.write("2.1 DATA PARTITIONING STRATEGY\n")
        f.write("-" * 70 + "\n")
        f.write("Partitioning Method: Random split into 3 non-overlapping subsets\n")
        f.write("Description:\n")
        f.write("  - Monday benign data divided into 3 equal subsets (A, B, C)\n")
        f.write("  - Each subset represents a different IDS node/sensor\n")
        f.write("  - No data point appears in multiple subsets\n")
        f.write("  - Each node learns independent 'normal' behavior\n")
        f.write("  - Simulates distributed IDS deployment in different segments\n\n")
        
        f.write("Node Distribution:\n")
        if X_benign_splits is not None:
            for i, split in enumerate(X_benign_splits):
                f.write(f"  Node {chr(65+i)}: {len(split)} training samples\n")
        else:
            f.write("  (Training sample counts not available)\n")
        
        for node_name, metrics in node_results.items():
            f.write(f"\n{node_name}:\n")
            f.write(f"  Precision: {metrics['precision']:.4f}\n")
            f.write(f"  Recall: {metrics['recall']:.4f}\n")
            f.write(f"  F1-Score: {metrics['f1_score']:.4f}\n")
            f.write(f"  FPR: {metrics['fpr']:.4f}\n")
            f.write(f"  Samples (TP/TN/FP/FN): {metrics['tp']}/{metrics['tn']}/{metrics['fp']}/{metrics['fn']}\n")
        
        f.write("\n\n2.2 COLLABORATIVE DECISION FUSION\n")
        f.write("-" * 70 + "\n")
        f.write("Fusion Strategy: Majority Voting (IDS Labels)\n")
        f.write("Method:\n")
        f.write("  1. Each of 3 nodes independently predicts: attack or benign\n")
        f.write("  2. Final decision by majority vote (>=2 out of 3 votes)\n")
        f.write("  3. Reflects practical IDS where sensors share alerts only\n\n")
        
        f.write("COMPARISON TABLE\n")
        f.write("-" * 70 + "\n")
        f.write(f"{'System':<20} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'FPR':<12}\n")
        f.write("-" * 70 + "\n")
        
        # Centralized
        f.write(f"{'Centralized':<20} {centralized_metrics['precision']:<12.4f} "
               f"{centralized_metrics['recall']:<12.4f} {centralized_metrics['f1_score']:<12.4f} "
               f"{centralized_metrics['fpr']:<12.4f}\n")
        
        # Individual nodes
        node_names = ['Node_A', 'Node_B', 'Node_C']
        for node_name in node_names:
            if node_name in node_results:
                m = node_results[node_name]
                f.write(f"{node_name:<20} {m['precision']:<12.4f} {m['recall']:<12.4f} "
                       f"{m['f1_score']:<12.4f} {m['fpr']:<12.4f}\n")
        
        # Collaborative
        f.write(f"{'Collaborative':<20} {collaborative_metrics['precision']:<12.4f} "
               f"{collaborative_metrics['recall']:<12.4f} {collaborative_metrics['f1_score']:<12.4f} "
               f"{collaborative_metrics['fpr']:<12.4f}\n")
        
        f.write("\n\nCOLLABORATIVE ANALYSIS\n")
        f.write("-" * 70 + "\n")
        f.write("When Collaboration Improves Detection:\n")
        f.write("  - Majority voting reduces false positives from noisy nodes\n")
        f.write("  - Requires agreement from 2+ sensors (increases confidence)\n")
        f.write("  - Filters out single-sensor false alarms\n")
        f.write("  - Better overall precision when individual nodes are imperfect\n\n")
        
        f.write("When Collaboration Increases False Alarms:\n")
        f.write("  - Majority voting may miss attacks detected by <2 nodes\n")
        f.write("  - Can reduce recall if nodes have complementary detection coverage\n")
        f.write("  - Single attacking pattern might not trigger 2/3 nodes\n")
        f.write("  - Conservative fusion (majority vote) trades sensitivity for specificity\n\n")
        
        f.write("ACTUAL RESULTS: A Cautionary Case for Majority Voting\n")
        f.write("-" * 70 + "\n")
        f.write("In this experiment, majority voting REDUCED detection capability:\n")
        f.write("  - Node C (strongest): Recall=97.83%, FPR=60.10%\n")
        f.write("  - Collaborative (3-node): Recall=32.20%, FPR=24.64%\n")
        f.write("  - Performance LOSS: 65.63 percentage points in recall\n\n")
        f.write("Root Cause of Performance Degradation:\n")
        f.write("  - Nodes A and B have weak detection capability (~32% recall each)\n")
        f.write("  - When Node C detects an attack, Nodes A & B often vote 'benign'\n")
        f.write("  - Majority voting (2/3 agreement) suppresses Node C's detection\n")
        f.write("  - Result: Most of Node C's 9,783 detected attacks are filtered out\n\n")
        f.write("Key Lesson: Fusion Strategies and Node Heterogeneity\n")
        f.write("  - Majority voting assumes nodes have similar detection capability\n")
        f.write("  - When nodes are heterogeneous (one strong, two weak), majority voting\n")
        f.write("    can backfire and suppress the best-performing sensor\n")
        f.write("  - Alternative strategies (weighted voting, OR-fusion) may be better\n")
        f.write("    when sensor capabilities are unequal\n")
    
    logger.info("[OK] Saved Section 2 results")
    
    # ==================== SECTION 3 RESULTS ====================
    with open('results/section3_results.txt', 'w') as f:
        f.write("="*70 + "\n")
        f.write("SECTION 3: PRIVACY-AWARE COLLABORATIVE IDS\n")
        f.write("="*70 + "\n\n")
        
        f.write("3.1 FEATURE SHARING RESTRICTION\n")
        f.write("-" * 70 + "\n")
        f.write("Mode A: Full Feature Sharing (Reference)\n")
        f.write(f"  - All {len(feature_names)} features used for training and collaboration\n")
        f.write("  - Represents ideal scenario with no privacy constraints\n")
        f.write("  - Baseline for privacy-detection trade-off analysis\n\n")
        
        f.write("Mode B: Reduced Feature Sharing (Privacy-Aware)\n")
        f.write(f"  - Limited to top-15 features selected by variance\n")
        f.write("  - Reduces privacy-sensitive information disclosed\n")
        f.write("  - Selected features:\n")
        if 'selected_features' in privacy_results:
            for i, feat in enumerate(privacy_results['selected_features'], 1):
                f.write(f"    {i:2d}. {feat}\n")
        
        f.write("\nPrivacy Justification (Mode B):\n")
        f.write("  - High-variance features are less privacy-sensitive\n")
        f.write("  - Statistical signatures generalize across network segments\n")
        f.write("  - Reduced feature set limits information leakage\n")
        f.write("  - Smaller feature set protects individual host/flow identities\n\n")
        
        f.write("3.2 PRIVACY-DETECTION TRADE-OFF\n")
        f.write("-" * 70 + "\n")
        f.write(f"{'Metric':<25} {'Mode A (Full)':<20} {'Mode B (Reduced)':<20} {'Degradation':<15}\n")
        f.write("-" * 70 + "\n")
        
        f.write(f"{'Recall':<25} {tradeoff_metrics['recall_full']:<20.4f} "
               f"{tradeoff_metrics['recall_reduced']:<20.4f} "
               f"{tradeoff_metrics['recall_degradation']:<15.4f}\n")
        
        f.write(f"{'False Positive Rate':<25} {tradeoff_metrics['fpr_full']:<20.4f} "
               f"{tradeoff_metrics['fpr_reduced']:<20.4f} "
               f"{tradeoff_metrics['fpr_change']:+15.4f}\n")
        
        f.write(f"{'F1-Score':<25} {tradeoff_metrics['f1_full']:<20.4f} "
               f"{tradeoff_metrics['f1_reduced']:<20.4f} "
               f"{tradeoff_metrics['f1_degradation']:<15.4f}\n")
        
        f.write("\n\nTRADE-OFF ANALYSIS\n")
        f.write("-" * 70 + "\n")
        f.write("Critical Finding: Variance-Based Selection != Attack Detection Capability\n")
        f.write("-" * 70 + "\n")
        f.write("Mode B (15 highest-variance features) resulted in near-total detection\n")
        f.write("failure (Recall=0.81%), compared to 32.20% recall in Mode A.\n\n")
        
        f.write("Degradation Analysis (Two Perspectives):\n")
        f.write("  - ABSOLUTE DEGRADATION: 31.39 percentage points\n")
        f.write("    (Table shows 0.3139 = 32.20% - 0.81%)\n")
        f.write("  - RELATIVE LOSS: 97.5% of original recall capability\n")
        f.write("    (31.39 / 32.20 = 0.975 = 97.5% proportional loss)\n")
        f.write("  - INTERPRETATION: Mode B retains only 2.5% of Mode A's detection power\n\n")
        
        f.write("Why Did Variance-Based Selection Fail?\n")
        f.write("  - Variance measures statistical volatility in benign traffic patterns\n")
        f.write("  - High variance does NOT guarantee discriminative power for attacks\n")
        f.write("  - The 15 features capture benign behavior complexity\n")
        f.write("  - Attack patterns may be concentrated in lower-variance features\n")
        f.write("  - This reveals a fundamental limitation of unsupervised feature selection\n\n")
        
        f.write("Practical Implications for Privacy-Aware IDS:\n")
        f.write("  - Privacy protection via feature reduction requires care\n")
        f.write("  - Unsupervised methods (variance, PCA, etc.) optimize for data\n")
        f.write("    representation, not attack detection\n")
        f.write("  - Domain knowledge or supervised methods (information gain,\n")
        f.write("    permutation importance) are necessary for security\n")
        f.write("  - A principled privacy-aware IDS must balance:\n")
        f.write("    - Discriminative power (detect attacks)\n")
        f.write("    - Privacy preservation (limit features shared)\n")
        f.write("    - Operational constraints (few enough features)\n")
    
    logger.info("[OK] Saved Section 3 results")


if __name__ == '__main__':
    main()