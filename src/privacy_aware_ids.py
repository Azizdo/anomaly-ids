"""
Lab 3, Section 3: Privacy-Aware Collaborative IDS (Limited Feature Sharing)
"""

import logging
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
from .collaborative_ids import CollaborativeIDS

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('privacy_aware_ids.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


class PrivacyAwareCollaborativeIDS:
    """Collaborative IDS with privacy-constrained feature sharing"""
    
    def __init__(self, feature_names, selected_features=None, contamination=0.05):
        """
        Initialize Privacy-Aware Collaborative IDS
        
        Args:
            feature_names: List of all feature names
            selected_features: List of features to use (None = all features)
            contamination: Expected anomaly proportion
        """
        self.feature_names = feature_names
        self.selected_features = selected_features
        self.all_features = feature_names.copy() if selected_features is None else selected_features
        self.contamination = contamination
        
        logger.info(f"Privacy-Aware IDS initialized with {len(self.all_features)} features")
        if selected_features:
            logger.info(f"Selected features: {selected_features[:10]}... ({len(selected_features)} total)")
    
    def select_top_k_features(self, X_benign, k=15):
        """
        Select top-k features based on variance/importance
        Assumption: High variance features are more discriminative
        """
        logger.info(f"Selecting top-{k} features based on variance...")
        
        # Compute variance of each feature
        variances = np.var(X_benign, axis=0)
        top_indices = np.argsort(variances)[-k:]  # Top k by variance
        
        # Map to feature names
        top_features = [self.feature_names[i] for i in sorted(top_indices)]
        self.selected_features = top_features
        
        logger.info(f"Top-{k} selected features: {top_features[:5]}... (showing first 5)")
        return top_features
    
    def select_features_by_category(self, category_features):
        """
        Select features from specific categories
        e.g., Flow-based features considered less privacy-sensitive
        
        Args:
            category_features: Dict mapping feature names to selected names
        """
        logger.info(f"Selecting features by category...")
        self.selected_features = category_features
        logger.info(f"Selected {len(category_features)} features")
        return category_features
    
    def get_feature_indices(self):
        """Get column indices of selected features"""
        if self.selected_features is None:
            return np.arange(len(self.feature_names))
        
        indices = [
            i for i, fname in enumerate(self.feature_names)
            if fname in self.selected_features
        ]
        return np.array(indices)
    
    def filter_features(self, X):
        """Filter data to contain only selected features"""
        if self.selected_features is None:
            return X
        
        indices = self.get_feature_indices()
        return X[:, indices]
    
    def evaluate_mode(self, X_benign_splits, X_test, y_test, 
                     fusion_method='majority_voting', mode_name='Mode'):
        """
        Evaluate collaborative IDS with current feature selection
        
        Args:
            X_benign_splits: List of benign data subsets for each node
            X_test: Test data
            y_test: True labels
            fusion_method: Fusion strategy
            mode_name: Description of this mode (for logging)
        
        Returns:
            collaborative_metrics: Performance metrics
        """
        logger.info(f"Evaluating {mode_name} with {len(self.all_features)} features...")
        
        # Filter features
        X_benign_filtered = [self.filter_features(X) for X in X_benign_splits]
        X_test_filtered = self.filter_features(X_test)
        
        # Create and train collaborative IDS with filtered features
        collaborative = CollaborativeIDS(
            n_nodes=len(X_benign_filtered),
            contamination=self.contamination
        )
        collaborative.train_nodes(X_benign_filtered)
        
        # Evaluate
        metrics = collaborative.evaluate_collaborative(
            X_test_filtered, y_test,
            fusion_method=fusion_method
        )
        
        return metrics


def evaluate_privacy_detection_tradeoff(X_benign_splits, X_test, y_test, 
                                        feature_names, fusion_method='majority_voting',
                                        k_features=15, contamination=0.05):
    """
    Evaluate privacy-detection trade-off by comparing full vs reduced feature sets
    
    Args:
        X_benign_splits: List of benign data subsets
        X_test: Test data
        y_test: True labels
        feature_names: List of feature names
        fusion_method: Fusion strategy
        k_features: Number of top features to select
        contamination: Expected anomaly proportion
    
    Returns:
        results: Dict with Mode A and Mode B results
    """
    logger.info("="*60)
    logger.info("SECTION 3: PRIVACY-AWARE COLLABORATIVE IDS")
    logger.info("="*60)
    
    results = {}
    
    # Mode A: Full Feature Sharing (Reference)
    logger.info("\nMode A: Full Feature Sharing (Reference Scenario)")
    logger.info("-" * 50)
    ids_mode_a = PrivacyAwareCollaborativeIDS(
        feature_names=feature_names,
        selected_features=None,  # All features
        contamination=contamination
    )
    metrics_a = ids_mode_a.evaluate_mode(
        X_benign_splits, X_test, y_test,
        fusion_method=fusion_method,
        mode_name="Mode A (Full Features)"
    )
    results['mode_a'] = metrics_a
    
    # Mode B: Reduced Feature Sharing (Privacy-Aware)
    logger.info("\nMode B: Reduced Feature Sharing (Privacy-Aware Scenario)")
    logger.info("-" * 50)
    ids_mode_b = PrivacyAwareCollaborativeIDS(
        feature_names=feature_names,
        contamination=contamination
    )
    
    # Select top-k features (less privacy-sensitive)
    selected_features = ids_mode_b.select_top_k_features(
        np.vstack(X_benign_splits),
        k=k_features
    )
    
    metrics_b = ids_mode_b.evaluate_mode(
        X_benign_splits, X_test, y_test,
        fusion_method=fusion_method,
        mode_name=f"Mode B (Top-{k_features} Features)"
    )
    results['mode_b'] = metrics_b
    results['selected_features'] = selected_features
    
    return results, ids_mode_a, ids_mode_b


def compute_tradeoff_metrics(metrics_a, metrics_b):
    """
    Compute privacy-detection trade-off metrics
    
    Returns comparison of performance degradation
    """
    logger.info("\nPrivacy-Detection Trade-off Analysis:")
    logger.info("-" * 50)
    
    # Performance comparison
    recall_a = metrics_a['recall']
    recall_b = metrics_b['recall']
    recall_degradation = recall_a - recall_b
    
    fpr_a = metrics_a['fpr']
    fpr_b = metrics_b['fpr']
    fpr_change = fpr_b - fpr_a
    
    f1_a = metrics_a['f1_score']
    f1_b = metrics_b['f1_score']
    f1_degradation = f1_a - f1_b
    
    logger.info(f"Recall degradation: {recall_degradation:.4f} ({recall_a:.4f} -> {recall_b:.4f})")
    logger.info(f"FPR change: +{fpr_change:.4f} ({fpr_a:.4f} -> {fpr_b:.4f})")
    logger.info(f"F1 degradation: {f1_degradation:.4f} ({f1_a:.4f} -> {f1_b:.4f})")
    
    tradeoff = {
        'recall_full': recall_a,
        'recall_reduced': recall_b,
        'recall_degradation': recall_degradation,
        'fpr_full': fpr_a,
        'fpr_reduced': fpr_b,
        'fpr_change': fpr_change,
        'f1_full': f1_a,
        'f1_reduced': f1_b,
        'f1_degradation': f1_degradation
    }
    
    return tradeoff
