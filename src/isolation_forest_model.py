"""
Lab 3, Section 1: Centralized Anomaly-Based IDS with Isolation Forest
"""

import logging
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('isolation_forest.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


class CentralizedAnomalyIDS:
    """Centralized Isolation Forest-based Anomaly Detection IDS"""
    
    def __init__(self, contamination=0.05, random_state=42, n_estimators=100):
        """
        Initialize Isolation Forest model
        
        Args:
            contamination: Percentage of anomalies in the dataset (default: 0.05 = 5%)
            random_state: Random seed for reproducibility
            n_estimators: Number of trees in the forest
        """
        self.contamination = contamination
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.model = IsolationForest(
            contamination=contamination,
            random_state=random_state,
            n_estimators=n_estimators,
            n_jobs=-1
        )
        logger.info(f"Initialized Isolation Forest with contamination={contamination}")
    
    def train(self, X_benign):
        """Train on benign traffic only"""
        logger.info(f"Training Isolation Forest on {len(X_benign)} benign samples")
        self.model.fit(X_benign)
        logger.info("Training completed")
        return self
    
    def predict_anomaly(self, X):
        """
        Predict anomalies: -1 (anomaly), +1 (normal)
        Maps to IDS labels: -1 → attack, +1 → benign
        """
        return self.model.predict(X)
    
    def get_anomaly_scores(self, X):
        """Get decision function scores (lower = more anomalous)"""
        return self.model.score_samples(X)
    
    def predict_ids_labels(self, X):
        """
        Predict IDS labels (0=attack, 1=benign)
        Maps Isolation Forest output (-1, +1) to IDS labels
        """
        anomaly_pred = self.predict_anomaly(X)
        # -1 (anomaly) → 0 (attack), +1 (normal) → 1 (benign)
        ids_labels = np.where(anomaly_pred == -1, 0, 1)
        return ids_labels
    
    def evaluate(self, X_test, y_test_true):
        """
        Evaluate IDS performance on test set.
        Returns metrics dictionary with precision, recall, F1, FPR, FNR.
        Measures attack detection capability (pos_label=0).
        """
        logger.info("Evaluating Centralized Anomaly IDS...")
        
        y_pred_ids = self.predict_ids_labels(X_test)
        
        # Check prediction distribution
        pred_0_count = np.sum(y_pred_ids == 0)
        pred_1_count = np.sum(y_pred_ids == 1)
        logger.info(f"Prediction distribution: {pred_0_count} attacks, {pred_1_count} benign")
        
        # Compute confusion matrix for attack detection (pos_label=0)
        cm = confusion_matrix(y_test_true, y_pred_ids, labels=[0, 1])
        # cm[0,0]=TP, cm[0,1]=FN, cm[1,0]=FP, cm[1,1]=TN
        
        tp = cm[0, 0]
        fn = cm[0, 1]
        fp = cm[1, 0]
        tn = cm[1, 1]
        
        # Metrics for attack detection
        precision = precision_score(y_test_true, y_pred_ids, pos_label=0, zero_division=0)
        recall = recall_score(y_test_true, y_pred_ids, pos_label=0, zero_division=0)
        f1 = f1_score(y_test_true, y_pred_ids, pos_label=0, zero_division=0)
        
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
        
        logger.info(f"TP={tp}, FN={fn}, FP={fp}, TN={tn}")
        logger.info(f"Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")
        logger.info(f"FPR: {fpr:.4f}, FNR: {fnr:.4f}")
        
        metrics = {
            'confusion_matrix': cm,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'fpr': fpr,
            'fnr': fnr,
            'tp': tp,
            'tn': tn,
            'fp': fp,
            'fn': fn
        }
        
        return metrics


def train_and_evaluate_isolation_forest(X_benign, X_test, y_test, contamination=0.05):
    """
    Train centralized Isolation Forest IDS and evaluate performance
    
    Args:
        X_benign: Benign training data
        X_test: Test data (mixture of benign and attack)
        y_test: True labels (0=attack, 1=benign in IDS format)
        contamination: Expected proportion of anomalies in test set
    
    Returns:
        model: Trained CentralizedAnomalyIDS
        metrics: Performance metrics dict
    """
    logger.info("="*60)
    logger.info("SECTION 1: CENTRALIZED ANOMALY-BASED IDS")
    logger.info("="*60)
    
    # Initialize and train model
    ids = CentralizedAnomalyIDS(contamination=contamination, random_state=42)
    ids.train(X_benign)
    
    # Evaluate
    metrics = ids.evaluate(X_test, y_test)
    
    return ids, metrics
