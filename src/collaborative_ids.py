"""
Lab 3, Section 2: Collaborative IDS Simulation (3 Nodes)
"""

import logging
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
from .isolation_forest_model import CentralizedAnomalyIDS

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('collaborative_ids.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


class CollaborativeIDSNode:
    """Single IDS node in collaborative architecture"""
    
    def __init__(self, node_id, contamination=0.05, random_state=42):
        self.node_id = node_id
        self.model = CentralizedAnomalyIDS(
            contamination=contamination, 
            random_state=random_state
        )
        self.metrics = None
    
    def train(self, X_benign):
        """Train node on benign data subset"""
        self.model.train(X_benign)
        return self
    
    def predict_ids_labels(self, X):
        """Predict IDS labels (0=attack, 1=benign)"""
        return self.model.predict_ids_labels(X)
    
    def get_anomaly_scores(self, X):
        """Get anomaly scores"""
        return self.model.get_anomaly_scores(X)
    
    def evaluate(self, X_test, y_test_true):
        """Evaluate node performance"""
        y_pred_ids = self.predict_ids_labels(X_test)
        
        cm = confusion_matrix(y_test_true, y_pred_ids, labels=[0, 1])
        # cm[0,0]=TP, cm[0,1]=FN, cm[1,0]=FP, cm[1,1]=TN
        tp = cm[0, 0]
        fn = cm[0, 1]
        fp = cm[1, 0]
        tn = cm[1, 1]
        
        # Measure attack detection (pos_label=0)
        precision = precision_score(y_test_true, y_pred_ids, pos_label=0, zero_division=0)
        recall = recall_score(y_test_true, y_pred_ids, pos_label=0, zero_division=0)
        f1 = f1_score(y_test_true, y_pred_ids, pos_label=0, zero_division=0)
        
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
        
        self.metrics = {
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
        
        return self.metrics


class CollaborativeIDS:
    """Multi-node collaborative IDS system"""
    
    def __init__(self, n_nodes=3, contamination=0.05):
        self.n_nodes = n_nodes
        self.contamination = contamination
        self.nodes = [
            CollaborativeIDSNode(
                node_id=chr(65+i),  # A, B, C
                contamination=contamination
            )
            for i in range(n_nodes)
        ]
        logger.info(f"Initialized Collaborative IDS with {n_nodes} nodes")
    
    def train_nodes(self, node_data_splits):
        """Train each node on its data subset"""
        logger.info("Training collaborative IDS nodes...")
        for i, node in enumerate(self.nodes):
            logger.info(f"Training Node {node.node_id}...")
            node.train(node_data_splits[i])
        logger.info("All nodes trained")
    
    def evaluate_nodes(self, X_test, y_test_true):
        """Evaluate each node independently"""
        logger.info("Evaluating individual nodes...")
        node_results = {}
        
        for node in self.nodes:
            metrics = node.evaluate(X_test, y_test_true)
            node_results[f'Node_{node.node_id}'] = metrics
            logger.info(f"Node {node.node_id} - Precision: {metrics['precision']:.4f}, "
                       f"Recall: {metrics['recall']:.4f}, F1: {metrics['f1_score']:.4f}")
        
        return node_results
    
    def majority_voting(self, X_test):
        """
        Fusion Strategy 1: Majority Voting
        Each node produces IDS label, final decision by majority vote
        """
        logger.info("Applying Majority Voting fusion strategy...")
        
        predictions = np.array([
            node.predict_ids_labels(X_test) 
            for node in self.nodes
        ])
        
        # Majority vote: count votes for each sample
        # If sum >= 2 (out of 3 nodes), then benign (1), else attack (0)
        majority_votes = np.sum(predictions, axis=0)
        collaborative_pred = np.where(majority_votes >= 2, 1, 0)
        
        return collaborative_pred
    
    def calibrate_threshold(self, X_benign_val):
        """Calibrate decision threshold using benign validation data (mean - 2*std)"""
        logger.info("Calibrating decision threshold from benign validation data...")
        
        scores = np.array([
            node.get_anomaly_scores(X_benign_val)
            for node in self.nodes
        ])
        
        avg_scores = np.mean(scores, axis=0)
        min_score = avg_scores.min()
        max_score = avg_scores.max()
        normalized_scores = (avg_scores - min_score) / (max_score - min_score + 1e-10)
        
        threshold = np.mean(normalized_scores) - 2 * np.std(normalized_scores)
        threshold = np.clip(threshold, 0, 1)
        
        logger.info(f"Calibrated threshold: {threshold:.4f}")
        return threshold

    def score_averaging(self, X_test, threshold=None):
        """Average anomaly scores across nodes and apply threshold"""
        logger.info("Applying Score Averaging fusion strategy...")
        
        scores = np.array([
            node.get_anomaly_scores(X_test)
            for node in self.nodes
        ])
        
        # Average scores
        avg_scores = np.mean(scores, axis=0)
        
        # Normalize to [0, 1] range
        min_score = avg_scores.min()
        max_score = avg_scores.max()
        normalized_scores = (avg_scores - min_score) / (max_score - min_score + 1e-10)
        
        if threshold is None:
            threshold = 0.5
        
        collaborative_pred = np.where(normalized_scores >= threshold, 1, 0)
        
        return collaborative_pred, avg_scores
    
    def evaluate_collaborative(self, X_test, y_test_true, fusion_method='majority_voting'):
        """Evaluate collaborative IDS with specified fusion strategy"""
        logger.info(f"Evaluating Collaborative IDS with {fusion_method}...")
        
        if fusion_method == 'majority_voting':
            y_pred = self.majority_voting(X_test)
        elif fusion_method == 'score_averaging':
            y_pred, _ = self.score_averaging(X_test)
        else:
            raise ValueError(f"Unknown fusion method: {fusion_method}")
        
        # Compute metrics
        cm = confusion_matrix(y_test_true, y_pred, labels=[0, 1])
        # cm[0,0]=TP, cm[0,1]=FN, cm[1,0]=FP, cm[1,1]=TN
        tp = cm[0, 0]
        fn = cm[0, 1]
        fp = cm[1, 0]
        tn = cm[1, 1]
        
        # Measure attack detection (pos_label=0)
        precision = precision_score(y_test_true, y_pred, pos_label=0, zero_division=0)
        recall = recall_score(y_test_true, y_pred, pos_label=0, zero_division=0)
        f1 = f1_score(y_test_true, y_pred, pos_label=0, zero_division=0)
        
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
        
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
        
        logger.info(f"Collaborative - Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")
        logger.info(f"Collaborative - FPR: {fpr:.4f}, FNR: {fnr:.4f}")
        
        return metrics


def train_and_evaluate_collaborative_ids(X_benign_splits, X_test, y_test, 
                                        fusion_method='majority_voting', 
                                        contamination=0.05):
    """
    Train and evaluate collaborative IDS system
    
    Args:
        X_benign_splits: List of benign data subsets for each node
        X_test: Test data (benign + attack)
        y_test: True labels (0=attack, 1=benign)
        fusion_method: 'majority_voting' or 'score_averaging'
        contamination: Expected anomaly proportion
    
    Returns:
        collaborative_ids: CollaborativeIDS object
        node_results: Individual node metrics
        collaborative_metrics: Collaborative fusion metrics
    """
    logger.info("="*60)
    logger.info("SECTION 2: COLLABORATIVE IDS (3 NODES)")
    logger.info("="*60)
    
    # Create and train collaborative system
    collaborative_ids = CollaborativeIDS(
        n_nodes=len(X_benign_splits),
        contamination=contamination
    )
    collaborative_ids.train_nodes(X_benign_splits)
    
    # Evaluate individual nodes
    node_results = collaborative_ids.evaluate_nodes(X_test, y_test)
    
    # Evaluate collaborative fusion
    collaborative_metrics = collaborative_ids.evaluate_collaborative(
        X_test, y_test, 
        fusion_method=fusion_method
    )
    
    return collaborative_ids, node_results, collaborative_metrics
