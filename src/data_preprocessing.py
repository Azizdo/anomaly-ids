"""
Lab 3: Anomaly-Based IDS - Data Preprocessing
Dataset loading and preparation for Isolation Forest-based collaborative IDS
"""

import logging
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


def load_lab3_data():
    """Load Monday (benign) and Tuesday (attack) data separately for Lab 3"""
    logger.info("Loading Lab 3 data: Monday (benign) + Tuesday (attack)...")
    
    try:
        monday = pd.read_csv('data/Monday-WorkingHours.pcap_ISCX.csv')
        tuesday = pd.read_csv('data/Tuesday-WorkingHours.pcap_ISCX.csv')
        
        logger.info(f"Monday samples: {len(monday)}, Tuesday samples: {len(tuesday)}")
        
        return monday, tuesday
        
    except FileNotFoundError as e:
        logger.error(f"Dataset files not found: {e}")
        raise
    except Exception as e:
        logger.error(f'Error loading Lab 3 data: {e}')
        raise


def prepare_lab3_splits(monday, tuesday):
    """Prepare training (benign only) and test (benign + attack) sets for Lab 3"""
    logger.info("Preparing Lab 3 data splits...")
    
    try:
        # Clean data
        monday_clean = monday.dropna().drop_duplicates()
        tuesday_clean = tuesday.dropna().drop_duplicates()
        
        # Replace infinities with NaN and drop
        monday_clean = monday_clean.replace([np.inf, -np.inf], np.nan).dropna()
        tuesday_clean = tuesday_clean.replace([np.inf, -np.inf], np.nan).dropna()
        
        # Extract features and labels from Monday (benign training data)
        label_col = ' Label'
        X_benign = monday_clean.drop(columns=[label_col])
        y_benign = monday_clean[label_col]
        
        # Binary encoding: Monday is all benign, so all labels = 1
        y_benign_binary = np.ones(len(monday_clean), dtype=int)
        
        feature_names = X_benign.columns.tolist()
        
        # Extract features and labels from Tuesday (benign + attack test data)
        X_test_all = tuesday_clean.drop(columns=[label_col])
        y_test_all = tuesday_clean[label_col]
        
        # Binary encoding for test set: BENIGN = 1, attacks = 0
        y_test_binary = np.where(
            y_test_all.str.strip() == 'BENIGN', 1, 0
        )
        
        # Convert to numpy for normalization
        X_benign_np = X_benign.values
        X_test_np = X_test_all.values
        
        # Normalize using StandardScaler
        scaler = StandardScaler()
        X_benign_norm = scaler.fit_transform(X_benign_np)
        X_test_norm = scaler.transform(X_test_np)
        
        logger.info(f"Benign training samples: {len(X_benign_norm)}")
        logger.info(f"Test samples (benign+attack): {len(X_test_norm)}")
        logger.info(f"Test set composition: {np.sum(y_test_binary)} benign, {len(y_test_binary)-np.sum(y_test_binary)} attacks")
        
        return X_benign_norm, X_test_norm, y_benign_binary, y_test_binary, feature_names, None, scaler
        
    except Exception as e:
        logger.error(f'Error preparing Lab 3 splits: {e}')
        raise


def split_data_into_nodes(X_benign, n_nodes=3, random_state=42):
    """Split benign training data into n non-overlapping subsets for collaborative IDS nodes"""
    logger.info(f"Splitting benign data into {n_nodes} nodes...")
    
    try:
        node_splits = np.array_split(X_benign, n_nodes)
        
        for i, node_data in enumerate(node_splits):
            logger.info(f"Node {chr(65+i)}: {len(node_data)} samples")
        
        return node_splits
        
    except Exception as e:
        logger.error(f'Error splitting data into nodes: {e}')
        raise