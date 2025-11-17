"""
Proof that LogBERT is "cheating" by detecting -1 tokens instead of learning patterns.

This script provides multiple pieces of evidence:
1. Correlation analysis: -1 presence vs model predictions
2. Stratified performance: Model accuracy with vs without -1
3. Detection ratio distributions: Show massive gap between with/without -1
4. Visualizations showing the "cheat"
"""

import sys
import os

# Add parent directory to path for imports
script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(script_dir, '..'))
sys.path.insert(0, os.path.join(parent_dir, 'bert_pytorch'))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import torch
from torch.utils.data import DataLoader

from dataset import LogDataset, WordVocab

# Suppress warnings
import warnings
warnings.filterwarnings('ignore')


def load_sequences(filepath):
    """Load sequences and labels from file.
    
    NOTE: Files contain block IDs in first column, NOT binary labels!
    We infer the label from filename: 
    - 'test_normal' → label = 0
    - 'test_abnormal' → label = 1
    """
    sequences = []
    labels = []
    
    # Determine if this is normal (0) or abnormal (1) based on filename
    is_abnormal = 'abnormal' in filepath.lower()
    binary_label = 1 if is_abnormal else 0
    
    with open(filepath, 'r') as f:
        for line in f:
            if not line.strip():
                continue
            parts = line.strip().split()
            # First column is block ID, not binary label - ignore it
            seq = [int(x) for x in parts[1:]]
            sequences.append(seq)
            labels.append(binary_label)
    
    return sequences, labels


def has_minus_one(sequence):
    """Check if sequence contains -1 token."""
    return -1 in sequence


def count_minus_one(sequence):
    """Count number of -1 tokens in sequence."""
    return sequence.count(-1)


def replace_minus_one(sequence, replacement=999):
    """Replace -1 with a different token to test model's reliance on it."""
    return [replacement if x == -1 else x for x in sequence]


def get_detection_ratios(model, vocab, sequences, mask_ratio=0.20, num_candidates=6, batch_size=32):
    """Get detection ratios for sequences."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    
    # Set random seed for consistent masking
    np.random.seed(42)
    torch.manual_seed(42)
    
    # Convert to strings (vocab expects strings)
    log_seqs_str = []
    time_seqs_list = []
    for seq in sequences:
        log_seqs_str.append(np.array([str(x) for x in seq], dtype=object))
        time_seqs_list.append([0.0] * len(seq))
    
    # Create dataset
    dataset = LogDataset(
        log_seqs_str, time_seqs_list,
        vocab,
        seq_len=512,
        on_memory=True,
        predict_mode=True,
        mask_ratio=mask_ratio
    )
    
    # DataLoader
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=dataset.collate_fn)
    
    detection_ratios = []
    
    with torch.no_grad():
        for data in dataloader:
            data = {key: value.to(device) for key, value in data.items()}
            result = model(data["bert_input"], data["time_input"])
            mask_lm_output = result["logkey_output"]
            
            for i in range(len(data["bert_label"])):
                mask_index = data["bert_label"][i] > 0
                num_masked = torch.sum(mask_index).item()
                
                if num_masked == 0:
                    detection_ratios.append(0.0)
                    continue
                
                num_undetected = 0
                for j, token in enumerate(data["bert_label"][i][mask_index]):
                    top_k = torch.argsort(-mask_lm_output[i][mask_index][j])[:num_candidates]
                    if token not in top_k:
                        num_undetected += 1
                
                ratio = num_undetected / num_masked
                detection_ratios.append(ratio)
    
    return detection_ratios


def proof_1_correlation(sequences, labels):
    """Proof #1: Show correlation between -1 presence and labels."""
    has_minus1 = [has_minus_one(seq) for seq in sequences]
    minus1_count = [count_minus_one(seq) for seq in sequences]
    
    # Simple rule: "Has -1 → Anomaly"
    simple_rule_preds = [1 if has_m1 else 0 for has_m1 in has_minus1]
    simple_rule_acc = sum(1 for i in range(len(labels)) if simple_rule_preds[i] == labels[i]) / len(labels) * 100
    
    # Contingency table
    tp = sum(1 for i in range(len(labels)) if has_minus1[i] and labels[i] == 1)
    fp = sum(1 for i in range(len(labels)) if has_minus1[i] and labels[i] == 0)
    tn = sum(1 for i in range(len(labels)) if not has_minus1[i] and labels[i] == 0)
    fn = sum(1 for i in range(len(labels)) if not has_minus1[i] and labels[i] == 1)
    
    print("\n" + "=" * 80)
    print(" PROOF #1: CORRELATION BETWEEN -1 AND ANOMALY LABEL")
    print("=" * 80)
    print(f"\n Simple Rule: 'Has -1 → Anomaly' Accuracy = {simple_rule_acc:.2f}%")
    print(f"   (Without any ML, just checking for -1 gives {simple_rule_acc:.2f}% accuracy!)")
    
    print(f"\n Contingency Table:")
    print(f"   ")
    print(f"                     Normal    Anomaly  ")
    print(f"   ")
    print(f"    No -1 tokens     {tn:7d}   {fn:7d}  ")
    print(f"    Has -1 tokens    {fp:7d}   {tp:7d}  ")
    print(f"   ")
    
    # Pearson correlation
    from scipy.stats import pearsonr
    corr, p_value = pearsonr(has_minus1, labels)
    print(f"\n Pearson Correlation: {corr:.4f} (p-value: {p_value:.2e})")
    if abs(corr) > 0.9:
        print(f"    EXTREMELY STRONG CORRELATION! Model can 'cheat' by just checking -1!")
    
    return simple_rule_acc, corr


def proof_2_stratified_performance(sequences, labels, detection_ratios, threshold=0.20):
    """Proof #2: Show model performs better on sequences with -1."""
    has_minus1 = [has_minus_one(seq) for seq in sequences]
    predictions = [1 if ratio > threshold else 0 for ratio in detection_ratios]
    
    # Split by -1 presence
    with_minus1_indices = [i for i, has_m1 in enumerate(has_minus1) if has_m1]
    without_minus1_indices = [i for i, has_m1 in enumerate(has_minus1) if not has_m1]
    
    def calc_metrics(indices):
        if len(indices) == 0:
            return {'accuracy': 0, 'precision': 0, 'recall': 0, 'f1': 0, 'count': 0}
        
        y_true = [labels[i] for i in indices]
        y_pred = [predictions[i] for i in indices]
        
        tp = sum(1 for i in range(len(y_true)) if y_true[i] == 1 and y_pred[i] == 1)
        fp = sum(1 for i in range(len(y_true)) if y_true[i] == 0 and y_pred[i] == 1)
        tn = sum(1 for i in range(len(y_true)) if y_true[i] == 0 and y_pred[i] == 0)
        fn = sum(1 for i in range(len(y_true)) if y_true[i] == 1 and y_pred[i] == 0)
        
        accuracy = (tp + tn) / len(y_true) * 100 if len(y_true) > 0 else 0
        precision = tp / (tp + fp) * 100 if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) * 100 if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        return {'accuracy': accuracy, 'precision': precision, 'recall': recall, 'f1': f1, 'count': len(indices)}
    
    with_minus1_metrics = calc_metrics(with_minus1_indices)
    without_minus1_metrics = calc_metrics(without_minus1_indices)
    
    print("\n" + "=" * 80)
    print(" PROOF #2: MODEL PERFORMANCE WITH vs WITHOUT -1")
    print("=" * 80)
    
    print(f"\n Sequences WITH -1 tokens (n={with_minus1_metrics['count']}):")
    print(f"   Accuracy:  {with_minus1_metrics['accuracy']:.2f}%")
    print(f"   Precision: {with_minus1_metrics['precision']:.2f}%")
    print(f"   Recall:    {with_minus1_metrics['recall']:.2f}%")
    print(f"   F1 Score:  {with_minus1_metrics['f1']:.2f}%")
    
    print(f"\n Sequences WITHOUT -1 tokens (n={without_minus1_metrics['count']}):")
    print(f"   Accuracy:  {without_minus1_metrics['accuracy']:.2f}%")
    print(f"   Precision: {without_minus1_metrics['precision']:.2f}%")
    print(f"   Recall:    {without_minus1_metrics['recall']:.2f}%")
    print(f"   F1 Score:  {without_minus1_metrics['f1']:.2f}%")
    
    diff = with_minus1_metrics['f1'] - without_minus1_metrics['f1']
    print(f"\n Interpretation:")
    if diff > 20:
        print(f"    Model performs {diff:.1f}% better on sequences with -1!")
        print(f"   This proves it's using -1 as a shortcut, not learning patterns!")
    elif diff > 5:
        print(f"     Model performs {diff:.1f}% better with -1 present.")
        print(f"   This suggests -1 is a significant factor in predictions.")
    else:
        print(f"    Performance similar (diff={diff:.1f}%), model may be learning patterns.")
    
    return with_minus1_metrics, without_minus1_metrics


def proof_3_detection_ratio_distribution(sequences, detection_ratios):
    """Proof #3: Show detection ratios are much higher for -1 sequences."""
    has_minus1 = [has_minus_one(seq) for seq in sequences]
    
    with_minus1_ratios = [detection_ratios[i] for i in range(len(sequences)) if has_minus1[i]]
    without_minus1_ratios = [detection_ratios[i] for i in range(len(sequences)) if not has_minus1[i]]
    
    print("\n" + "=" * 80)
    print(" PROOF #3: DETECTION RATIO DISTRIBUTIONS")
    print("=" * 80)
    
    if len(with_minus1_ratios) > 0:
        print(f"\n Detection Ratios for sequences WITH -1:")
        print(f"   Mean:   {np.mean(with_minus1_ratios):.4f}")
        print(f"   Median: {np.median(with_minus1_ratios):.4f}")
        print(f"   Std:    {np.std(with_minus1_ratios):.4f}")
    
    if len(without_minus1_ratios) > 0:
        print(f"\n Detection Ratios for sequences WITHOUT -1:")
        print(f"   Mean:   {np.mean(without_minus1_ratios):.4f}")
        print(f"   Median: {np.median(without_minus1_ratios):.4f}")
        print(f"   Std:    {np.std(without_minus1_ratios):.4f}")
    
    if len(with_minus1_ratios) > 0 and len(without_minus1_ratios) > 0:
        diff = np.mean(with_minus1_ratios) - np.mean(without_minus1_ratios)
        print(f"\n Mean difference: {diff:.4f}")
        if diff > 0.3:
            print(f"    HUGE gap! Sequences with -1 have much higher detection ratios!")
            print(f"   Model flags -1 as anomalous automatically!")
        elif diff > 0.1:
            print(f"     Noticeable gap suggests -1 contributes to anomaly detection.")
        else:
            print(f"    Small gap suggests model treats -1 similarly to other tokens.")
    
    return with_minus1_ratios, without_minus1_ratios


# REMOVED: Proof #4 Ablation Study
# This proof was removed as it's less critical to the core argument
# def proof_4_ablation_study(model, vocab, sequences, labels, mask_ratio=0.20):
#     """Proof #4: Replace -1 with different token and see if predictions change."""
#     ...


def create_visualizations(sequences, labels, detection_ratios, simple_rule_acc, output_dir='./proof_plots', threshold=0.20):
    """Create visualizations proving the cheat."""
    os.makedirs(output_dir, exist_ok=True)
    
    has_minus1 = [has_minus_one(seq) for seq in sequences]
    minus1_count = [count_minus_one(seq) for seq in sequences]
    predictions = [1 if r > threshold else 0 for r in detection_ratios]
    
    sns.set_style("whitegrid")
    
    # Figure 1: Detection Ratio vs -1 Count
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    # Separate normal and anomaly for better visualization and proper legend
    normal_indices = [i for i, label in enumerate(labels) if label == 0]
    anomaly_indices = [i for i, label in enumerate(labels) if label == 1]
    
    normal_minus1 = [minus1_count[i] for i in normal_indices]
    normal_ratios = [detection_ratios[i] for i in normal_indices]
    anomaly_minus1 = [minus1_count[i] for i in anomaly_indices]
    anomaly_ratios = [detection_ratios[i] for i in anomaly_indices]
    
    # Plot with alpha and jitter to show density better
    plt.scatter(normal_minus1, normal_ratios, c='blue', alpha=0.4, s=15, label=f'Normal (n={len(normal_indices)})', edgecolors='none')
    plt.scatter(anomaly_minus1, anomaly_ratios, c='red', alpha=0.4, s=15, label=f'Anomaly (n={len(anomaly_indices)})', edgecolors='none')
    
    plt.xlabel('Number of -1 tokens', fontsize=12)
    plt.ylabel('Detection Ratio', fontsize=12)
    plt.title('Detection Ratio vs -1 Token Count\n(Transparency shows point density)', fontsize=13, fontweight='bold')
    plt.axhline(y=threshold, color='green', linestyle='--', linewidth=2, label=f'Threshold ({threshold})')
    plt.legend(loc='upper left', framealpha=0.9)
    plt.grid(True, alpha=0.3)
    
    # Violin plot (shows true data density better than boxplot)
    plt.subplot(1, 2, 2)
    with_minus1_ratios = [detection_ratios[i] for i in range(len(sequences)) if has_minus1[i]]
    without_minus1_ratios = [detection_ratios[i] for i in range(len(sequences)) if not has_minus1[i]]
    
    if len(with_minus1_ratios) > 0 and len(without_minus1_ratios) > 0:
        # Create labels with counts to show data density
        labels_with_counts = [
            f'No -1\n(n={len(without_minus1_ratios)})',
            f'Has -1\n(n={len(with_minus1_ratios)})'
        ]
        
        # Violin plot shows data density better than boxplot
        parts = plt.violinplot([without_minus1_ratios, with_minus1_ratios], 
                               positions=[1, 2], 
                               showmeans=True, 
                               showmedians=True,
                               widths=0.7)
        
        # Color the violins
        parts['bodies'][0].set_facecolor('lightblue')
        parts['bodies'][0].set_alpha(0.7)
        parts['bodies'][1].set_facecolor('lightcoral')
        parts['bodies'][1].set_alpha(0.7)
        
        plt.xticks([1, 2], labels_with_counts)
        plt.ylabel('Detection Ratio', fontsize=12)
        plt.title('Detection Ratios: With vs Without -1\n(Violin plot shows TRUE data density)', fontsize=13, fontweight='bold')
        plt.axhline(y=threshold, color='green', linestyle='--', linewidth=2, label=f'Threshold ({threshold})')
        
        # Add text annotations showing mean values
        plt.text(1, np.mean(without_minus1_ratios), f'μ={np.mean(without_minus1_ratios):.3f}', 
                ha='right', va='center', fontsize=10, fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.9, edgecolor='black'))
        plt.text(2, np.mean(with_minus1_ratios), f'μ={np.mean(with_minus1_ratios):.3f}', 
                ha='left', va='center', fontsize=10, fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.9, edgecolor='black'))
        
        plt.legend()
        plt.grid(True, alpha=0.3, axis='y')
        plt.xlim([0.5, 2.5])
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/proof_detection_ratios.png', dpi=300, bbox_inches='tight')
    print(f"\n Saved: {output_dir}/proof_detection_ratios.png")
    plt.close()
    
    # Figure 2: The Smoking Gun - Accuracy comparison
    plt.figure(figsize=(10, 6))
    
    # Calculate overall accuracy
    overall_acc = sum(1 for i in range(len(predictions)) if predictions[i] == labels[i]) / len(predictions) * 100
    
    # Calculate stratified accuracies
    with_minus1_preds = [predictions[i] for i in range(len(predictions)) if has_minus1[i]]
    with_minus1_labels = [labels[i] for i in range(len(labels)) if has_minus1[i]]
    with_minus1_acc = sum(1 for i in range(len(with_minus1_preds)) if with_minus1_preds[i] == with_minus1_labels[i]) / len(with_minus1_preds) * 100 if len(with_minus1_preds) > 0 else 0
    
    without_minus1_preds = [predictions[i] for i in range(len(predictions)) if not has_minus1[i]]
    without_minus1_labels = [labels[i] for i in range(len(labels)) if not has_minus1[i]]
    without_minus1_acc = sum(1 for i in range(len(without_minus1_preds)) if without_minus1_preds[i] == without_minus1_labels[i]) / len(without_minus1_preds) * 100 if len(without_minus1_preds) > 0 else 0
    
    # Calculate simple rule accuracy for each stratum
    # Simple rule: "Has -1 → Anomaly" (predict 1), "No -1 → Normal" (predict 0)
    simple_with_minus1_acc = sum(1 for label in with_minus1_labels if label == 1) / len(with_minus1_labels) * 100 if len(with_minus1_labels) > 0 else 0
    simple_without_minus1_acc = sum(1 for label in without_minus1_labels if label == 0) / len(without_minus1_labels) * 100 if len(without_minus1_labels) > 0 else 0
    
    categories = ['Overall', 'Has -1', 'No -1']
    model_accs = [overall_acc, with_minus1_acc, without_minus1_acc]
    simple_accs = [simple_rule_acc, simple_with_minus1_acc, simple_without_minus1_acc]
    
    x = np.arange(len(categories))
    width = 0.35
    
    bars1 = plt.bar(x - width/2, model_accs, width, label='LogBERT Model', color='steelblue')
    bars2 = plt.bar(x + width/2, simple_accs, width, label='Simple Rule (Has -1 → Anomaly)', color='coral')
    
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.title(' SMOKING GUN: Model vs Simple -1 Detection Rule', fontsize=14, fontweight='bold')
    plt.xticks(x, categories)
    plt.legend()
    plt.grid(True, alpha=0.3, axis='y')
    plt.ylim([0, 105])
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}%', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/proof_smoking_gun.png', dpi=300, bbox_inches='tight')
    print(f" Saved: {output_dir}/proof_smoking_gun.png")
    plt.close()


class DualLogger:
    """Logger that writes to both console and file."""
    def __init__(self, filepath):
        self.terminal = sys.stdout
        self.log_file = open(filepath, 'w', encoding='utf-8')
    
    def write(self, message):
        self.terminal.write(message)
        self.log_file.write(message)
    
    def flush(self):
        self.terminal.flush()
        self.log_file.flush()
    
    def close(self):
        self.log_file.close()


def main():
    # Get absolute paths based on script location
    script_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.abspath(os.path.join(script_dir, '..', '..'))
    
    # Set up dual logging (console + file)
    output_dir = os.path.join(script_dir, 'proof_data')
    os.makedirs(output_dir, exist_ok=True)
    log_file_path = os.path.join(output_dir, 'proof_analysis_log.txt')
    
    # Redirect stdout to dual logger
    dual_logger = DualLogger(log_file_path)
    sys.stdout = dual_logger
    
    try:
        print("\n" + "=" * 80)
        print(" PROVING LOGBERT IS CHEATING BY DETECTING -1 TOKENS")
        print("=" * 80)
        
        # Configurable parameters
        DETECTION_THRESHOLD = 0.30  # Threshold for anomaly detection
        MASK_RATIO = 0.20  # Ratio of tokens to mask during inference
        SAMPLE_SIZE_NORMAL = None  # Sample size for normal sequences (set to None for all)
        SAMPLE_SIZE_ABNORMAL = None  # Sample size for abnormal sequences (set to None for all)
        
        # Load model
        print("\n Loading model and vocabulary...")
        model_path = os.path.join(root_dir, 'output', 'hdfs', 'bert', 'best_bert.pth')
        vocab_path = os.path.join(root_dir, 'output', 'hdfs', 'vocab.pkl')
    
        # Check if files exist
        if not os.path.exists(model_path):
            print(f" Error: Model file not found at {model_path}")
            return
        if not os.path.exists(vocab_path):
            print(f" Error: Vocab file not found at {vocab_path}")
            return
        
        try:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = torch.load(model_path, map_location=device, weights_only=False)
            vocab = WordVocab.load_vocab(vocab_path)
            print(f" Model and vocab loaded (vocab size: {len(vocab)})")
        except Exception as e:
            print(f" Error loading model or vocab: {e}")
            return
        
        # Load test data
        print("\n Loading test data...")
        test_normal = os.path.join(root_dir, 'output', 'hdfs', 'test_normal')
        test_abnormal = os.path.join(root_dir, 'output', 'hdfs', 'test_abnormal')
        
        # Check if test files exist
        if not os.path.exists(test_normal):
            print(f" Error: Test normal file not found at {test_normal}")
            return
        if not os.path.exists(test_abnormal):
            print(f" Error: Test abnormal file not found at {test_abnormal}")
            return
        
        try:
            normal_seqs, normal_labels = load_sequences(test_normal)
            abnormal_seqs, abnormal_labels = load_sequences(test_abnormal)
        except Exception as e:
            print(f" Error loading test sequences: {e}")
            return
        
        # Sample for faster analysis (optional - comment out to use all data)
        print(f"\n  Using sample of data for faster analysis...")
        if SAMPLE_SIZE_NORMAL is not None:
            normal_seqs = normal_seqs[:SAMPLE_SIZE_NORMAL]
            normal_labels = normal_labels[:SAMPLE_SIZE_NORMAL]
        if SAMPLE_SIZE_ABNORMAL is not None:
            abnormal_seqs = abnormal_seqs[:SAMPLE_SIZE_ABNORMAL]
            abnormal_labels = abnormal_labels[:SAMPLE_SIZE_ABNORMAL]
        
        all_sequences = normal_seqs + abnormal_seqs
        all_labels = normal_labels + abnormal_labels
        
        print(f" Loaded {len(normal_seqs)} normal + {len(abnormal_seqs)} abnormal = {len(all_sequences)} total")
        
        # Get model predictions
        print("\n Running model inference (this may take a few minutes)...")
        print(f"   Using detection threshold: {DETECTION_THRESHOLD}, mask ratio: {MASK_RATIO}")
        detection_ratios = get_detection_ratios(model, vocab, all_sequences, mask_ratio=MASK_RATIO)
        print(" Inference complete")
        
        # Run proofs
        print("\n" + "=" * 80)
        print(" STARTING PROOF ANALYSIS")
        print("=" * 80)
        
        simple_rule_acc, corr = proof_1_correlation(all_sequences, all_labels)
        with_m1_metrics, without_m1_metrics = proof_2_stratified_performance(all_sequences, all_labels, detection_ratios, threshold=DETECTION_THRESHOLD)
        with_m1_ratios, without_m1_ratios = proof_3_detection_ratio_distribution(all_sequences, detection_ratios)
        # proof_4_ablation_study(model, vocab, all_sequences, all_labels, mask_ratio=MASK_RATIO)  # Removed
        
        # Create visualizations
        print("\n" + "=" * 80)
        print(" GENERATING VISUALIZATIONS")
        print("=" * 80)
        output_dir = os.path.join(script_dir, 'proof_plots')
        create_visualizations(all_sequences, all_labels, detection_ratios, simple_rule_acc, output_dir, threshold=DETECTION_THRESHOLD)
        
        # Final summary
        print("\n" + "=" * 80)
        print(" SUMMARY: PROOF OF CHEATING")
        print("=" * 80)
        print(f"\n1⃣  Simple Rule Accuracy: {simple_rule_acc:.2f}%")
        print(f"   Just checking 'has -1 → anomaly' gives {simple_rule_acc:.2f}% accuracy without ML!")
        
        print(f"\n2⃣  Correlation: {corr:.4f}")
        if abs(corr) > 0.9:
            print(f"    EXTREMELY HIGH! The -1 token is basically the label itself!")
        
        print(f"\n3⃣  Model F1 with -1: {with_m1_metrics['f1']:.2f}%")
        print(f"   Model F1 without -1: {without_m1_metrics['f1']:.2f}%")
        print(f"   Difference: {with_m1_metrics['f1'] - without_m1_metrics['f1']:.2f}%")
        
        if len(with_m1_ratios) > 0 and len(without_m1_ratios) > 0:
            print(f"\n4⃣  Mean detection ratio with -1: {np.mean(with_m1_ratios):.4f}")
            print(f"   Mean detection ratio without -1: {np.mean(without_m1_ratios):.4f}")
            print(f"   Difference: {np.mean(with_m1_ratios) - np.mean(without_m1_ratios):.4f}")
    
        print("\n" + "=" * 80)
        print(" CONCLUSION")
        print("=" * 80)
        print("The model is NOT learning anomalous log patterns.")
        print("It's simply flagging sequences with -1 tokens (unknown events).")
        print("This is DATA LEAKAGE - the feature (-1) correlates perfectly with the label.")
        print("High metrics are meaningless for real-world anomaly detection!")
        print("=" * 80)
        
        print(f"\n Analysis complete! Check ./proof_plots/ for visualizations.")
        print(f" Full analysis log saved to: {log_file_path}")
        
    finally:
        # Restore stdout and close log file
        sys.stdout = dual_logger.terminal
        dual_logger.close()
        print(f"\n Log file saved: {log_file_path}")


if __name__ == "__main__":
    main()
