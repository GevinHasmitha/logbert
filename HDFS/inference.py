import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import numpy as np
import json
import pandas as pd
import tempfile
import shutil
from logparser import Drain
from bert_pytorch.dataset import WordVocab
from bert_pytorch.dataset import LogDataset


def parse_logs_to_sequences(log_lines, templates_path):
    """
    Parse raw log text to event sequences using Drain algorithm
    
    Args:
        log_lines: List of log lines (raw text)
        templates_path: Path to log templates JSON file
        
    Returns:
        List of event IDs
    """
    # Create temporary directory
    temp_dir = tempfile.mkdtemp()
    
    try:
        # Save logs to temporary file
        temp_log_file = os.path.join(temp_dir, 'temp.log')
        with open(temp_log_file, 'w', encoding='utf-8') as f:
            for line in log_lines:
                f.write(line.strip() + '\n')
        
        # Parse with Drain
        log_format = '<Date> <Time> <Level> <Component>: <Content>'
        regex = [
            r"(?<=blk_)[-\d]+",  # block_id
            r'\d+\.\d+\.\d+\.\d+',  # IP
            r"(/[-\w]+)+",  # file path
        ]
        
        parser = Drain.LogParser(
            log_format=log_format,
            indir=temp_dir,
            outdir=temp_dir,
            depth=5,
            st=0.5,
            rex=regex,
            keep_para=False
        )
        parser.parse('temp.log')
        
        # Load templates mapping
        with open(templates_path, 'r') as f:
            templates = json.load(f)
        
        # Read structured output
        structured_file = os.path.join(temp_dir, 'temp.log_structured.csv')
        df = pd.read_csv(structured_file)
        
        # Convert EventIds to sequence
        event_sequence = [templates.get(event_id, -1) for event_id in df['EventId']]
        
        return event_sequence
        
    finally:
        # Clean up
        shutil.rmtree(temp_dir, ignore_errors=True)


def predict_anomaly(log_sequence, model_path, vocab_path, threshold=0.0):
    """
    Predict if a log sequence is anomalous
    
    Args:
        log_sequence: List of event IDs (integers)
        model_path: Path to trained BERT model
        vocab_path: Path to vocabulary file
        threshold: Anomaly detection threshold (0.0-1.0)
        
    Returns:
        Dictionary with prediction results
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model and vocab
    model = torch.load(model_path, map_location=device, weights_only=False)
    model.to(device)
    model.eval()
    
    vocab = WordVocab.load_vocab(vocab_path)
    
    # CRITICAL FIX: Convert event IDs to strings (vocab expects strings!)
    log_seq = np.array([str(x) for x in log_sequence])
    time_seq = np.zeros(len(log_sequence))
    
    # Create dataset
    dataset = LogDataset(
        [log_seq], [time_seq], 
        vocab, 
        seq_len=512,
        on_memory=True,
        predict_mode=True,
        mask_ratio=0.20
    )
    
    # Get masked sequence
    bert_input, bert_label, time_input, time_label = dataset[0]
    
    # Convert to tensors
    data = {
        'bert_input': torch.tensor([bert_input], dtype=torch.long).to(device),
        'bert_label': torch.tensor([bert_label], dtype=torch.long).to(device),
        'time_input': torch.tensor([time_input], dtype=torch.float).to(device),
    }
    
    # Run inference
    with torch.no_grad():
        result = model(data["bert_input"], data["time_input"])
    
    mask_lm_output = result["logkey_output"]
    
    # Calculate anomaly metrics
    mask_index = data["bert_label"][0] > 0
    num_masked = torch.sum(mask_index).item()
    
    num_undetected = 0
    if num_masked > 0:
        for i, token in enumerate(data["bert_label"][0][mask_index]):
            if token not in torch.argsort(-mask_lm_output[0][mask_index][i])[:6]:
                num_undetected += 1
    
    # Determine if anomalous
    detection_ratio = num_undetected / num_masked if num_masked > 0 else 0
    is_anomaly = detection_ratio > threshold
    
    return {
        'is_anomaly': is_anomaly,
        'num_masked_tokens': num_masked,
        'num_undetected_tokens': num_undetected,
        'detection_ratio': detection_ratio,
        'threshold': threshold,
        'sequence_length': len(log_sequence)
    }


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='LogBERT Anomaly Detection')
    parser.add_argument('-f', '--file', required=True, help='File containing log lines (one per line)')
    parser.add_argument('-m', '--model', default='../output/hdfs/bert/best_bert.pth', help='Path to trained model')
    parser.add_argument('-v', '--vocab', default='../output/hdfs/vocab.pkl', help='Path to vocabulary')
    parser.add_argument('-t', '--templates', default='../output/hdfs/hdfs_log_templates.json', help='Path to templates')
    parser.add_argument('--threshold', type=float, default=0.3, help='Anomaly threshold (0.0-1.0)')
    parser.add_argument('--parse-only', action='store_true', help='Only parse logs to sequences, no prediction')
    
    args = parser.parse_args()
    
    # Resolve paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(script_dir, args.model) if not os.path.isabs(args.model) else args.model
    vocab_path = os.path.join(script_dir, args.vocab) if not os.path.isabs(args.vocab) else args.vocab
    templates_path = os.path.join(script_dir, args.templates) if not os.path.isabs(args.templates) else args.templates
    
    # Read log file
    print(f"Reading logs from: {args.file}")
    with open(args.file, 'r', encoding='utf-8') as f:
        log_lines = [line.strip() for line in f if line.strip()]
    
    print(f"Found {len(log_lines)} log lines")
    
    # Parse logs to sequences
    print("\nParsing logs to event sequences...")
    event_sequence = parse_logs_to_sequences(log_lines, templates_path)
    print(f"Sequence length: {len(event_sequence)}")
    print(f"Event sequence: {event_sequence[:20]}{'...' if len(event_sequence) > 20 else ''}")
    
    if args.parse_only:
        print("\nParse complete (--parse-only flag set)")
        sys.exit(0)
    
    # Predict anomaly
    print("\nRunning anomaly detection...")
    result = predict_anomaly(event_sequence, model_path, vocab_path, args.threshold)
    
    # Display results
    print("\n" + "="*80)
    print(f"PREDICTION: {'🚨 ANOMALY DETECTED' if result['is_anomaly'] else '✓ NORMAL'}")
    print("="*80)
    print(f"Sequence length: {result['sequence_length']}")
    print(f"Masked tokens: {result['num_masked_tokens']}")
    print(f"Undetected tokens: {result['num_undetected_tokens']}")
    print(f"Detection ratio: {result['detection_ratio']:.2%}")
    print(f"Threshold: {result['threshold']:.2%}")
    print("="*80)
