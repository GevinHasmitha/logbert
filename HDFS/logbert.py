import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import argparse
import torch

from bert_pytorch.dataset import WordVocab
from bert_pytorch import Predictor, Trainer
from bert_pytorch.dataset.utils import seed_everything

options = dict()
options['device'] = 'cuda' if torch.cuda.is_available() else 'cpu'
options["output_dir"] = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'output', 'hdfs')) + os.sep
options["model_dir"] = os.path.join(options["output_dir"], "bert") + os.sep
options["model_path"] = os.path.join(options["model_dir"], "best_bert.pth")
options["train_vocab"] = os.path.join(options["output_dir"], "train")
options["vocab_path"] = os.path.join(options["output_dir"], "vocab.pkl")  # pickle file

options["window_size"] = 20
options["adaptive_window"] = True
options["seq_len"] = 512
options["max_len"] = 512 # for position embedding
options["min_len"] = 10
options["mask_ratio"] = 0.20
# sample ratio
options["train_ratio"] = 1
options["valid_ratio"] = 0.1
options["test_ratio"] = 1

# features
options["is_logkey"] = True
options["is_time"] = False

options["hypersphere_loss"] = False  # use hypersphere loss for training
options["hypersphere_loss_test"] = False

options["scale"] = None # MinMaxScaler()
options["scale_path"] = os.path.join(options["model_dir"], "scale.pkl")

# model
options["hidden"] = 256 # embedding size
options["layers"] = 4
options["attn_heads"] = 4

options["epochs"] = 10
options["n_epochs_stop"] = 5
options["batch_size"] = 32

options["corpus_lines"] = None
options["on_memory"] = True
options["num_workers"] = 5
options["lr"] = 1e-3
options["adam_beta1"] = 0.9
options["adam_beta2"] = 0.999
options["adam_weight_decay"] = 0.00
options["with_cuda"]= True
options["cuda_devices"] = None
options["log_freq"] = None

# predict
options["num_candidates"] = 6
options["gaussian_mean"] = 0
options["gaussian_std"] = 1

seed_everything(seed=1234)

if not os.path.exists(options['model_dir']):
    os.makedirs(options['model_dir'], exist_ok=True)

if __name__ == "__main__":
    print("\n" + "="*80)
    print("LOGBERT CONFIGURATION")
    print("="*80)
    print(f"Device:              {options['device'].upper()}")
    print(f"Features:")
    print(f"  - LogKey:          {options['is_logkey']}")
    print(f"  - Time:            {options['is_time']}")
    print(f"Mask Ratio:          {options['mask_ratio']*100:.0f}%")
    print(f"Model Architecture:  hidden={options['hidden']}, layers={options['layers']}, heads={options['attn_heads']}")
    print(f"Training Setup:      batch_size={options['batch_size']}, epochs={options['epochs']}, lr={options['lr']}")
    print(f"Sequence Length:     {options['seq_len']}")
    print("="*80 + "\n")
    
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers()

    train_parser = subparsers.add_parser('train')
    train_parser.set_defaults(mode='train')

    predict_parser = subparsers.add_parser('predict')
    predict_parser.set_defaults(mode='predict')
    predict_parser.add_argument("-m", "--mean", type=float, default=0)
    predict_parser.add_argument("-s", "--std", type=float, default=1)
    predict_parser.add_argument("-n", "--num_samples", type=int, default=None, 
                                help="Number of sequences to use for prediction (default: all)")
    predict_parser.add_argument("-f", "--file", type=str, default=None,
                                help="Predict on specific file: 'train', 'test_normal', 'test_abnormal', or 'test' (default: test_normal + test_abnormal)")

    vocab_parser = subparsers.add_parser('vocab')
    vocab_parser.set_defaults(mode='vocab')
    vocab_parser.add_argument("-s", "--vocab_size", type=int, default=None)
    vocab_parser.add_argument("-e", "--encoding", type=str, default="utf-8")
    vocab_parser.add_argument("-m", "--min_freq", type=int, default=1)
    vocab_parser.add_argument("-f", "--files", type=str, nargs='+', default=None,
                              help="Input files to build vocab from (default: train file)")

    args = parser.parse_args()
    print("arguments", args)

    if args.mode == 'train':
        Trainer(options).train()

    elif args.mode == 'predict':
        # Add num_samples to options if provided
        if hasattr(args, 'num_samples') and args.num_samples is not None:
            options['num_samples'] = args.num_samples
            print(f"Limiting prediction to {args.num_samples} sequences per file")
        # Add file filter to options if provided
        if hasattr(args, 'file') and args.file is not None:
            options['predict_file'] = args.file
            print(f"Predicting on: {args.file}")
        Predictor(options).predict()

    elif args.mode == 'vocab':
        texts = []
        
        # If files are specified, use them; otherwise use default train_vocab
        if hasattr(args, 'files') and args.files is not None:
            input_files = args.files
            print(f"Building vocab from {len(input_files)} file(s):")
            for file_path in input_files:
                print(f"  - {file_path}")
                with open(file_path, "r", encoding=args.encoding) as f:
                    texts.extend(f.readlines())
        else:
            print(f"Building vocab from default train file: {options['train_vocab']}")
            with open(options["train_vocab"], "r", encoding=args.encoding) as f:
                texts = f.readlines()
        
        print(f"Total lines read: {len(texts)}")
        vocab = WordVocab(texts, max_size=args.vocab_size, min_freq=args.min_freq)
        print("VOCAB SIZE:", len(vocab))
        print("save vocab in", options["vocab_path"])
        vocab.save_vocab(options["vocab_path"])





