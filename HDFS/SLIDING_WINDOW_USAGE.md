# Sliding Window Sequences (Fixed-Size Windows)

## Overview

Instead of grouping logs by BlockId, you can now create **fixed-size sequences** of 20 events each. This is useful when:
- You don't have BlockId information in your logs
- You want uniform sequence lengths for training
- You're using ClickHouse data without session information

## Changes Made

### Updated Functions

1. **`hdfs_sampling(log_file, window='session', window_size=20)`**
   - New parameter: `window_size` (default: 20)
   - New parameter value: `window='sliding'` for fixed-size windows
   - Creates non-overlapping sequences of exactly `window_size` events

2. **`generate_train_test(hdfs_sequence_file, n=None, ratio=0.7, use_labels=True)`**
   - New parameter: `ratio` (default: 0.7 = 70% train, 30% test)
   - New parameter: `use_labels` (default: True)
   - When `use_labels=False`, splits sequences by ratio without anomaly labels

## Usage Examples

### Example 1: ClickHouse with Sliding Window (20 events per sequence)

```python
import clickhouse_connect
from data_process import (fetch_clickhouse_data, parser_from_dataframe, 
                          mapping, hdfs_sampling, generate_train_test)

# 1. Connect and fetch data
client = clickhouse_connect.get_client(host='localhost', port=8123)
df = fetch_clickhouse_data('your_ts_name', clickhouse_client=client)

# 2. Parse logs
output_dir = '../output/hdfs'
log_structured_file = '../output/hdfs/HDFS.log_structured.csv'
log_sequence_file = '../output/hdfs/hdfs_sequence.csv'

parser_from_dataframe(df, output_dir, log_name="HDFS.log")

# 3. Create mapping
mapping()

# 4. Create fixed-size sequences (20 events each)
hdfs_sampling(log_structured_file, window='sliding', window_size=20)

# 5. Split into train/test (70% train, 30% test)
generate_train_test(log_sequence_file, ratio=0.7, use_labels=False)
```

### Example 2: Original BlockId-based approach

```python
# For comparison, the original approach:
log_format = '<Date> <Time> <Pid> <Level> <Component>: <Content>'
parser(input_dir, output_dir, log_file, log_format, 'drain')
mapping()

# Group by BlockId (variable-length sequences)
hdfs_sampling(log_structured_file, window='session')

# Use anomaly labels
generate_train_test(log_sequence_file, n=4855, use_labels=True)
```

### Example 3: Custom window size

```python
# Create sequences of 50 events each
hdfs_sampling(log_structured_file, window='sliding', window_size=50)

# 80% train, 20% test
generate_train_test(log_sequence_file, ratio=0.8, use_labels=False)
```

## How It Works

### Sliding Window Approach

**Input:** 1000 log events (after parsing and mapping to numeric EventIds)
```
EventId sequence: [5, 1, 1, 1, 2, 2, 2, 4, 3, 4, 3, 4, 3, 5, 1, ...]
```

**With `window_size=20`:**
```
Sequence 0: [5, 1, 1, 1, 2, 2, 2, 4, 3, 4, 3, 4, 3, 5, 1, 1, 2, 4, 3, 4]
Sequence 1: [3, 2, 2, 4, 3, 4, 3, 5, 1, 1, 1, 2, 2, 2, 4, 3, 4, 3, 4, 3]
Sequence 2: [5, 1, 1, 1, 2, 4, 3, 4, 3, 2, 2, 4, 3, 4, 3, 5, 1, 1, 1, 2]
...
Sequence 49: [4, 3, 2, 2, 4, 3, 4, 3, 5, 1, 1, 1, 2, 2, 2, 4, 3, 4, 3, 4]
```

**Result:** 50 sequences (1000 ÷ 20 = 50)

Note: The last partial sequence (if any) is discarded if it has fewer than `window_size` events.

### Output Files

**hdfs_sequence.csv:**
```csv
SequenceId,EventSequence
seq_0,"[5, 1, 1, 1, 2, 2, 2, 4, 3, 4, 3, 4, 3, 5, 1, 1, 2, 4, 3, 4]"
seq_1,"[3, 2, 2, 4, 3, 4, 3, 5, 1, 1, 1, 2, 2, 2, 4, 3, 4, 3, 4, 3]"
seq_2,"[5, 1, 1, 1, 2, 4, 3, 4, 3, 2, 2, 4, 3, 4, 3, 5, 1, 1, 1, 2]"
...
```

**train file (70% of sequences):**
```
5 1 1 1 2 2 2 4 3 4 3 4 3 5 1 1 2 4 3 4
3 2 2 4 3 4 3 5 1 1 1 2 2 2 4 3 4 3 4 3
5 1 1 1 2 4 3 4 3 2 2 4 3 4 3 5 1 1 1 2
...
```

**test_normal file (30% of sequences):**
```
4 3 2 2 4 3 4 3 5 1 1 1 2 2 2 4 3 4 3 4
1 2 4 3 4 3 2 2 4 3 4 3 5 1 1 1 2 2 2 4
...
```

## Comparison: BlockId vs Sliding Window

| Feature | BlockId Grouping | Sliding Window |
|---------|------------------|----------------|
| Sequence Length | Variable (1-5000+ events) | Fixed (e.g., 20 events) |
| Grouping Logic | By block session | Sequential chunks |
| Requires BlockId | Yes | No |
| Anomaly Labels | Yes (from anomaly_label.csv) | No |
| Use Case | HDFS-specific analysis | General log analysis |
| Output Column | BlockId | SequenceId |

## Parameters Reference

### `hdfs_sampling()`
- `log_file`: Path to HDFS.log_structured.csv
- `window`: 
  - `'session'` - Group by BlockId (original)
  - `'sliding'` - Fixed-size windows (new)
- `window_size`: Number of events per sequence (default: 20)

### `generate_train_test()`
- `hdfs_sequence_file`: Path to hdfs_sequence.csv
- `n`: Specific number of training samples (optional, overrides ratio)
- `ratio`: Train ratio (default: 0.7 = 70% train, 30% test)
- `use_labels`: 
  - `True` - Use anomaly_label.csv for BlockId sequences
  - `False` - Simple ratio-based split

## Common Scenarios

### Scenario 1: ClickHouse data, no BlockIds
```python
hdfs_sampling(log_structured_file, window='sliding', window_size=20)
generate_train_test(log_sequence_file, ratio=0.7, use_labels=False)
```

### Scenario 2: File-based HDFS logs with BlockIds
```python
hdfs_sampling(log_structured_file, window='session')
generate_train_test(log_sequence_file, use_labels=True)
```

### Scenario 3: Custom training size
```python
hdfs_sampling(log_structured_file, window='sliding', window_size=20)
generate_train_test(log_sequence_file, n=5000, use_labels=False)  # Exactly 5000 training sequences
```

## Tips

1. **Choose window_size based on your data:**
   - Too small (e.g., 5): May not capture enough context
   - Too large (e.g., 100): May mix unrelated events
   - Recommended: 20-50 events

2. **Memory considerations:**
   - Smaller window_size = more sequences = more memory for training
   - Example: 1M events ÷ 20 = 50K sequences

3. **No partial sequences:**
   - If you have 1005 events and window_size=20
   - You get 50 sequences (1000 events)
   - Last 5 events are discarded

4. **Shuffling:**
   - Sequences are shuffled before train/test split
   - Random seed is fixed (20) for reproducibility
