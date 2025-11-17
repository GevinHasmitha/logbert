import sys
import os

import clickhouse_connect
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import re
import json
import pandas as pd
from collections import defaultdict
from tqdm import tqdm
import numpy as np
from logparser import Spell, Drain
import hashlib
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

try:
    client = clickhouse_connect.get_client(
        host=os.getenv("CLICKHOUSE_HOST", "localhost"),
        port=int(os.getenv("CLICKHOUSE_PORT", 8443)),
        user=os.getenv("CLICKHOUSE_USER", "default"),
        password=os.getenv("CLICKHOUSE_PASSWORD", ""),
        secure=os.getenv("CLICKHOUSE_SECURE", "false").lower() == "true",
        # connect_timeout=30  # Increase timeout
    )
except Exception as e:
    print(f"Warning: Could not connect to ClickHouse: {e}")
    print("Will use file-based parsing instead")
    client = None

# get [log key, delta time] as input for deeplog
input_dir  = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'dataset', 'hdfs'))
output_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'output', 'hdfs'))
log_file   = "HDFS.log"  # The input log file name

log_structured_file = os.path.join(output_dir, log_file + "_structured.csv")
log_templates_file = os.path.join(output_dir, log_file + "_templates.csv")
log_sequence_file = os.path.join(output_dir, "hdfs_sequence.csv")


def fetch_clickhouse_data(ts_name, clickhouse_client=None, start_date=None, end_date=None):
    """
    Fetch log data from ClickHouse database
    
    Args:
        ts_name: The ts_name to filter logs
        clickhouse_client: ClickHouse client connection (e.g., clickhouse_connect client)
        start_date: Start date filter (format: 'YYYY-MM-DD')
        end_date: End date filter (format: 'YYYY-MM-DD')
    
    Returns:
        DataFrame with columns: ['Date', 'Time', 'Level', 'Component', 'Content']
    """
    date_filter = ""
    if start_date and end_date:
        date_filter = f"AND parsed_timestamp >= '{start_date}' AND parsed_timestamp < '{end_date} 23:59:59'"
    
    query = f"""
        SELECT
            parsed_timestamp,
            component,
            level,
            message
        FROM logs_db.system_logs
        WHERE ts_name = '{ts_name}'
            AND component = 'BGP'
            {date_filter}
        ORDER BY parsed_timestamp ASC
    """
    
    # Execute query - adjust based on your ClickHouse client library
    # Example using clickhouse-connect:
    # result = clickhouse_client.query(query)
    # df = result.result_set
    
    # For now, assuming you'll pass the result as DataFrame
    # You can modify this to use your specific ClickHouse client
    if clickhouse_client:
        print("Executing ClickHouse query...")
        result = clickhouse_client.query(query)
        # for row in result.result_rows:
        #     print(row)
        df = pd.DataFrame(result.result_rows, columns=['parsed_timestamp', 'component', 'level', 'message'])
    else:
        raise ValueError("ClickHouse client is required")
    
    # Parse timestamp into Date and Time columns
    df['parsed_timestamp'] = pd.to_datetime(df['parsed_timestamp'])
    df['Date'] = df['parsed_timestamp'].dt.strftime('%Y-%m-%d')
    df['Time'] = df['parsed_timestamp'].dt.strftime('%H:%M:%S')
    
    # Rename columns to match expected format
    df = df.rename(columns={
        'level': 'Level',
        'component': 'Component',
        'message': 'Content'
    })
    
    # Select only required columns
    df = df[['Date', 'Time', 'Level', 'Component', 'Content']]
    
    return df

def mapping(templates_file=None):
    """
    Create a mapping from EventId to numeric ID
    
    Args:
        templates_file: Path to templates CSV file (uses default if None)
    """
    if templates_file is None:
        templates_file = log_templates_file
    
    if not os.path.exists(templates_file):
        raise FileNotFoundError(f"Templates file not found: {templates_file}")
    
    log_temp = pd.read_csv(templates_file)
    log_temp.sort_values(by = ["Occurrences"], ascending=False, inplace=True)
    log_temp_dict = {event: idx+1 for idx , event in enumerate(list(log_temp["EventId"])) }
    with open (os.path.join(output_dir, "hdfs_log_templates.json"), "w") as f:
        json.dump(log_temp_dict, f)


def parser_from_dataframe(df, output_dir, log_name="HDFS.log", type='drain'):
    """
    Parse logs from a DataFrame instead of a file
    Uses existing Drain LogParser by temporarily saving DataFrame to file
    
    Args:
        df: DataFrame with columns ['Date', 'Time', 'Level', 'Component', 'Content']
        output_dir: Output directory for structured logs
        log_name: Name for the output files
        type: Parser type ('drain' or 'spell')
    """
    # Create output directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Create a temporary directory for input
    temp_dir = os.path.join(output_dir, 'temp_input')
    if not os.path.exists(temp_dir):
        os.makedirs(temp_dir)
    
    # Save DataFrame as a temporary log file
    temp_log_file = os.path.join(temp_dir, log_name)
    
    # Reconstruct log lines from DataFrame (without Pid since it's not in ClickHouse data)
    log_format = '<Date> <Time> <Level> <Component>: <Content>'
    
    with open(temp_log_file, 'w', encoding='utf-8') as f:
        for _, row in df.iterrows():
            # Reconstruct the log line according to log_format
            log_line = f"{row['Date']} {row['Time']} {row['Level']} {row['Component']}: {row['Content']}\n"
            f.write(log_line)
    
    print(f"Temporary log file created with {len(df)} lines")
    
    # Use the existing parser function
    if type == 'drain':
        regex = [
            r"(?<=blk_)[-\d]+", # block_id
            r'\d+\.\d+\.\d+\.\d+',  # IP
            r"(/[-\w]+)+",  # file path
            #r'(?<=[^A-Za-z0-9])(\-?\+?\d+)(?=[^A-Za-z0-9])|[0-9]+$',  # Numbers
        ]
        # the hyper parameter is set according to http://jmzhu.logpai.com/pub/pjhe_icws2017.pdf
        st = 0.9  # Similarity threshold (default 0.5)
        depth = 5  # Depth of all leaf nodes
        
        # Create Drain parser instance
        parser = Drain.LogParser(
            log_format=log_format,
            indir=temp_dir,
            outdir=output_dir,
            depth=depth,
            st=st,
            rex=regex,
            keep_para=False
        )
        
        # Parse using existing Drain code
        parser.parse(log_name)
    
    elif type == 'spell':
        tau = 0.5
        regex = [
            r"(/[-\w]+)+",
            r"(?<=blk_)[-\d]+"
        ]
        
        parser = Spell.LogParser(
            indir=temp_dir,
            outdir=output_dir,
            log_format=log_format,
            tau=tau,
            rex=regex,
            keep_para=False
        )
        parser.parse(log_name)
    
    # Clean up temporary files
    import shutil
    shutil.rmtree(temp_dir)
    print(f"Cleaned up temporary directory")
    
    # Return the parsed dataframe
    structured_file = os.path.join(output_dir, log_name + '_structured.csv')
    df_processed = pd.read_csv(structured_file)
    
    return df_processed


def hdfs_sampling(log_file, window_size=20, label_value=0):
    """
    Sample logs into fixed-size sequences using sliding window approach
    
    Args:
        log_file: Path to structured log file
        window_size: Number of events per sequence (default: 20)
        label_value: Label to assign to all sequences (0=normal, 1=abnormal)
    """
    print("Loading", log_file)
    df = pd.read_csv(log_file, engine='c',
            na_filter=False, memory_map=True, dtype={'Date':object, "Time": object})

    with open(os.path.join(output_dir, "hdfs_log_templates.json"), "r") as f:
        event_num = json.load(f)
    df["EventId"] = df["EventId"].apply(lambda x: event_num.get(x, -1))

    # Create fixed-size sequences using sliding window
    print(f"Creating fixed-size sequences with window_size={window_size}, label={label_value}")
    event_ids = df["EventId"].tolist()
    
    sequences = []
    sequence_ids = []
    labels = []
    
    # Split into non-overlapping windows of size window_size
    for i in range(0, len(event_ids), window_size):
        sequence = event_ids[i:i+window_size]
        
        # Only keep sequences that have the full window_size
        if len(sequence) == window_size:
            sequences.append(sequence)
            sequence_ids.append(f"seq_{i//window_size}")
            labels.append(label_value)
    
    print(f"Created {len(sequences)} sequences of {window_size} events each")
    
    data_df = pd.DataFrame({
        'SequenceId': sequence_ids,
        'EventSequence': sequences,
        'Label': labels
    })
    
    return data_df


def generate_train_test(hdfs_sequence_file, n=None, ratio=0.9):
    """
    Generate train/validation splits from sequences using ERROR-based labels
    Validation set is used for both validation during training and final testing
    
    Args:
        hdfs_sequence_file: Path to sequence file
        n: Specific number of training samples (overrides ratio)
        ratio: Ratio for train/validation split (default 0.9 = 90% train, 10% validation)
    """
    seq = pd.read_csv(hdfs_sequence_file)
    
    print("Using Label column from sliding window (ERROR-based detection)")
    
    # Split by label
    normal_seq = seq[seq["Label"] == 0]["EventSequence"]
    abnormal_seq = seq[seq["Label"] == 1]["EventSequence"]
    
    normal_len, abnormal_len = len(normal_seq), len(abnormal_seq)
    
    # Shuffle normal sequences
    normal_seq = normal_seq.sample(frac=1, random_state=20)
    
    # Calculate train size (only from normal sequences)
    train_len = n if n else int(normal_len * ratio)
    validation_len = normal_len - train_len
    
    print(f"Normal sequences: {normal_len}, Abnormal sequences (with ERROR): {abnormal_len}")
    print(f"Training size: {train_len} ({ratio*100:.0f}% of normal)")
    print(f"Validation size: {validation_len} ({(1-ratio)*100:.0f}% of normal)")
    
    train = normal_seq.iloc[:train_len]
    validation_normal = normal_seq.iloc[train_len:]
    
    # Save train set
    df_to_file(train, os.path.join(output_dir, "train"))
    
    # Combine validation normal + abnormal for comprehensive testing
    # This creates test_normal and test_abnormal for compatibility with existing code
    df_to_file(validation_normal, os.path.join(output_dir, "test_normal"))
    
    # Save abnormal sequences to test_abnormal
    if len(abnormal_seq) > 0:
        df_to_file(abnormal_seq, os.path.join(output_dir, "test_abnormal"))
        print(f"\nCreated splits:")
        print(f"  - train: {train_len} normal sequences")
        print(f"  - test_normal: {validation_len} normal sequences")
        print(f"  - test_abnormal: {len(abnormal_seq)} abnormal sequences")
        print(f"\nTotal test set: {validation_len + len(abnormal_seq)} sequences")
    else:
        print("No abnormal sequences available (test_abnormal not created)")
    
    print("generate train test data done")


def df_to_file(df, file_name):
    with open(file_name, 'w') as f:
        for _, row in df.items():
            f.write(' '.join([str(ele) for ele in eval(row)]))
            f.write('\n')


if __name__ == "__main__":
    # ============================================================================
    # CONFIGURATION: Set parsing mode
    # ============================================================================
    # unified_parsing = False: Parse normal and abnormal separately (default, causes -1 tokens)
    # unified_parsing = True:  Parse normal and abnormal together (reduces -1 tokens)
    unified_parsing = False
    
    # exclude_templates: List of template patterns to exclude from processing
    # These will be matched against the EventTemplate column after Drain3 parsing
    exclude_templates = ["(vrf-IPv6_on_IPv4_peering) Open received from <*> with a bad AS number 64521 expected 64000","bgp_receive_message_cb: (vrf-IPv6_on_IPv4_peering) Error processing type 1 msg from <*> ret -1"]
    # exclude_templates = []

    
    # Date-based approach: Separate normal and abnormal by date ranges
    
    # Normal sequences: 2023-02-25 to 2023-09-23
    print("\n" + "="*80)
    print("FETCHING NORMAL DATA (2023-02-25 to 2023-09-23)")
    print("="*80)
    df_normal = fetch_clickhouse_data('ts-use2-ngn.gv51-20231025_191244', 
                                      clickhouse_client=client,
                                      start_date='2023-02-25',
                                      end_date='2023-09-23')
    print(f"Fetched {len(df_normal)} normal logs")
    
    # Count normal logs by level
    normal_levels = df_normal['Level'].value_counts()
    print(f"\nNormal logs by level:")
    for level, count in normal_levels.items():
        print(f"  {level}: {count}")
    
    # Abnormal sequences: 2023-09-28 to 2023-10-25
    print("\n" + "="*80)
    print("FETCHING ABNORMAL DATA (2023-09-29 to 2023-10-13)")
    print("="*80)
    df_abnormal = fetch_clickhouse_data('ts-use2-ngn.gv51-20231025_191244',
                                        clickhouse_client=client,
                                        start_date='2023-09-30',
                                        end_date='2023-10-13')
    print(f"Fetched {len(df_abnormal)} abnormal logs")
    
    # Count abnormal logs by level
    abnormal_levels = df_abnormal['Level'].value_counts()
    print(f"\nAbnormal logs by level:")
    for level, count in abnormal_levels.items():
        print(f"  {level}: {count}")
    
    # ============================================================================
    # PARSING: Use unified or separate parsing based on configuration
    # ============================================================================
    if unified_parsing:
        print("\n" + "="*80)
        print("MODE: UNIFIED PARSING (Normal + Abnormal together)")
        print("="*80)
        
        # Combine both datasets and parse together
        df_combined = pd.concat([df_normal, df_abnormal], ignore_index=True)
        print(f"Combined {len(df_normal)} normal + {len(df_abnormal)} abnormal = {len(df_combined)} total logs")
        
        # Parse combined logs with single Drain instance (unified templates)
        parser_from_dataframe(df_combined, output_dir, log_name="HDFS_combined.log", type='drain')
        
        # Create template mapping from combined logs
        combined_templates_file = os.path.join(output_dir, "HDFS_combined.log_templates.csv")
        mapping(combined_templates_file)
        
        # Now need to extract and sequence normal and abnormal separately
        # Read the combined structured file
        combined_structured = os.path.join(output_dir, "HDFS_combined.log_structured.csv")
        df_structured_combined = pd.read_csv(combined_structured)
        
        # Split back into normal and abnormal based on row count
        df_structured_normal = df_structured_combined.iloc[:len(df_normal)]
        df_structured_abnormal = df_structured_combined.iloc[len(df_normal):]
        
        # Save separately
        normal_structured = os.path.join(output_dir, "HDFS_normal.log_structured.csv")
        abnormal_structured = os.path.join(output_dir, "HDFS_abnormal.log_structured.csv")
        df_structured_normal.to_csv(normal_structured, index=False)
        df_structured_abnormal.to_csv(abnormal_structured, index=False)
        
        print(f"Split structured logs: {len(df_structured_normal)} normal, {len(df_structured_abnormal)} abnormal")
        
    else:
        print("\n" + "="*80)
        print("MODE: SEPARATE PARSING (Normal and Abnormal separately - DEFAULT)")
        print("="*80)
        
        # Parse normal logs
        parser_from_dataframe(df_normal, output_dir, log_name="HDFS_normal.log", type='drain')
        
        # Create template mapping from normal logs only
        normal_templates_file = os.path.join(output_dir, "HDFS_normal.log_templates.csv")
        mapping(normal_templates_file)
        
        # Parse abnormal logs (will create many -1 tokens)
        parser_from_dataframe(df_abnormal, output_dir, log_name="HDFS_abnormal.log", type='drain')
        
        normal_structured = os.path.join(output_dir, "HDFS_normal.log_structured.csv")
        abnormal_structured = os.path.join(output_dir, "HDFS_abnormal.log_structured.csv")
    
    # ============================================================================
    # TEMPLATE FILTERING: Exclude specified templates
    # ============================================================================
    if exclude_templates:
        print("\n" + "="*80)
        print(f"APPLYING TEMPLATE EXCLUSION ({len(exclude_templates)} pattern(s))")
        print("="*80)
        
        # Filter normal structured logs
        df_normal_struct = pd.read_csv(normal_structured)
        original_normal_count = len(df_normal_struct)
        for pattern in exclude_templates:
            df_normal_struct = df_normal_struct[~df_normal_struct['EventTemplate'].str.contains(pattern, case=False, na=False, regex=False)]
        df_normal_struct.to_csv(normal_structured, index=False)
        print(f"Normal: Excluded {original_normal_count - len(df_normal_struct)} logs (remaining: {len(df_normal_struct)})")
        
        # Filter abnormal structured logs
        df_abnormal_struct = pd.read_csv(abnormal_structured)
        original_abnormal_count = len(df_abnormal_struct)
        for pattern in exclude_templates:
            df_abnormal_struct = df_abnormal_struct[~df_abnormal_struct['EventTemplate'].str.contains(pattern, case=False, na=False, regex=False)]
        df_abnormal_struct.to_csv(abnormal_structured, index=False)
        print(f"Abnormal: Excluded {original_abnormal_count - len(df_abnormal_struct)} logs (remaining: {len(df_abnormal_struct)})")
    
    # ============================================================================
    # SEQUENCING: Create sequences from structured logs
    # ============================================================================
    print("\n" + "="*80)
    print("CREATING SEQUENCES")
    print("="*80)
    
    # Sequence normal logs
    normal_sequences = hdfs_sampling(normal_structured, window_size=20, label_value=0)
    print(f"Normal sequences: {len(normal_sequences)}")
    
    # Sequence abnormal logs
    abnormal_sequences = hdfs_sampling(abnormal_structured, window_size=20, label_value=1)
    print(f"Abnormal sequences: {len(abnormal_sequences)}")
    
    # Combine and save all sequences
    all_sequences = pd.concat([normal_sequences, abnormal_sequences], ignore_index=True)
    all_sequences.to_csv(log_sequence_file, index=None)
    print(f"\nTotal sequences: {len(all_sequences)} (Normal: {len(normal_sequences)}, Abnormal: {len(abnormal_sequences)})")
    
    # Generate train/validation split (90/10)
    generate_train_test(log_sequence_file, ratio=0.9)
    
    pass
