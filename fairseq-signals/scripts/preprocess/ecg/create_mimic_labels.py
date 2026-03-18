"""
Create a labels.csv file from a MIMIC meta file (e.g., records.csv).
"""
import os
import argparse
import pandas as pd

# Define the labels you want to extract from the MIMIC reports.
# This list should correspond to the labels your model is trained on.
TARGET_LABELS = [
    'Poor data quality',
    'Sinus rhythm',
    'Premature ventricular contraction',
    'Tachycardia',
    'Ventricular tachycardia',
    'Supraventricular tachycardia with aberrancy',
    'Atrial fibrillation',
    'Atrial flutter',
    'Bradycardia',
    'Accessory pathway conduction',
    'Atrioventricular block',
    '1st degree atrioventricular block',
    'Bifascicular block',
    'Right bundle branch block',
    'Left bundle branch block',
    'Infarction',
    'Electronic pacemaker',
    'Ventricular pacing',
    'A-V sequential pacemaker'
]

def get_parser():
    parser = argparse.ArgumentParser(
        description="Create labels.csv from MIMIC meta file (records.csv)."
    )
    parser.add_argument(
        "--meta_file",
        type=str,
        required=True,
        help="Path to the input meta file (e.g., 'records.csv') which contains a 'machine_report' column.",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        required=True,
        help="Path to save the output 'labels.csv' file.",
    )
    return parser

def create_labels_from_mimic_meta(meta_file_path: str, output_file_path: str):
    """
    Reads a MIMIC meta file, parses the 'machine_report' column, and creates
    a one-hot encoded labels.csv file.
    """
    if not os.path.exists(meta_file_path):
        raise FileNotFoundError(f"Meta file not found at: {meta_file_path}")

    print(f"Reading meta file from {meta_file_path}...")
    # Read the meta file, keeping the original index and columns
    meta = pd.read_csv(meta_file_path)

    if 'machine_report' not in meta.columns:
        raise ValueError("The meta file must contain a 'machine_report' column.")
    if 'save_file' not in meta.columns:
        raise ValueError("The meta file must contain a 'save_file' column.")
    if 'idx' not in meta.columns:
        meta.set_index('record_id', inplace=True)
    else:
        meta.set_index('idx', inplace=True)


    print("Processing labels...")
    # Create an empty DataFrame to store the one-hot encoded labels
    labels_df = pd.DataFrame(0, index=meta.index, columns=TARGET_LABELS)

    # Iterate over each record and parse the machine_report
    for idx, row in meta.iterrows():
        report = row['machine_report']
        if not isinstance(report, str):
            continue

        # Check for the presence of each target label in the report string.
        # This uses case-insensitive matching.
        for label in TARGET_LABELS:
            if label.lower() in report.lower():
                labels_df.loc[idx, label] = 1

    # Add the 'file_path' column from the 'save_file' column of the meta file
    labels_df['file_path'] = meta['save_file']

    # Reset index to make 'idx' a column
    labels_df.reset_index(inplace=True)

    # Reorder columns to have idx and file_path first
    cols = [labels_df.columns[0], 'file_path'] + [col for col in labels_df.columns if col not in [labels_df.columns[0], 'file_path']]
    labels_df = labels_df[cols]

    # Save the resulting DataFrame to a CSV file without the pandas index
    os.makedirs(os.path.dirname(output_file_path), exist_ok=True)
    labels_df.to_csv(output_file_path, index=False)
    print(f"Successfully created labels file at: {output_file_path}")
    print(f"Found {labels_df[TARGET_LABELS].sum().sum()} total label instances for {len(labels_df)} records.")

def main():
    parser = get_parser()
    args = parser.parse_args()
    create_labels_from_mimic_meta(args.meta_file, args.output_path)

if __name__ == "__main__":
    main()
