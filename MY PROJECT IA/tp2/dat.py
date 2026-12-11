
# ============================================================
# ASSIGNMENT 1: LOADING CYBERSECURITY DATASETS IN PYTHON
# AI FOR CYBERSECURITY 2025-2026
# ============================================================

# ============================================================
# PHASE 1: ENVIRONMENT SETUP
# ============================================================

import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Fix Windows terminal encoding
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


print("\n" + "#" * 65)
print("PHASE 1: ENVIRONMENT SETUP")
print("#" * 65)

# Main project directory
BASE_DIR = Path(__file__).resolve().parent

# Dataset directories
UNSW_FOLDER = BASE_DIR / "datasets" / "unsw_nb15"
TON_FOLDER = BASE_DIR / "datasets" / "ton_iot"
CIC_FOLDER = BASE_DIR / "datasets" / "cicids2017"

# Check dataset folders
folders = {
    "UNSW-NB15": UNSW_FOLDER,
    "TON-IoT": TON_FOLDER,
    "CIC-IDS2017": CIC_FOLDER
}

for name, folder in folders.items():
    if folder.exists():
        print(f"{name} folder found: {folder}")
    else:
        print(f"ERROR: {name} folder not found: {folder}")
        sys.exit()

print("\nRequired libraries imported successfully.")
print("Environment setup completed!")


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def list_csv_files(folder):
    """
    Find all CSV files inside a folder and its subfolders.
    """

    csv_files = list(folder.rglob("*.csv"))

    print(f"\nCSV files found in {folder.name}: {len(csv_files)}")

    for file in csv_files:
        size_mb = file.stat().st_size / (1024 * 1024)
        print(f"- {file.name} ({size_mb:.2f} MB)")

    return csv_files


def read_csv_file(file_path):
    """
    Read a CSV file and clean its column names.
    """

    try:
        df = pd.read_csv(
            file_path,
            encoding="utf-8-sig",
            encoding_errors="replace",
            low_memory=False
        )

    except UnicodeDecodeError:
        df = pd.read_csv(
            file_path,
            encoding="latin1",
            low_memory=False
        )

    # Remove unnecessary spaces from column names
    df.columns = df.columns.astype(str).str.strip()

    return df


def remove_unnecessary_columns(df, columns, dataset_name):
    """
    Remove unnecessary columns only if they exist.
    """

    existing_columns = [
        col for col in columns if col in df.columns
    ]

    if existing_columns:
        df = df.drop(columns=existing_columns)
        print(f"\nRemoved columns from {dataset_name}: {existing_columns}")
    else:
        print(f"\nNo unnecessary columns found in {dataset_name}.")

    return df


def optimize_memory(df):
    """
    Reduce memory usage by changing numeric data types.
    """

    memory_before = df.memory_usage(deep=True).sum() / (1024 ** 2)

    for column in df.columns:

        if pd.api.types.is_integer_dtype(df[column]):
            df[column] = pd.to_numeric(
                df[column],
                downcast="integer"
            )

        elif pd.api.types.is_float_dtype(df[column]):
            df[column] = pd.to_numeric(
                df[column],
                downcast="float"
            )

    memory_after = df.memory_usage(deep=True).sum() / (1024 ** 2)

    print("\nMemory Optimization:")
    print(f"Memory before: {memory_before:.2f} MB")
    print(f"Memory after:  {memory_after:.2f} MB")
    print(f"Memory saved:  {memory_before - memory_after:.2f} MB")

    return df


def validate_dataset(df, dataset_name):
    """
    Display basic validation information about a dataset.
    """

    print("\n" + "=" * 65)
    print(f"DATA VALIDATION: {dataset_name}")
    print("=" * 65)

    # Dataset dimensions
    print("\n1. Dataset Shape:")
    print(df.shape)

    # First five rows
    print("\n2. First Five Rows:")
    print(df.head())

    # Column names
    print("\n3. Columns:")
    print(df.columns.tolist())

    # Data types
    print("\n4. Data Types:")
    print(df.dtypes)

    # Dataset information
    print("\n5. Dataset Information:")
    df.info()

    # Statistical description
    print("\n6. Statistical Description:")
    print(df.describe(include="all").T)

    # Missing values
    print("\n7. Missing Values:")
    missing_values = df.isnull().sum()
    print(missing_values[missing_values > 0])

    print("Total missing values:", df.isnull().sum().sum())

    # Duplicate rows
    print("\n8. Duplicate Rows:")
    print(df.duplicated().sum())

    # Memory usage
    print("\n9. Memory Usage:")
    memory = df.memory_usage(deep=True).sum() / (1024 ** 2)
    print(f"{memory:.2f} MB")

    # Class distribution
    print("\n10. Class Distribution:")

    class_columns = [
        "Label",
        "label",
        "type",
        "attack_cat"
    ]

    found_class_column = False

    for column in class_columns:
        if column in df.columns:
            print(f"\nDistribution of {column}:")
            print(df[column].value_counts(dropna=False))
            found_class_column = True

    if not found_class_column:
        print("No recognized class column found.")


def plot_class_distribution(df, dataset_name):
    """
    Plot the class distribution of a dataset.
    """

    possible_columns = [
        "type",
        "Label",
        "label",
        "attack_cat"
    ]

    class_column = None

    for column in possible_columns:
        if column in df.columns:
            class_column = column
            break

    if class_column is None:
        print(f"No class column available for {dataset_name}.")
        return

    counts = df[class_column].value_counts()

    plt.figure(figsize=(12, 6))

    counts.plot(kind="bar")

    plt.title(f"Class Distribution - {dataset_name}")
    plt.xlabel(class_column)
    plt.ylabel("Number of Records")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    plt.show()


# ============================================================
# PHASE 2: UNSW-NB15 DATASET LOADING
# ============================================================

print("\n" + "#" * 65)
print("PHASE 2: UNSW-NB15 DATASET LOADING")
print("#" * 65)

unsw_files = list_csv_files(UNSW_FOLDER)

if not unsw_files:
    raise FileNotFoundError("No CSV files found in UNSW-NB15 folder.")

# Select the training CSV file
training_files = [
    file for file in unsw_files
    if "train" in file.name.lower()
]

if training_files:
    unsw_file = training_files[0]
else:
    raise FileNotFoundError(
        "UNSW training CSV file was not found."
    )

print(f"\nSelected file: {unsw_file.name}")

# Load the dataset
unsw_df = read_csv_file(unsw_file)

print("\nUNSW-NB15 dataset loaded successfully!")

# Remove unnecessary ID column
unsw_df = remove_unnecessary_columns(
    unsw_df,
    ["id"],
    "UNSW-NB15"
)

# Optimize memory
unsw_df = optimize_memory(unsw_df)

# Validate dataset
validate_dataset(unsw_df, "UNSW-NB15")


# ============================================================
# PHASE 3: TON-IOT DATASET LOADING
# ============================================================

print("\n" + "#" * 65)
print("PHASE 3: TON-IOT DATASET LOADING")
print("#" * 65)

ton_files = list_csv_files(TON_FOLDER)

if not ton_files:
    raise FileNotFoundError("No CSV files found in TON-IoT folder.")

ton_dataframes = []

# Load each device CSV file individually
for file in ton_files:

    print(f"\nLoading file: {file.name}")

    temp_df = read_csv_file(file)

    print("Shape:", temp_df.shape)

    ton_dataframes.append(temp_df)

# Merge all device datasets
ton_df = pd.concat(
    ton_dataframes,
    ignore_index=True,
    sort=False
)

print("\nAll TON-IoT files merged successfully!")
print("Merged dataset shape:", ton_df.shape)

# Remove unnecessary columns if they exist
ton_df = remove_unnecessary_columns(
    ton_df,
    ["id", "ts"],
    "TON-IoT"
)

# Optimize memory
ton_df = optimize_memory(ton_df)

# Validate dataset
validate_dataset(ton_df, "TON-IoT")


# ============================================================
# PHASE 4: CIC-IDS2017 DATASET LOADING
# ============================================================

print("\n" + "#" * 65)
print("PHASE 4: CIC-IDS2017 DATASET LOADING")
print("#" * 65)

cic_files = list_csv_files(CIC_FOLDER)

if not cic_files:
    raise FileNotFoundError("No CSV files found in CIC-IDS2017 folder.")

cic_dataframes = []

# Maximum number of sampled rows per file
MAX_SAMPLES_PER_FILE = 10000

# Number of rows read at a time
CHUNK_SIZE = 100000

# Number of sampled rows taken from each chunk
SAMPLE_PER_CHUNK = 1000

# Read large CSV files using chunks
for file in cic_files:

    print(f"\nLoading file: {file.name}")

    file_samples = []

    try:
        chunks = pd.read_csv(
            file,
            encoding="utf-8-sig",
            encoding_errors="replace",
            chunksize=CHUNK_SIZE,
            low_memory=False
        )

        for chunk in chunks:

            # Clean column names
            chunk.columns = (
                chunk.columns.astype(str).str.strip()
            )

            # Replace infinite values with NaN
            chunk = chunk.replace(
                [np.inf, -np.inf],
                np.nan
            )

            # Take a sample from the current chunk
            sample_size = min(
                SAMPLE_PER_CHUNK,
                len(chunk)
            )

            if sample_size > 0:
                sampled_chunk = chunk.sample(
                    n=sample_size,
                    random_state=42
                )

                file_samples.append(sampled_chunk)

            # Stop when the maximum sample size is reached
            current_samples = sum(
                len(part) for part in file_samples
            )

            if current_samples >= MAX_SAMPLES_PER_FILE:
                break

        if file_samples:

            file_df = pd.concat(
                file_samples,
                ignore_index=True
            )

            # Keep at most the maximum number of samples
            if len(file_df) > MAX_SAMPLES_PER_FILE:
                file_df = file_df.sample(
                    n=MAX_SAMPLES_PER_FILE,
                    random_state=42
                )

            cic_dataframes.append(file_df)

            print("Sampled rows:", len(file_df))

        else:
            print("No data found in this file.")

    except Exception as error:
        print(f"Error reading {file.name}: {error}")


if not cic_dataframes:
    raise ValueError("No CIC-IDS2017 data could be loaded.")

# Merge sampled data from all files
cic_df = pd.concat(
    cic_dataframes,
    ignore_index=True,
    sort=False
)

print("\nCIC-IDS2017 sampled files merged successfully!")
print("Merged dataset shape:", cic_df.shape)

# Replace infinite values with NaN again after merging
cic_df = cic_df.replace(
    [np.inf, -np.inf],
    np.nan
)

# Remove unnecessary columns if they exist
cic_df = remove_unnecessary_columns(
    cic_df,
    [
        "Flow ID",
        "Source IP",
        "Destination IP",
        "Timestamp"
    ],
    "CIC-IDS2017"
)

# Optimize memory
cic_df = optimize_memory(cic_df)

# Validate dataset
validate_dataset(cic_df, "CIC-IDS2017")


# ============================================================
# FINAL DELIVERABLES
# ============================================================

print("\n" + "#" * 65)
print("FINAL DELIVERABLES")
print("#" * 65)

# Display the three DataFrames
print("\nThree datasets loaded in memory:")

print("\n1. UNSW-NB15:")
print("Shape:", unsw_df.shape)

print("\n2. TON-IoT:")
print("Shape:", ton_df.shape)

print("\n3. CIC-IDS2017:")
print("Shape:", cic_df.shape)


# ============================================================
# DATA VISUALIZATION
# ============================================================

print("\n" + "=" * 65)
print("DATA VISUALIZATION")
print("=" * 65)

plot_class_distribution(
    unsw_df,
    "UNSW-NB15"
)

plot_class_distribution(
    ton_df,
    "TON-IoT"
)

plot_class_distribution(
    cic_df,
    "CIC-IDS2017"
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "#" * 65)
print("FINAL SUMMARY")
print("#" * 65)

print("\nUNSW-NB15:")
print("Rows:", unsw_df.shape[0])
print("Columns:", unsw_df.shape[1])

print("\nTON-IoT:")
print("Rows:", ton_df.shape[0])
print("Columns:", ton_df.shape[1])

print("\nCIC-IDS2017:")
print("Rows:", cic_df.shape[0])
print("Columns:", cic_df.shape[1])

print("\nAll three datasets have been loaded and validated.")
print("Memory optimization completed.")
print("Assignment completed successfully!")

if __name__ == "__main__":
    pass  # This allows other files to import dat.py without running it automatically