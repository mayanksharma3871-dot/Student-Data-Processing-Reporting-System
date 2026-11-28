import io

import pandas as pd


def load_csv(path, required_columns=None):
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        print(f"File not found: {path}")
        return None
    except pd.errors.EmptyDataError:
        print(f"File is empty: {path}")
        return None
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        print(f"Could not parse file {path}: {exc}")
        return None
    if df.empty:
        print(f"File is empty (no data rows): {path}")
        return None
    if required_columns:
        missing = [c for c in required_columns if c not in df.columns]
        if missing:
            print(f"Missing required columns in {path}: {missing}")
            return None
    return df


def build_dataframe_from_records(records):
    if not records:
        print("No records supplied; returning an empty DataFrame.")
        return pd.DataFrame()
    return pd.DataFrame(records)


def dataset_overview(df, title="Dataset"):
    if df is None or df.empty:
        return f"{title}: no data available."
    dtypes = "\n".join(f"  {col:<15}{dtype}" for col, dtype in df.dtypes.items())
    buffer = io.StringIO()
    buffer.write(f"--- {title} ---\n")
    buffer.write(f"Shape   : {df.shape[0]} rows x {df.shape[1]} columns\n")
    buffer.write(f"Columns : {list(df.columns)}\n")
    buffer.write(f"Data types:\n{dtypes}\n")
    buffer.write("First 5 rows:\n")
    buffer.write(df.head().to_string(index=False))
    return buffer.getvalue()
