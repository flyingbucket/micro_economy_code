import pandas as pd
import os
import re

data_dir = "./data"
output_dir = "./data_for_pd"
os.makedirs(output_dir, exist_ok=True)


def clean_excel(filepath):
    name = os.path.basename(filepath).replace(".xls", "")
    print(f"Processing: {name}")

    # Skip first two rows, row 3 is header
    df = pd.read_excel(filepath, header=2)
    df.rename(columns={df.columns[0]: "指标"}, inplace=True)

    # Remove metadata rows
    df = df[~df["指标"].astype(str).str.contains("来源")]

    # Remove growth indicators
    df = df[~df["指标"].str.contains("增长", na=False)]

    # Wide-to-long to clean year values
    df_melt = df.melt(id_vars=["指标"], var_name="年份", value_name="数值")
    df_melt["年份"] = df_melt["年份"].str.extract(r"(\d{4})").astype(int)
    df_melt["数值"] = pd.to_numeric(df_melt["数值"], errors="coerce")
    df_melt.dropna(subset=["年份", "数值"], inplace=True)

    # Long-to-wide output
    df_wide = df_melt.pivot(index="年份", columns="指标", values="数值")
    df_wide.sort_values("年份", inplace=True)

    # Save per file
    out_path = os.path.join(output_dir, f"{name}_pivot.csv")
    df_wide.to_csv(out_path, encoding="utf-8-sig")
    print("Saved:", out_path)

    return df_wide


if __name__ == "__main__":
    all_wide = []

    for filename in os.listdir(data_dir):
        if filename.endswith(".xls"):
            df_wide = clean_excel(os.path.join(data_dir, filename))
            all_wide.append(df_wide)

    # Merge all pivot tables by 年份
    merged = pd.concat(all_wide, axis=1)
    merged = merged.loc[:, ~merged.columns.duplicated()]  # Remove duplicate columns
    merged.sort_index(inplace=True)

    merged_path = os.path.join(output_dir, "merged_pivot_all.csv")
    merged.to_csv(merged_path, encoding="utf-8-sig")

    print("\n=== All merged (wide format) ===")
    print("Output:", merged_path)
    print(merged.head())
