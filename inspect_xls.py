import pandas as pd
import os

data_dir = "./data"


def inspect_excel(filepath):
    print(f"\n=== Inspect: {os.path.basename(filepath)} ===")

    # 不指定 header，看看前几行到底是什么
    df_raw = pd.read_excel(filepath, header=None)
    print("\n[Raw preview] top 8 rows:")
    print(df_raw.head(8))

    # 试着自动识别 header
    try:
        df = pd.read_excel(filepath)
        print("\n[Auto header] shape:", df.shape)
        print(df.head())
        print("\nColumns:", df.columns.tolist())
        print(df.dtypes)
    except:
        print("❌ Cannot read with default header.")

    print("-" * 60)


# 遍历所有 xls 文件
for filename in os.listdir(data_dir):
    if filename.endswith(".xls"):
        inspect_excel(os.path.join(data_dir, filename))
