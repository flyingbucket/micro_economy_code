import pandas as pd
import glob
import os

# === 读取所有 pivot 文件 ===
files = glob.glob("./data_for_pd/*支出情况_pivot.csv") 

dfs = []
for f in files:
    df = pd.read_csv(f)
    dfs.append(df)

# === 合并：按“年份”外连接 ===
df_all = dfs[0]
for df in dfs[1:]:
    df_all = df_all.merge(df, on="年份", how="outer")

# === 查找总支出列（居民人均消费支出）===
total_col = [c for c in df_all.columns if "居民人均消费支出(元)" in c]
if len(total_col) != 1:
    raise ValueError("无法确定总支出列，请检查列名")
total_col = total_col[0]

# === 计算类恩格尔系数 ===
engel_df = df_all.copy()

for col in df_all.columns:
    if col == "年份" or col == total_col:
        continue
    engel_df[col + "_恩格尔系数"] = df_all[col] / df_all[total_col]

# 保存
engel_df.to_csv("engel_coefficients_pivot.csv", index=False, encoding="utf-8-sig")

print("Saved: engel_coefficients_pivot.csv")
print(engel_df.head(10))
