import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("./data_for_pd/income_elasticity_long.csv")


# 分类规则
def classify(e):
    if e < 0:
        return "低等品"
    elif e < 1:
        return "必需品"
    else:
        return "奢侈品"


df["分类"] = df["收入弹性(双对数回归beta)"].apply(classify)

# 全国口径
national = df[df["口径"] == "全国"].copy()

# 按弹性排序
tbl_main = national.sort_values("收入弹性(双对数回归beta)")[
    ["支出类别", "收入弹性(双对数回归beta)", "分类"]
]

# 输出 LaTeX
os.makedirs("tables", exist_ok=True)
tbl_main.to_latex(
    "tables/table_main.tex",
    index=False,
    float_format="%.3f",
    caption="全国居民主要消费类别收入弹性估计结果",
)

print(tbl_main.head(10))
