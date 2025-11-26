import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("./data_for_pd/income_elasticity_long.csv")


# 分类规则（如果你需要用）
def classify(e):
    if e < 0:
        return "低等品"
    elif e < 1:
        return "必需品"
    else:
        return "奢侈品"


df["分类"] = df["收入弹性(双对数回归beta)"].apply(classify)

plt.figure(figsize=(12, 8))

sns.barplot(data=df, y="支出类别", x="收入弹性(双对数回归beta)", hue="口径", dodge=True)

# 加上参考虚线：弹性=1 的分界
plt.axvline(1, linestyle="--", color="gray")

plt.xlabel("收入弹性（log-log 回归系数）")
plt.ylabel("消费类别")
plt.title("全国/城镇/农村居民对各类消费品的收入弹性（分组柱状图）")

plt.tight_layout()
plt.savefig("elasticity_barplot.png", dpi=300)
plt.show()
