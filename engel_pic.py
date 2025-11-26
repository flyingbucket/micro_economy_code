import pandas as pd
import seaborn as sns
import os
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.font_manager as fm

# === 字体加载 ===
font_path = (
    "/usr/share/fonts/adobe-source-han-sans-cn-fonts/SourceHanSansCN-Regular.otf"
)
fm.fontManager.addfont(font_path)
prop = fm.FontProperties(fname=font_path)

mpl.rcParams["font.family"] = prop.get_name()
mpl.rcParams["font.sans-serif"] = [prop.get_name()]
mpl.rcParams["axes.unicode_minus"] = False
mpl.rcParams["font.size"] = 12

sns.set_theme(style="whitegrid")

print("使用字体：", prop.get_name())

# ================================
# 读取收入弹性分类
# ================================
elasticity_df = pd.read_csv("./data_for_pd/income_elasticity_long.csv")


def classify(e):
    if e < 0:
        return "低等品"
    elif e < 1:
        return "必需品"
    else:
        return "奢侈品"


elasticity_df["分类"] = elasticity_df["收入弹性(双对数回归beta)"].apply(classify)

# 只取全国/城镇/农村口径各自的分类表
elasticity_map = (
    elasticity_df[["口径", "支出类别", "分类"]].drop_duplicates().reset_index(drop=True)
)

# ================================
# 绘图
# ================================
engel_dir = "./engel_outputs"

files = {
    "全国": "全国居民人均支出情况_engel.csv",
    "城镇": "城镇居民人均支出情况_engel.csv",
    "农村": "农村居民人均支出情况_engel.csv",
}

for region, fname in files.items():
    df = pd.read_csv(os.path.join(engel_dir, fname))

    engel_cols = [c for c in df.columns if "恩格尔系数" in c]

    df_plot = df.melt(
        id_vars="年份",
        value_vars=engel_cols,
        var_name="支出类别",
        value_name="类恩格尔系数",
    )

    # 清理列名
    df_plot["支出类别"] = df_plot["支出类别"].str.replace(
        "_恩格尔系数", "", regex=False
    )

    # -------------------------
    # 合并收入弹性分类
    # -------------------------
    df_plot = df_plot.merge(
        elasticity_map[elasticity_map["口径"] == region], on="支出类别", how="left"
    )

    # 处理可能匹配不到的（打印提醒）
    if df_plot["分类"].isna().any():
        print(f"[WARNING] {region} 有未匹配到收入弹性分类的类别：")
        print(df_plot[df_plot["分类"].isna()]["支出类别"].unique())

    # -------------------------
    # 聚合：按“分类”求和
    # -------------------------
    df_agg = df_plot.groupby(["年份", "分类"])["类恩格尔系数"].sum().reset_index()

    # -------------------------
    # 绘图：两张子图并列
    # -------------------------
    fig, axes = plt.subplots(2, 1, figsize=(14, 12))

    # 子图1：未聚合
    sns.lineplot(
        data=df_plot,
        x="年份",
        y="类恩格尔系数",
        hue="支出类别",
        marker="o",
        linewidth=2,
        ax=axes[0],
    )
    axes[0].set_title(f"{region}居民类恩格尔系数变化（分项）", fontproperties=prop)
    axes[0].set_xlabel("年份", fontproperties=prop)
    axes[0].set_ylabel("类恩格尔系数", fontproperties=prop)
    axes[0].legend(prop=prop, bbox_to_anchor=(1, 1), loc="upper left")

    # 子图2：聚合后
    sns.lineplot(
        data=df_agg,
        x="年份",
        y="类恩格尔系数",
        hue="分类",
        marker="o",
        linewidth=2,
        ax=axes[1],
    )
    axes[1].set_title(
        f"{region}居民类恩格尔系数变化（按收入弹性分类聚合）", fontproperties=prop
    )
    axes[1].set_xlabel("年份", fontproperties=prop)
    axes[1].set_ylabel("聚合后的类恩格尔系数", fontproperties=prop)
    axes[1].legend(prop=prop, bbox_to_anchor=(1, 1), loc="upper left")

    plt.tight_layout()
    plt.savefig(f"{region}_恩格尔系数_with_aggregate.png", dpi=300)
    plt.close()

print("全部绘图完成！")
