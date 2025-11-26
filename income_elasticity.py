import pandas as pd
import numpy as np
import os

base_dir = "./data_for_pd"

groups = {
    "全国": {
        "income": "全国居民人均收入情况_pivot.csv",
        "expense": "全国居民人均支出情况_pivot.csv",
    },
    "城镇": {
        "income": "城镇居民人均收入情况_pivot.csv",
        "expense": "城镇居民人均支出情况_pivot.csv",
    },
    "农村": {
        "income": "农村居民人均收入情况_pivot.csv",
        "expense": "农村居民人均支出情况_pivot.csv",
    },
}


def find_income_col(df):
    """
    在收入表中自动识别“人均可支配收入”列
    排除“中位数”“增长”等
    """
    candidates = []
    for col in df.columns:
        if "人均可支配收入" in col and "中位数" not in col and "增长" not in col:
            candidates.append(col)

    if not candidates:
        raise ValueError("未在收入表中找到 '人均可支配收入' 相关列")

    if len(candidates) > 1:
        print("[WARN] 找到多个收入候选列，将使用第一个：", candidates)

    return candidates[0]


def get_expense_cols(df):
    """
    在支出表中挑选各类支出列：
    - 包含“支出(元)”
    - 排除“增长”“比上年”等
    """
    expense_cols = []
    for col in df.columns:
        if col == "年份":
            continue
        if "支出(元)" in col and "增长" not in col:
            expense_cols.append(col)
    return expense_cols


def log_log_regression(x, y):
    """
    对 ln(y) ~ ln(x) 做简单 OLS（使用 numpy.polyfit）
    返回 (beta, intercept, R2)
    """
    # 过滤掉非正值
    mask = (x > 0) & (y > 0) & np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]

    if len(x) < 3:
        return np.nan, np.nan, np.nan, mask  # 数据太少就直接 NaN

    lx = np.log(x)
    ly = np.log(y)

    # 一元线性回归
    beta, intercept = np.polyfit(lx, ly, 1)

    # 计算 R^2
    y_pred = intercept + beta * lx
    ss_res = np.sum((ly - y_pred) ** 2)
    ss_tot = np.sum((ly - ly.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

    return beta, intercept, r2, mask


def main():
    results = []

    for scope, paths in groups.items():
        print(f"=== 处理口径：{scope} ===")

        income_path = os.path.join(base_dir, paths["income"])
        expense_path = os.path.join(base_dir, paths["expense"])

        df_inc = pd.read_csv(income_path)
        df_exp = pd.read_csv(expense_path)

        # 识别收入列
        income_col = find_income_col(df_inc)
        print(f"[{scope}] 使用收入列：{income_col}")

        # 只保留 年份 + 收入 列
        df_inc = df_inc[["年份", income_col]]

        # 合并收入 & 支出
        df_merged = pd.merge(
            df_exp, df_inc, on="年份", how="inner", suffixes=("", "_收入")
        )

        expense_cols = get_expense_cols(df_exp)
        print(f"[{scope}] 有效支出类别 {len(expense_cols)} 个")

        for exp_col in expense_cols:
            x = df_merged[income_col]  # 收入
            y = df_merged[exp_col]  # 某一类支出

            beta, intercept, r2, mask = log_log_regression(x.values, y.values)

            if np.isnan(beta):
                continue  # 数据太少，跳过

            used_years = df_merged.loc[mask, "年份"]
            year_min = int(used_years.min())
            year_max = int(used_years.max())
            n_obs = int(used_years.shape[0])

            results.append(
                {
                    "支出类别": exp_col,
                    "口径": scope,
                    "收入列": income_col,
                    "收入弹性(双对数回归beta)": beta,
                    "R2": r2,
                    "样本数": n_obs,
                    "年份起止": f"{year_min}-{year_max}",
                }
            )

    res_df = pd.DataFrame(results)

    # 方便查看：按支出类别 + 口径排序
    res_df = res_df.sort_values(by=["支出类别", "口径"])

    # 保存长表
    out_long = os.path.join(base_dir, "income_elasticity_long.csv")
    res_df.to_csv(out_long, index=False, encoding="utf-8-sig")
    print("已保存长表：", out_long)

    # 再整理成“支出类别为行，三种口径为列”的宽表
    wide_df = res_df.pivot(
        index="支出类别",
        columns="口径",
        values="收入弹性(双对数回归beta)",
    )

    # 年份信息也展开一份
    year_df = res_df.pivot(
        index="支出类别",
        columns="口径",
        values="年份起止",
    )

    # 合并在一起：弹性列名加个后缀
    wide_df.columns = [f"{c}_弹性" for c in wide_df.columns]
    year_df.columns = [f"{c}_年份" for c in year_df.columns]

    final_df = pd.concat([wide_df, year_df], axis=1)

    out_wide = os.path.join(base_dir, "income_elasticity_by_group.csv")
    final_df.to_csv(out_wide, encoding="utf-8-sig")
    print("已保存宽表：", out_wide)

    print("\n预览：")
    print(final_df.head())


if __name__ == "__main__":
    main()
