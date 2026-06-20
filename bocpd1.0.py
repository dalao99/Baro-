import os
import json
import numpy as np
import pandas as pd

from functools import partial
from baro._bocpd import (
    online_changepoint_detection,
    constant_hazard,
    MultivariateT
)


# =========================
# 配置
# =========================
ROOT = r"E:\baro-main\data\fse-ss"


# =========================
# BOCPD核心
# =========================
def run_bocpd(df):
    df = df.copy()

    # 1. 选特征（论文一致）
    cols = []
    for c in df.columns:
        if c == "time":
            continue
        if "latency" in c or "_error" in c:
            cols.append(c)

    if len(cols) == 0:
        return []

    data = df[cols].fillna(0)

    # 2. 去常数列
    data = data.loc[:, data.std() > 0]

    X = data.to_numpy()

    if len(X) < 10:
        return []

    # =========================
    # BOCPD
    # =========================
    R, maxes = online_changepoint_detection(
        X,
        partial(constant_hazard, 50),
        MultivariateT(dims=X.shape[1])
    )

    # =========================
    # 提取候选变点
    # =========================
    cps = []
    for i in range(1, len(maxes)):
        if abs(maxes[i] - maxes[i - 1]) > 1:
            cps.append([i, float(abs(maxes[i] - maxes[i - 1]))])

    n = len(X)

    # =========================
    # Step 1: 去掉末尾假变点
    # =========================
    cps = [c for c in cps if c[0] < n - max(5, int(0.05 * n))]

    # =========================
    # Step 2: fallback（关键）
    # =========================
    if len(cps) == 0:

        # 用“波动最大位置”作为 fallback（你刚刚问的）
        scores = np.std(X, axis=1)
        idx = int(np.argmax(scores))

        # 防止边界
        idx = int(np.clip(idx, 5, n - 5))

        cps = [[idx, 1.0]]

    # =========================
    # Step 3: 排序 + 去噪
    # =========================
    cps = sorted(cps, key=lambda x: -x[1])

    # 最多保留2~3个点
    cps = cps[:3]

    return cps


# =========================
# 单case处理
# =========================
def process_case(root):
    csv_path = os.path.join(root, "simple_data.csv")

    if not os.path.exists(csv_path):
        return

    df = pd.read_csv(csv_path)

    cps = run_bocpd(df)

    out_path = os.path.join(root, "naive_bocpd.json")

    with open(out_path, "w") as f:
        json.dump(cps, f)

    print("saved:", root)
    print("cps:", cps)


# =========================
# 主循环
# =========================
def main():
    for root, dirs, files in os.walk(ROOT):
        if "simple_data.csv" in files:
            print("\nprocessing:", root)
            process_case(root)


if __name__ == "__main__":
    main()