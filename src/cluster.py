"""行政區分群：雙北各區可分成哪幾種租屋市場？（研究問題 4）

用法（在專案根目錄）：
    python src/cluster.py

每個行政區彙整成一列特徵，標準化後用 K-means 分群：
    整戶每坪月租中位數、套房每坪月租中位數、屋齡中位數、坪數中位數、
    套房比例（獨立套房＋分租套房＋分租雅房）、社宅包租代管比例、有電梯比例、附傢俱比例
k 由 Silhouette 分數與 Elbow 法決定，並用 Ward 階層式分群交叉驗證結果是否穩定。

輸出：
    data/processed/district_clusters.csv
    reports/cluster_results.txt
    reports/figures/cluster_*.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from eda import BLUE, GRAY, INK, INK2, ORANGE, SURFACE  # 共用字型與配色

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "rentals_clean.csv"
OUT = ROOT / "data" / "processed" / "district_clusters.csv"
REPORT = ROOT / "reports" / "cluster_results.txt"
FIG = ROOT / "reports" / "figures"

MIN_N = 100          # 樣本太少的區不參與分群（之後依最近群補上標記）
K_RANGE = range(2, 9)
SEED = 42
# dataviz 參考色盤的固定順序；分群數 ≤ 5
CLUSTER_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]

# 圓點太近、標籤會重疊的區，改放左側或下方
LABEL_OFFSET = {"新店區": (-6, 3, "right"), "文山區": (-6, 3, "right"), "中和區": (-6, 5, "right"),
                "板橋區": (-6, -10, "right"), "北投區": (5, -10, "left"), "萬里區": (5, 4, "left")}

FEATURES = ["整戶每坪月租", "套房每坪月租", "屋齡中位數", "整戶坪數中位數",
            "套房比例", "社宅比例", "有電梯比例", "附傢俱比例"]

log: list[str] = []


def say(s: str = "") -> None:
    print(s, flush=True)
    log.append(s)


def district_table(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df["極端每坪月租"] == 0].copy()
    df["行政區"] = df["縣市"] + df["鄉鎮市區"]
    suite = df["出租型態"].isin(["獨立套房", "分租套房", "分租雅房"])
    whole = df["出租型態"] == "整棟(戶)出租"
    g = df.groupby("行政區")
    t = pd.DataFrame({
        "縣市": g["縣市"].first(),
        "筆數": g.size(),
        "整戶每坪月租": df[whole].groupby("行政區")["每坪月租"].median(),
        "套房每坪月租": df[suite].groupby("行政區")["每坪月租"].median(),
        "屋齡中位數": g["屋齡"].median(),
        "整戶坪數中位數": df[whole].groupby("行政區")["坪數"].median(),
        "套房比例": suite.groupby(df["行政區"]).mean(),
        "社宅比例": g["社會住宅包租代管"].mean(),
        "有電梯比例": g["有電梯"].mean(),
        "附傢俱比例": g["附傢俱"].mean(),
        "整戶月租中位數": df[whole].groupby("行政區")["月租金"].median(),
    })
    return t


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA, encoding="utf-8-sig")
    t = district_table(df)
    main_t = t[t["筆數"] >= MIN_N].dropna(subset=FEATURES).copy()
    small = t.index.difference(main_t.index)
    say(f"行政區 {len(t)} 個；參與分群 {len(main_t)} 個（筆數 ≥ {MIN_N}）；"
        f"樣本太少、不分群：{', '.join(small)}")

    scaler = StandardScaler()
    X = scaler.fit_transform(main_t[FEATURES])

    # ---------- 選 k ----------
    say("\n== 選擇群數 k ==")
    rows = []
    for k in K_RANGE:
        km = KMeans(k, n_init=50, random_state=SEED).fit(X)
        rows.append({"k": k, "SSE": km.inertia_, "Silhouette": silhouette_score(X, km.labels_),
                     "最小群區數": int(np.bincount(km.labels_).min())})
    sel = pd.DataFrame(rows).set_index("k")
    say(sel.round(3).to_string())
    # k 的選擇：k=3 的 Silhouette 最高，但多出來那群只有三芝、萬里 2 區（離群區），
    # 核心區與外圍都會區仍混在一起；k=4 在 Elbow 圖上是 SSE 降幅轉折點（104→77 之後趨緩），
    # 並把臺北核心 6 區與「臺北外圍＋新北近郊」分開，最能對應實際的租屋市場，因此採用 k=4。
    k_best = 4
    say(f"採用 k = {k_best}：Elbow 轉折點；k=3 Silhouette 雖較高（{sel.loc[3, 'Silhouette']:.3f} vs "
        f"{sel.loc[4, 'Silhouette']:.3f}），但多出的一群只是 2 個離群區，核心與外圍仍混在一起。")
    fig_select(sel, k_best)

    km = KMeans(k_best, n_init=50, random_state=SEED).fit(X)
    # 依整戶每坪月租由高到低重新編號，讓群 1 永遠是最貴的
    order = pd.Series(km.cluster_centers_[:, FEATURES.index("整戶每坪月租")]).sort_values(ascending=False).index
    remap = {old: new for new, old in enumerate(order, start=1)}
    main_t["群"] = [remap[c] for c in km.labels_]

    # Ward 階層式分群：檢查穩定性
    Z = linkage(X, method="ward")
    ward = fcluster(Z, k_best, criterion="maxclust")
    ari = adjusted_rand_score(main_t["群"], ward)
    say(f"Ward 階層式分群與 K-means 的一致性（Adjusted Rand Index）：{ari:.2f}（1＝完全相同）")
    fig_dendrogram(Z, main_t)

    # 樣本少的區不硬指派（中位數不穩，指派結果沒意義），標為「樣本不足」
    t["群"] = 0
    t.loc[main_t.index, "群"] = main_t["群"]
    t["樣本少"] = t.index.isin(small)

    # ---------- 群特徵與命名 ----------
    prof = t[~t["樣本少"]].groupby("群")[FEATURES + ["整戶月租中位數"]].mean()
    prof["區數"] = t[~t["樣本少"]].groupby("群").size()
    names = name_clusters(prof)
    names[0] = "樣本不足"
    t["市場類型"] = t["群"].map(names)
    say("\n== 各群平均特徵 ==")
    show = prof.copy()
    for c in ["套房比例", "社宅比例", "有電梯比例", "附傢俱比例"]:
        show[c] = show[c].map("{:.0%}".format)
    show.index = [f"{i}. {names[i]}" for i in show.index]
    say(show.round(1).to_string())
    say("\n== 各群成員 ==")
    for c, g in t.sort_values("整戶每坪月租", ascending=False).groupby("群", sort=True):
        if c == 0:
            continue
        members = [d.replace("臺北市", "北市").replace("新北市", "新北") for d in g.index]
        say(f"  {c}. {names[c]}（{len(g)} 區）：{'、'.join(members)}")
    say(f"  樣本不足（筆數 < {MIN_N}，不分群）：{'、'.join(d.replace('新北市', '新北') for d in small)}")

    fig_profile(prof, names)
    fig_scatter(t, names)
    fig_map(t, names)

    out = t.reset_index().rename(columns={"index": "行政區"})
    out.round(3).to_csv(OUT, index=False, encoding="utf-8-sig")
    say(f"\n已輸出：{OUT.relative_to(ROOT)}")
    REPORT.write_text("\n".join(log), encoding="utf-8")


def name_clusters(prof: pd.DataFrame) -> dict[int, str]:
    """依群中心相對全體的高低自動命名（標準化後最突出的特徵）。"""
    z = (prof[FEATURES] - prof[FEATURES].mean()) / prof[FEATURES].std(ddof=0)
    names = {}
    # 群已依整戶每坪月租由高到低編號；基本名稱依序給定，再附上自動判斷的特色標籤
    base_names = ["高租金蛋黃區", "都會蛋白區", "平價通勤區", "低租金郊區", "最低租金區"]
    for c, r in z.iterrows():
        base = base_names[c - 1]
        tags = []
        if r["套房比例"] > 1.0:
            tags.append("套房多")
        if r["社宅比例"] > 1.0:
            tags.append("社宅多")
        if r["屋齡中位數"] > 1.0:
            tags.append("老屋多")
        if r["屋齡中位數"] < -1.0:
            tags.append("新屋多")
        if r["整戶坪數中位數"] > 1.0:
            tags.append("大坪數")
        names[c] = base + (f"（{'、'.join(tags)}）" if tags else "")
    return names


def fig_select(sel: pd.DataFrame, k_best: int) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    axes[0].plot(sel.index, sel["SSE"], color=BLUE, marker="o", ms=7, mec=SURFACE, mew=1.5)
    axes[0].set_title("Elbow 法：組內平方和")
    axes[0].set_xlabel("群數 k")
    axes[1].plot(sel.index, sel["Silhouette"], color=BLUE, marker="o", ms=7, mec=SURFACE, mew=1.5)
    axes[1].set_title("Silhouette 分數（越高越好）")
    axes[1].set_xlabel("群數 k")
    for ax in axes:
        ax.axvline(k_best, color=ORANGE, linestyle="--", linewidth=1.2)
    axes[1].annotate(f"採用 k={k_best}", (k_best, sel.loc[k_best, "Silhouette"]), xytext=(8, 8),
                     textcoords="offset points", color=INK2, fontsize=9)
    _save(fig, "cluster_01_choose_k.png")


def fig_dendrogram(Z, t: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 4))
    labels = [d.replace("臺北市", "北").replace("新北市", "新") for d in t.index]
    dendrogram(Z, labels=labels, leaf_rotation=90, leaf_font_size=9, ax=ax,
               color_threshold=None, above_threshold_color=GRAY)
    ax.set_title("Ward 階層式分群樹狀圖（驗證 K-means 結果）")
    ax.set_ylabel("合併距離")
    ax.grid(False)
    _save(fig, "cluster_02_dendrogram.png")


def fig_profile(prof: pd.DataFrame, names: dict) -> None:
    """各群在每個特徵上的標準化分數（熱圖）。"""
    from eda import DIVERGING
    z = (prof[FEATURES] - prof[FEATURES].mean()) / prof[FEATURES].std(ddof=0)
    fig, ax = plt.subplots(figsize=(9, 0.7 * len(z) + 1.6))
    im = ax.imshow(z.values, cmap=DIVERGING, vmin=-2, vmax=2, aspect="auto")
    ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=30, ha="right")
    ax.set_yticks(range(len(z)), [f"{i}. {names[i]}" for i in z.index])
    fmt = {"整戶每坪月租": "{:.0f}", "套房每坪月租": "{:.0f}", "屋齡中位數": "{:.0f} 年",
           "整戶坪數中位數": "{:.0f} 坪", "套房比例": "{:.0%}", "社宅比例": "{:.0%}",
           "有電梯比例": "{:.0%}", "附傢俱比例": "{:.0%}"}
    for i, c in enumerate(z.index):
        for j, f in enumerate(FEATURES):
            ax.text(j, i, fmt[f].format(prof.loc[c, f]), ha="center", va="center", fontsize=9,
                    color=SURFACE if abs(z.iloc[i, j]) > 1.3 else INK)
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="相對各群平均（標準化）", shrink=0.8)
    ax.set_title("各市場類型的特徵（格內為實際數值，顏色為相對高低）")
    _save(fig, "cluster_03_profile.png")


def fig_scatter(t: pd.DataFrame, names: dict) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for c in sorted(t["群"].unique()):
        if c == 0:
            continue
        g = t[t["群"] == c]
        ax.scatter(g["整戶每坪月租"], g["套房比例"] * 100, s=np.clip(g["筆數"] / 25, 20, 400),
                   color=CLUSTER_COLORS[c - 1], alpha=0.85, edgecolors=SURFACE, linewidths=1.5,
                   label=f"{c}. {names[c]}")
        for d, r in g.iterrows():
            dx, dy, ha = LABEL_OFFSET.get(d[3:], (5, 3, "left"))
            ax.annotate(d[3:], (r["整戶每坪月租"], r["套房比例"] * 100), xytext=(dx, dy),
                        textcoords="offset points", fontsize=8, color=INK2, ha=ha)
    ax.set_xlabel("整戶每坪月租中位數（元）")
    ax.set_ylabel("套房比例（%）")
    ax.set_title("雙北租屋市場分群（圓點大小＝成交筆數）")
    leg = ax.legend(frameon=False, loc="lower right", fontsize=9)
    for h in leg.legend_handles:
        h.set_sizes([60])
    _save(fig, "cluster_04_scatter.png")


def fig_map(t: pd.DataFrame, names: dict) -> None:
    """雙北租屋市場類型地圖（需要 data/raw/boundaries/ 的內政部鄉鎮市區界線）。"""
    shp = sorted((ROOT / "data" / "raw" / "boundaries").glob("TOWN_MOI_*.shp"))
    if not shp:
        say("（找不到行政區界線檔，略過地圖）")
        return
    import geopandas as gpd
    from matplotlib.patches import Patch

    g = gpd.read_file(shp[-1], encoding="utf-8")
    g = g[g["COUNTYNAME"].isin(["臺北市", "新北市"])].to_crs(3826)  # TWD97 TM2，面積與形狀不變形
    g["行政區"] = g["COUNTYNAME"] + g["TOWNNAME"]
    g = g.merge(t[["群", "樣本少"]], left_on="行政區", right_index=True, how="left")
    g["群"] = g["群"].fillna(0).astype(int)

    fig, ax = plt.subplots(figsize=(9, 9))
    for c in sorted(g["群"].unique()):
        part = g[g["群"] == c]
        if c == 0:
            part.plot(ax=ax, color="#ecebe7", edgecolor=SURFACE, linewidth=0.8, hatch="///")
        else:
            part.plot(ax=ax, color=CLUSTER_COLORS[c - 1], edgecolor=SURFACE, linewidth=0.8)
    # 縣市界加粗
    county = g.dissolve("COUNTYNAME")
    county["geometry"] = county.buffer(5).buffer(-5)  # 消除原始圖資共界線的微小縫隙
    county.boundary.plot(ax=ax, color=INK, linewidth=1.2)
    for _, r in g.iterrows():
        pt = r.geometry.representative_point()
        ax.annotate(r["TOWNNAME"].rstrip("區"), (pt.x, pt.y), ha="center", va="center", fontsize=7,
                    color=INK if r["群"] in (0, 4) else SURFACE)
    handles = [Patch(facecolor=CLUSTER_COLORS[c - 1], label=f"{c}. {names[c]}")
               for c in sorted(n for n in names if n > 0)]
    handles.append(Patch(facecolor="#ecebe7", hatch="///", edgecolor=GRAY, label="樣本不足或無租賃資料"))
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=9)
    ax.set_axis_off()
    ax.set_title("雙北租屋市場類型地圖（K-means，k=4）")
    ax.text(0.01, 0.01, "邊界：內政部國土測繪中心鄉鎮市區界線（政府資料開放授權）",
            transform=ax.transAxes, fontsize=7, color=INK2)
    _save(fig, "cluster_05_map.png")


def _save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight", dpi=160)
    plt.close(fig)
    say(f"[圖] reports/figures/{name}")


if __name__ == "__main__":
    main()
