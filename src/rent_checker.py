"""租金合理性檢查：給定物件條件，回傳合理租金區間、判斷與主要影響因素。

供 app.py（Streamlit 介面）使用，也可單獨 import 測試：
    from rent_checker import RentChecker
    rc = RentChecker()
    rc.check({...條件...}, asking_rent=18000)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "xgb_rent.joblib"
CLEAN = ROOT / "data" / "processed" / "rentals_clean.csv"
CLUSTERS = ROOT / "data" / "processed" / "district_clusters.csv"

# 使用者介面不問、用典型值帶入的欄位
DEFAULTS = {
    "有隔間": 1, "租期月數": 12, "續租": 0, "多人共同承租": 0, "租金含稅": 0,
    "含增建或未登記": 0, "僅租部分面積": 0, "面積含車位": 0,
}
EQUIPMENT = ["冷氣", "熱水器", "洗衣機", "冰箱", "網路", "有線電視", "瓦斯"]

FEATURE_LABELS = {  # SHAP 解釋時顯示的名稱
    "行政區": "行政區", "出租型態": "出租型態", "建物型態": "建物型態", "租賃住宅服務": "租賃住宅服務",
    "坪數": "坪數", "屋齡": "屋齡", "樓層": "樓層", "總樓層數": "總樓層數", "樓層比": "樓層高低",
    "房": "房數", "廳": "廳數", "衛": "衛浴數", "社會住宅包租代管": "社宅包租代管",
    "附傢俱": "附傢俱", "有電梯": "電梯", "有管理員": "管理員", "有管理組織": "管理組織",
    "租金含管理費": "租金含管理費", "設備數": "設備數量", "月份序": "成交時間",
}


@dataclass
class CheckResult:
    predicted: float          # 模型預測月租
    low: float                # 合理區間下限（80%）
    high: float               # 合理區間上限
    verdict: str | None       # 偏貴／合理／划算（沒輸入開價時為 None）
    gap: float | None         # 開價相對預測值的差距（比例）
    contributions: pd.Series  # 各條件對每坪月租的影響（比例，已合併 one-hot）


class RentChecker:
    def __init__(self) -> None:
        bundle = joblib.load(MODEL)
        self.pipe = bundle["pipeline"]
        self.q = bundle["interval_log_quantiles"]
        self.cat_cols, self.num_cols = bundle["cat_cols"], bundle["num_cols"]
        self.data = pd.read_csv(CLEAN, encoding="utf-8-sig", parse_dates=["租賃日期"])
        self.data["行政區"] = self.data["縣市"] + self.data["鄉鎮市區"]
        self.latest_month = int((self.data["租賃日期"].dt.year.max() - 2023) * 12
                                + self.data.loc[self.data["租賃日期"].idxmax(), "租賃日期"].month - 7)
        self.clusters = pd.read_csv(CLUSTERS, encoding="utf-8-sig").set_index("行政區")
        # 模型訓練時合併過的小區：不在 one-hot 類別中的行政區改用「其他偏遠區」
        enc = self.pipe.named_steps["prep"].named_transformers_["cat"]
        self.known_districts = set(enc.categories_[self.cat_cols.index("行政區")])
        self._explainer = None

    # ---------- 選單選項 ----------
    def districts(self, city: str) -> list[str]:
        d = self.data[self.data["縣市"] == city]
        return d["鄉鎮市區"].value_counts().index.tolist()

    def options(self, col: str) -> list[str]:
        return self.data[col].value_counts().index.tolist()

    def market_type(self, district: str) -> str | None:
        if district in self.clusters.index:
            r = self.clusters.loc[district]
            return None if r["群"] == 0 else str(r["市場類型"])
        return None

    # ---------- 核心 ----------
    def build_row(self, x: dict) -> pd.DataFrame:
        row = {**DEFAULTS, **x}
        district = row["縣市"] + row["鄉鎮市區"]
        row["行政區"] = district if district in self.known_districts else row["縣市"] + "其他偏遠區"
        row["樓層比"] = row["樓層"] / row["總樓層數"] if row.get("總樓層數") else np.nan
        row["社會住宅包租代管"] = int("社會住宅" in row["租賃住宅服務"])
        row["有管理組織"] = row.get("有管理組織", row["有管理員"])
        equip = row.pop("設備", [])
        for e in EQUIPMENT:
            row[f"設備_{e}"] = int(e in equip)
        row["設備數"] = len(equip)
        row["月份序"] = self.latest_month
        return pd.DataFrame([row])[self.cat_cols + self.num_cols]

    def check(self, x: dict, asking_rent: float | None = None) -> CheckResult:
        X = self.build_row(x)
        log_ping = float(self.pipe.predict(X)[0])
        ping = float(X["坪數"].iloc[0])
        q = self.q.loc[X["出租型態"].iloc[0]]
        pred = np.exp(log_ping) * ping
        low = np.exp(log_ping + q[0.10]) * ping
        high = np.exp(log_ping + q[0.90]) * ping
        verdict = gap = None
        if asking_rent:
            gap = asking_rent / pred - 1
            verdict = "偏貴" if asking_rent > high else "划算" if asking_rent < low else "合理"
        return CheckResult(pred, low, high, verdict, gap, self.explain(X))

    def explain(self, X: pd.DataFrame) -> pd.Series:
        """SHAP：這間房的各項條件讓每坪月租比『平均物件』高或低多少（%）。"""
        import shap
        prep, model = self.pipe.named_steps["prep"], self.pipe.named_steps["model"]
        if self._explainer is None:
            self._explainer = shap.TreeExplainer(model)
        Xt = pd.DataFrame(prep.transform(X), columns=prep.get_feature_names_out())
        sv = self._explainer.shap_values(Xt)[0]

        def origin(col: str) -> str:
            for c in self.cat_cols:
                if col.startswith(c + "_"):
                    return c
            col = col.replace("missingindicator_", "")
            return "設備" if col.startswith("設備_") or col == "設備數" else col
        s = pd.Series(sv, index=[origin(c) for c in Xt.columns]).groupby(level=0).sum()
        s.index = [FEATURE_LABELS.get(i, i) for i in s.index]
        return np.expm1(s).sort_values(key=np.abs, ascending=False)

    def comparables(self, x: dict, n: int = 10) -> tuple[pd.DataFrame, dict]:
        """同區、同出租型態、坪數相近（±30%）的近一年成交案件。"""
        d = self.data
        cutoff = d["租賃日期"].max() - pd.DateOffset(years=1)
        m = ((d["縣市"] == x["縣市"]) & (d["鄉鎮市區"] == x["鄉鎮市區"]) & (d["出租型態"] == x["出租型態"])
             & d["坪數"].between(x["坪數"] * 0.7, x["坪數"] * 1.3) & (d["租賃日期"] >= cutoff)
             & (d["極端每坪月租"] == 0))
        sub = d[m].copy()
        stats = {"筆數": len(sub), "月租中位數": sub["月租金"].median() if len(sub) else np.nan,
                 "P25": sub["月租金"].quantile(0.25) if len(sub) else np.nan,
                 "P75": sub["月租金"].quantile(0.75) if len(sub) else np.nan}
        sub["坪數差"] = (sub["坪數"] - x["坪數"]).abs()
        cols = ["租賃日期", "土地位置建物門牌", "月租金", "坪數", "屋齡", "樓層", "附傢俱", "有電梯", "租賃住宅服務"]
        top = sub.sort_values(["坪數差", "租賃日期"], ascending=[True, False]).head(n)[cols]
        top["租賃日期"] = top["租賃日期"].dt.strftime("%Y-%m-%d")
        return top, stats
