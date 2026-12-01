# DataMining_FinalProject

**這間房開價合理嗎？以實價登錄資料探勘雙北租金行情與異常物件**

Data Mining 期末專題（第 2 組：吳承軒、葉承翰、周妤、巫佳祐）。用內政部實價登錄的雙北租賃成交資料（2023/07–2026/08，清理後 114,907 筆），建立合理租金模型、找出偏貴與划算的物件，並把行政區分成不同的租屋市場。

## 主要結果

| 研究問題 | 方法 | 結果 |
| --- | --- | --- |
| 1. 哪些條件最影響租金 | SHAP | 坪數、行政區、社宅包租代管影響最大；社宅同條件每坪便宜約 24% |
| 2. 合理租金是多少 | 線性迴歸 vs Random Forest vs XGBoost | XGBoost 最新一季測試集 MAPE 13.0%、R² 0.868；80% 合理區間實際覆蓋 80.4% |
| 3. 哪些物件偏離行情 | 模型殘差 robust z＋Isolation Forest＋同路段行情 | 明顯偏貴 697 筆、明顯划算 2,558 筆；偏貴多與面積登錄、租金含費用有關，划算集中在社宅 |
| 4. 雙北租屋市場類型 | K-means（Ward 階層式分群驗證） | 高租金蛋黃區、都會蛋白區、平價通勤區、低租金郊區四類 |

另附租金合理性檢查工具（Streamlit）：輸入物件條件與開價，輸出合理租金區間、偏貴／合理／划算判斷、SHAP 原因與近一年相似成交。

## 重現步驟

需要 Python 3.12。在專案根目錄依序執行：

```bash
pip install -r requirements.txt
python src/download_data.py   # 下載實價登錄租賃資料與行政區界線到 data/raw/
python src/preprocess.py      # 清理 → data/processed/rentals_clean.csv
python src/eda.py             # 探索性分析圖表
python src/model.py           # 模型比較、合理區間、SHAP → models/xgb_rent.joblib
python src/anomaly.py         # 異常偵測
python src/cluster.py         # 行政區分群與地圖
python -m streamlit run app.py   # 開啟租金檢查工具
```

repo 已附上處理後資料（`data/processed/`）與訓練好的模型（`models/xgb_rent.joblib`），clone 後安裝套件即可直接執行 `python -m streamlit run app.py`。原始資料約 100 MB 未放進 repo，需要時用 `python src/download_data.py` 下載。

## 資料夾

- `src/`：各步驟程式；`src/rent_checker.py` 是租金檢查工具的預測邏輯
- `app.py`：Streamlit 介面
- `reports/figures/`：所有圖表
- `reports/*.txt`：各步驟的數字摘要；`reports/anomaly_review_sample.csv` 為人工抽查樣本

## 資料來源

- [內政部不動產成交案件實際資訊資料供應系統](https://plvr.land.moi.gov.tw/DownloadOpenData)：租賃案件
- [鄉鎮市區界線（TWD97 經緯度）](https://data.gov.tw/dataset/7441)：內政部國土測繪中心

皆採政府資料開放授權條款－第 1 版。
