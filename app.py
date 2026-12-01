"""租金合理性檢查小工具（Streamlit）

啟動（在專案根目錄）：
    streamlit run app.py
"""
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from rent_checker import EQUIPMENT, RentChecker  # noqa: E402

st.set_page_config(page_title="這間房開價合理嗎？", page_icon="🏠", layout="wide")

VERDICT_STYLE = {
    "偏貴": ("#eb6834", "高於合理區間上限"),
    "合理": ("#52514e", "落在合理區間內"),
    "划算": ("#2a78d6", "低於合理區間下限"),
}


@st.cache_resource
def load_checker() -> RentChecker:
    return RentChecker()


rc = load_checker()

st.title("這間房開價合理嗎？")
st.caption("依內政部實價登錄雙北租賃成交資料（2023/07–2026/08，約 11.5 萬筆）訓練的 XGBoost 模型，"
           "估算條件相近物件的合理月租。")

# ---------------- 輸入 ----------------
with st.sidebar:
    st.header("物件條件")
    city = st.radio("縣市", ["臺北市", "新北市"], horizontal=True)
    district = st.selectbox("行政區", rc.districts(city))
    rent_type = st.selectbox("出租型態", ["整棟(戶)出租", "獨立套房", "分租套房", "分租雅房", "分層出租"], index=1)
    building = st.selectbox("建物型態", ["公寓(5樓含以下無電梯)", "華廈(10層含以下有電梯)",
                                       "住宅大樓(11層含以上有電梯)", "透天厝", "套房(1房1廳1衛)"], index=1)
    c1, c2 = st.columns(2)
    ping = c1.number_input("坪數", min_value=1.0, max_value=150.0, value=10.0, step=0.5)
    age = c2.number_input("屋齡（年）", min_value=0.0, max_value=80.0, value=30.0, step=1.0)
    floor = c1.number_input("所在樓層", min_value=-2, max_value=60, value=4)
    total_floor = c2.number_input("總樓層數", min_value=1, max_value=60, value=7)
    r1, r2, r3 = st.columns(3)
    rooms = r1.number_input("房", 0, 10, 1)
    halls = r2.number_input("廳", 0, 5, 0)
    baths = r3.number_input("衛", 0, 5, 1)

    st.subheader("設施")
    furniture = st.toggle("附傢俱", value=True)
    elevator = st.toggle("有電梯", value="有電梯" in building)
    manager = st.toggle("有管理員", value=False)
    mgmt_fee = st.toggle("租金已含管理費", value=False)
    equip = st.multiselect("附屬設備", EQUIPMENT, default=["冷氣", "熱水器", "冰箱", "洗衣機"])

    st.subheader("租約")
    service = st.selectbox(
        "租賃住宅服務", ["一般（房東自租或一般仲介）", "社會住宅包租代管"],
        help="社會住宅包租代管物件有政府補助，租金通常比一般行情低約兩成。")
    asking = st.number_input("開價（元／月，選填）", min_value=0, max_value=500_000, value=0, step=500)

x = {
    "縣市": city, "鄉鎮市區": district, "出租型態": rent_type, "建物型態": building,
    "租賃住宅服務": "社會住宅代管" if service.startswith("社會住宅") else "未填",
    "坪數": ping, "屋齡": age, "樓層": floor, "總樓層數": total_floor,
    "房": rooms, "廳": halls, "衛": baths,
    "附傢俱": int(furniture), "有電梯": int(elevator), "有管理員": int(manager),
    "租金含管理費": int(mgmt_fee), "設備": equip,
}
if floor > total_floor:
    st.sidebar.warning("所在樓層高於總樓層數，請確認。")

res = rc.check(x, asking or None)

# ---------------- 結果 ----------------
left, right = st.columns([3, 2], gap="large")
with left:
    st.subheader("合理租金")
    m1, m2, m3 = st.columns(3)
    m1.metric("模型估計（元／月）", f"{res.predicted:,.0f}")
    m2.metric("合理下限（元／月）", f"{res.low:,.0f}")
    m3.metric("合理上限（元／月）", f"{res.high:,.0f}")
    st.caption("合理區間：條件相近的物件中，約 80% 的成交租金落在這個範圍（測試集實際覆蓋 80.4%）。")

    if res.verdict:
        color, desc = VERDICT_STYLE[res.verdict]
        st.markdown(
            f"<div style='border-left:6px solid {color};padding:0.6rem 1rem;margin:0.6rem 0;"
            f"background:rgba(127,127,127,0.06);border-radius:4px'>"
            f"<div style='font-size:1.6rem;font-weight:700;color:{color}'>{res.verdict}</div>"
            f"<div>開價 NT$ {asking:,.0f}，{desc}；比模型估計{'高' if res.gap > 0 else '低'} "
            f"{abs(res.gap):.0%}。</div></div>", unsafe_allow_html=True)
        # 區間位置示意
        lo, hi = min(res.low, asking) * 0.85, max(res.high, asking) * 1.15
        pos = lambda v: (v - lo) / (hi - lo) * 100  # noqa: E731
        st.markdown(
            f"""<div style='position:relative;height:46px;margin:0.4rem 0 1.2rem'>
            <div style='position:absolute;top:18px;left:0;right:0;height:6px;background:#e4e3df;border-radius:3px'></div>
            <div style='position:absolute;top:14px;left:{pos(res.low):.1f}%;width:{pos(res.high) - pos(res.low):.1f}%;
                 height:14px;background:#a3a29c;border-radius:7px'></div>
            <div style='position:absolute;top:8px;left:calc({pos(asking):.1f}% - 2px);width:4px;height:26px;
                 background:{color};border-radius:2px'></div>
            <div style='position:absolute;top:34px;left:{pos(res.low):.1f}%;transform:translateX(-50%);font-size:0.75rem'>{res.low:,.0f}</div>
            <div style='position:absolute;top:34px;left:{pos(res.high):.1f}%;transform:translateX(-50%);font-size:0.75rem'>{res.high:,.0f}</div>
            <div style='position:absolute;top:-10px;left:{pos(asking):.1f}%;transform:translateX(-50%);font-size:0.75rem;color:{color};font-weight:700'>開價</div>
            </div>""", unsafe_allow_html=True)
    else:
        st.info("在左側輸入開價，就能判斷偏貴、合理或划算。")

    st.subheader("為什麼是這個價格？")
    st.caption("各條件讓這間房的每坪月租，比資料中的平均物件高或低多少（SHAP 解釋，前 8 項）。"
               "注意：資料中約 7 成是社宅包租代管，所以一般物件的「社宅包租代管」一項會顯示為推高租金。")
    contrib = res.contributions.head(8)
    chart = pd.DataFrame({"條件": contrib.index, "影響": (contrib.values * 100).round(1)})
    chart["方向"] = chart["影響"].map(lambda v: "推高租金" if v >= 0 else "壓低租金")
    chart["標籤"] = chart["影響"].map("{:+.1f}%".format)
    order = chart["條件"].tolist()
    bars = alt.Chart(chart).mark_bar(cornerRadiusEnd=4, height=18).encode(
        x=alt.X("影響:Q", title="對每坪月租的影響（%）"),
        y=alt.Y("條件:N", sort=order, title=None),
        color=alt.Color("方向:N", scale=alt.Scale(domain=["推高租金", "壓低租金"],
                                                range=["#eb6834", "#2a78d6"]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["條件", "標籤"])
    text = bars.mark_text(align="left", dx=4, color="#52514e").encode(
        text="標籤", color=alt.value("#52514e"))
    rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#a3a29c").encode(x="x:Q")
    st.altair_chart((bars + text + rule).properties(height=300), use_container_width=True)

with right:
    market = rc.market_type(city + district)
    st.subheader("所在行政區")
    st.markdown(f"**{city}{district}**：{market or '樣本不足，未分群'}")

    st.subheader("近一年相似成交")
    comps, stats = rc.comparables(x)
    if stats["筆數"]:
        st.markdown(f"同區、同出租型態、坪數 ±30% 的成交共 **{stats['筆數']:,} 筆**，"
                    f"月租中位數 **NT$ {stats['月租中位數']:,.0f}**"
                    f"（中間一半落在 {stats['P25']:,.0f}–{stats['P75']:,.0f}）。")
        show = comps.rename(columns={"土地位置建物門牌": "門牌", "租賃日期": "日期"}).copy()
        show["門牌"] = show["門牌"].str.replace(city + district, "", regex=False)
        show["附傢俱"] = show["附傢俱"].map({1: "有", 0: "無"})
        show = show[["日期", "月租金", "坪數", "屋齡", "樓層", "附傢俱", "門牌"]]
        st.dataframe(show, hide_index=True, use_container_width=True,
                     column_config={"月租金": st.column_config.NumberColumn(format="%d"),
                                    "坪數": st.column_config.NumberColumn(format="%.1f"),
                                    "屋齡": st.column_config.NumberColumn(format="%.0f"),
                                    "樓層": st.column_config.NumberColumn(format="%d")})
    else:
        st.write("近一年沒有條件相近的成交紀錄，模型估計的不確定性較高。")

with st.expander("使用限制"):
    st.markdown(
        "- 實價登錄只涵蓋經仲介或租賃住宅業者成交的案件，房東自租不必申報，因此行情偏向有業者經手的物件。\n"
        "- 模型以每坪月租訓練，在最新一季測試集的平均誤差（MAPE）約 13%。\n"
        "- 未納入裝潢、採光、屋況、距捷運站距離等資料中沒有的條件。\n"
        "- 結果僅供看房比價參考，不構成任何租賃建議。")
