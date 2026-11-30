# -*- coding: utf-8 -*-
"""
🛡️ Insurance Advisor — เว็บแนะนำแผน/ทุน/งบเบี้ยประกัน (Streamlit)

รัน:      streamlit run app.py
ต้องมี:   insurance_models.joblib, insurance_utils.py, customers_with_clusters.csv (สร้างจาก notebook)
"""
import os

import numpy as np
import pandas as pd
import streamlit as st

import insurance_utils as iu  # ต้อง import ก่อนโหลดโมเดล (โมเดลอ้างอิงคลาสในไฟล์นี้)

st.set_page_config(page_title="Insurance Advisor", page_icon="🛡️", layout="wide")

HERE = os.path.dirname(os.path.abspath(__file__))
PLAN_INFO = {
    "แผนคุ้มครองชีวิตและภาระหนี้ครอบครัว": ("🏠", "ทุนประกันชีวิตสูง คุ้มครองหนี้และคนในครอบครัวที่พึ่งพารายได้"),
    "แผนเน้นสุขภาพและอุบัติเหตุ": ("🩺", "เน้นค่ารักษา/อุบัติเหตุ เบี้ยไม่สูง เหมาะกับคนที่ภาระยังน้อย"),
    "แผนโรคร้ายแรงและวางแผนเกษียณ/ลดหย่อนภาษี": ("🎯", "เน้นโรคร้ายแรง + ออม/บำนาญ และใช้สิทธิลดหย่อนภาษี"),
    "แผนความคุ้มครองสมดุลรอบด้าน": ("⚖️", "กระจายความคุ้มครองชีวิต สุขภาพ และออมอย่างสมดุล"),
}


def baht(x, digits=0):
    return f"{x:,.{digits}f}"


def estimate_tax_rate(income):
    """ประมาณอัตราภาษีขั้นสูงสุดจากรายได้ต่อปี (หักค่าใช้จ่าย 50% ไม่เกิน 100,000 และลดหย่อนส่วนตัว 60,000)"""
    net = income - min(income * 0.5, 100_000) - 60_000
    for limit, rate in [(150_000, 0), (300_000, 5), (500_000, 10), (750_000, 15),
                        (1_000_000, 20), (2_000_000, 25), (5_000_000, 30)]:
        if net <= limit:
            return rate
    return 35


# ---------------------------------------------------------------------------
# โหลดโมเดล
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="กำลังโหลดโมเดล...")
def load_bundle():
    import joblib
    return joblib.load(os.path.join(HERE, "insurance_models.joblib"))


@st.cache_data
def load_customers():
    path = os.path.join(HERE, "customers_with_clusters.csv")
    return pd.read_csv(path) if os.path.exists(path) else None


try:
    bundle = load_bundle()
except Exception as e:  # ไฟล์ไม่มี หรือเวอร์ชัน scikit-learn ไม่ตรง
    st.error("โหลดโมเดลไม่สำเร็จ — ตรวจว่ามีไฟล์ `insurance_models.joblib` และ `scikit-learn` ใน requirements.txt "
             "เป็นเวอร์ชันเดียวกับที่ notebook พิมพ์ไว้")
    st.exception(e)
    st.stop()

choices, med, rng = bundle["choices"], bundle["medians"], bundle["ranges"]

# ---------------------------------------------------------------------------
# แถบข้อมูลลูกค้า
# ---------------------------------------------------------------------------
st.sidebar.title("🛡️ ข้อมูลลูกค้า")
st.sidebar.caption("กรอกแล้วกด “วิเคราะห์” ผลจะอัปเดตทางขวา")

with st.sidebar.form("customer"):
    st.markdown("**ข้อมูลส่วนตัว**")
    age = st.number_input("อายุ (ปี)", 18, 75, int(med["age"]))
    sex = st.selectbox("เพศ", choices["sex"])
    marital = st.selectbox("สถานภาพ", choices["marital"], index=choices["marital"].index("สมรส") if "สมรส" in choices["marital"] else 0)
    dep = st.slider("จำนวนผู้พึ่งพา (คน)", 0, 8, int(med["dep"]))

    st.markdown("**การเงิน (บาท/ปี)**")
    income = st.number_input("รายได้ต่อปี", 100_000, 30_000_000, int(med["income"]), step=50_000)
    expense = st.number_input("รายจ่ายต่อปี", 0, 30_000_000, int(med["expense"]), step=50_000)
    debt = st.number_input("ภาระหนี้สินคงเหลือ", 0, 50_000_000, int(med["debt"]), step=100_000)
    auto_tax = st.checkbox("ประมาณฐานภาษีจากรายได้ให้อัตโนมัติ", value=True)
    tax_manual = st.selectbox("ฐานอัตราภาษี (%) — ใช้เมื่อไม่ติ๊กด้านบน", [0, 5, 10, 15, 20, 25, 30, 35], index=3)

    st.markdown("**ความคุ้มครองเดิม**")
    welfare = st.selectbox("สวัสดิการเดิม", choices["welfare"])
    life_old = st.number_input("ทุนประกันชีวิตเดิม", 0, 30_000_000, int(med["life_old"]), step=100_000)
    room_old = st.number_input("วงเงินค่าห้องเดิม (บาท/วัน)", 0, 20_000, int(med["room_old"]), step=500)
    prem_old = st.number_input("เบี้ยประกันที่จ่ายอยู่เดิม (บาท/ปี)", 0, 1_000_000, int(med["prem_old"]), step=1_000)

    st.markdown("**สุขภาพและความต้องการ**")
    disease = st.selectbox("โรคประจำตัว", choices["disease"])
    risk = st.selectbox("พฤติกรรมเสี่ยง", choices["risk"])
    hosp = st.selectbox("ระดับโรงพยาบาลที่ต้องการ", choices["hosp"], index=choices["hosp"].index("โรงพยาบาลเอกชนทั่วไป") if "โรงพยาบาลเอกชนทั่วไป" in choices["hosp"] else 0)
    retire = st.selectbox("อายุเป้าหมายเกษียณ", [55, 60, 65], index=1)
    parents_health = st.number_input("เบี้ยสุขภาพบิดามารดา (บาท/ปี) — ใช้คำนวณลดหย่อน", 0, 100_000, 0, step=1_000)
    submitted = st.form_submit_button("🔍 วิเคราะห์", use_container_width=True)

tax_rate = estimate_tax_rate(income) if auto_tax else tax_manual
inputs = dict(age=age, sex=sex, marital=marital, dep=dep, income=income, expense=expense, debt=debt,
              welfare=welfare, life_old=life_old, room_old=room_old, prem_old=prem_old,
              disease=disease, risk=risk, hosp=hosp, retire=retire, tax=tax_rate)

res = iu.predict_customer(bundle, inputs)
reg = res["reg"]
parts = res["budget_parts_sum"]
tax = iu.tax_deduction(reg["p_life"], reg["p_health"], reg["p_save"], income, tax_rate, parents_health)

# ---------------------------------------------------------------------------
# หน้าหลัก
# ---------------------------------------------------------------------------
st.title("🛡️ Insurance Advisor")
st.caption("ระบบต้นแบบแนะนำแผน ทุน และงบเบี้ยประกัน จากโมเดล Machine Learning + สูตรคำนวณเบี้ยตามอายุ — เพื่อการศึกษา ไม่ใช่คำแนะนำทางการเงินหรือใบเสนอราคา")

tab_rec, tab_age, tab_seg, tab_model, tab_about = st.tabs(
    ["🎯 ผลแนะนำ", "📈 เบี้ยตามอายุ", "👥 กลุ่มลูกค้า", "📊 คุณภาพโมเดล", "ℹ️ เกี่ยวกับ"])

# ============================ ผลแนะนำ ============================
with tab_rec:
    icon, desc = PLAN_INFO.get(res["plan"], ("🛡️", ""))
    top_p = res["plan_proba"][res["plan"]]
    st.subheader(f"{icon} {res['plan']}")
    st.write(desc + f"  \n*ความมั่นใจของโมเดล {top_p:.0%}*")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ทุนประกันชีวิตที่แนะนำ", baht(reg["life_rec"]) + " ฿",
              help="ทำนายจากโมเดล Regression เทียบกับทุนเดิมของคุณ")
    c2.metric("งบเบี้ยรวม/ปี", baht(parts) + " ฿", f"{parts / income:.1%} ของรายได้", delta_color="off")
    c3.metric("เฉลี่ยต่อเดือน", baht(parts / 12) + " ฿")
    c4.metric("ภาษีที่ประหยัดได้ (ประมาณ)", baht(tax["ภาษีที่ประหยัดได้ (โดยประมาณ)"]) + " ฿",
              f"ฐานภาษี {tax_rate}%", delta_color="off")

    if parts / income > 0.20:
        st.warning("งบเบี้ยที่แนะนำสูงกว่า 20% ของรายได้ — ควรทบทวนความจำเป็นและเลือกทำเฉพาะความคุ้มครองหลักก่อน")
    if expense > income:
        st.warning("รายจ่ายมากกว่ารายได้ — การเพิ่มเบี้ยประกันอาจกระทบกระแสเงินสด")

    left, right = st.columns([1.1, 1])
    with left:
        st.markdown("#### งบเบี้ยแต่ละประเภท")
        parts_df = pd.DataFrame({
            "ประเภท": ["ประกันชีวิต", "สุขภาพ + โรคร้ายแรง", "ออมทรัพย์/บำนาญ", "อุบัติเหตุ"],
            "บาท/ปี": [reg["p_life"], reg["p_health"], reg["p_save"], reg["p_acc"]],
        })
        parts_df["บาท/เดือน"] = parts_df["บาท/ปี"] / 12
        parts_df["% ของรายได้"] = parts_df["บาท/ปี"] / income * 100
        st.bar_chart(parts_df.set_index("ประเภท")[["บาท/ปี"]], height=260)
        st.dataframe(parts_df.style.format({"บาท/ปี": "{:,.0f}", "บาท/เดือน": "{:,.0f}", "% ของรายได้": "{:.1f}"}),
                     hide_index=True, use_container_width=True)
        if prem_old > 0:
            diff = parts - prem_old
            st.caption(f"เบี้ยที่จ่ายอยู่เดิม {baht(prem_old)} ฿/ปี → งบแนะนำ{'เพิ่ม' if diff >= 0 else 'ลด'} {baht(abs(diff))} ฿/ปี")
    with right:
        st.markdown("#### โอกาสของแต่ละแผน")
        proba = pd.Series(res["plan_proba"]).sort_values(ascending=False)
        pdf = pd.DataFrame({"โอกาส (%)": (proba * 100).round(1)})
        pdf.index = [f"{PLAN_INFO.get(i, ('', ''))[0]} {i}" for i in pdf.index]
        st.bar_chart(pdf, height=260)

    st.markdown("#### เบี้ยโดยประมาณจาก “สูตร” เมื่อทำทุนตามที่แนะนำ")
    sum_rec = np.array([reg["life_rec"]])
    term = float(iu.est_term_premium([age], [sex], [risk], [disease], sum_rec)[0])
    whole = float(iu.est_whole_life_premium([age], [sex], [risk], [disease], sum_rec)[0])
    health_f = float(iu.est_health_premium([age], [sex], [hosp], [disease], [risk], [income])[0])
    save_f = float(iu.est_saving_premium([age], [retire], [expense], [income])[0])
    acc_f = float(iu.est_accident_premium([income])[0])
    f1, f2, f3, f4, f5 = st.columns(5)
    f1.metric("ชีวิต Term", baht(term) + " ฿/ปี", help="ทุนตามที่แนะนำ ประกันระยะสั้น เบี้ยถูกแต่ไม่มีเงินคืน")
    f2.metric("ชีวิตตลอดชีพ 20 ปี", baht(whole) + " ฿/ปี", help="มีส่วนออมแฝง เบี้ยแพงกว่า Term มาก")
    f3.metric("สุขภาพ + CI", baht(health_f) + " ฿/ปี")
    f4.metric("ออมเพื่อเกษียณ", baht(save_f) + " ฿/ปี")
    f5.metric("อุบัติเหตุ", baht(acc_f) + " ฿/ปี")
    st.caption("ตัวเลขชุดนี้มาจากสูตรประมาณการตามอายุ/สุขภาพ/พฤติกรรม ซึ่งจะต่างจากงบที่โมเดล ML แนะนำ (ML เรียนรู้ว่าลูกค้าลักษณะนี้มักตั้งงบเท่าไรเมื่อคำนึงถึงรายได้) "
               "ใช้เทียบให้เห็นว่าทุนที่แนะนำ ถ้าทำเป็นแบบ Term กับแบบตลอดชีพ เบี้ยต่างกันแค่ไหน")

    st.markdown("#### 💸 ลดหย่อนภาษีจากเบี้ยที่แนะนำ")
    t_df = pd.DataFrame({"รายการ": [k for k in tax if k not in ("รวมลดหย่อน", "ภาษีที่ประหยัดได้ (โดยประมาณ)")],
                         "ลดหย่อนได้ (บาท)": [v for k, v in tax.items() if k not in ("รวมลดหย่อน", "ภาษีที่ประหยัดได้ (โดยประมาณ)")]})
    st.dataframe(t_df.style.format({"ลดหย่อนได้ (บาท)": "{:,.0f}"}), hide_index=True, use_container_width=True)
    st.caption("เกณฑ์ที่ใช้ (ปีภาษี 2568–2569): ประกันชีวิต/สะสมทรัพย์ (คุ้มครอง ≥ 10 ปี) ไม่เกิน 100,000 รวมสุขภาพตนเอง (ไม่เกิน 25,000), "
               "สุขภาพบิดามารดา ไม่เกิน 15,000, ประกันบำนาญ ไม่เกิน 15% ของเงินได้และไม่เกิน 200,000, "
               "รวมกองทุนเกษียณอื่น ๆ ไม่เกิน 500,000 — ตรวจเงื่อนไขล่าสุดกับกรมสรรพากรก่อนใช้จริง "
               "ภาษีที่ประหยัดได้คำนวณคร่าว ๆ ที่อัตราภาษีขั้นสูงสุดของคุณ")

    st.markdown("#### 👥 คุณคล้ายลูกค้ากลุ่มไหน")
    st.info(f"**{res['cluster_name']}**  \n{res['cluster_tip']}")

# ============================ เบี้ยตามอายุ ============================
with tab_age:
    st.markdown("### เบี้ยโดยประมาณตามอายุ (ตามโปรไฟล์ของคุณ)")
    st.caption("เปลี่ยนโปรไฟล์ที่แถบซ้าย ใช้ทุนประกันชีวิตตามที่แนะนำ — ดูว่า “ยิ่งรอ ยิ่งแพง” แค่ไหน")
    ages = np.arange(20, 66)
    n = len(ages)
    s_ = [sex] * n
    curve = pd.DataFrame({
        "อายุ": ages,
        "ชีวิต Term": iu.est_term_premium(ages, s_, [risk] * n, [disease] * n, np.full(n, reg["life_rec"])),
        "ชีวิตตลอดชีพ 20 ปี": iu.est_whole_life_premium(ages, s_, [risk] * n, [disease] * n, np.full(n, reg["life_rec"])),
        "สุขภาพ + CI": iu.est_health_premium(ages, s_, [hosp] * n, [disease] * n, [risk] * n, np.full(n, income)),
    }).set_index("อายุ")
    st.line_chart(curve, height=380)

    st.markdown("#### ถ้าซื้อช้าไป จะต่างแค่ไหน")
    base_row = curve.loc[min(max(age, 20), 65)]
    rows = []
    for delay in (0, 3, 5, 10):
        a = min(age + delay, 65)
        r = curve.loc[a]
        rows.append({"ซื้อเมื่ออายุ": a, "Term (฿/ปี)": r["ชีวิต Term"], "ตลอดชีพ 20 ปี (฿/ปี)": r["ชีวิตตลอดชีพ 20 ปี"],
                     "สุขภาพ+CI (฿/ปี)": r["สุขภาพ + CI"],
                     "สุขภาพ+CI เทียบวันนี้": f"{(r['สุขภาพ + CI'] / base_row['สุขภาพ + CI'] - 1) * 100:+.0f}%"})
    st.dataframe(pd.DataFrame(rows).style.format({"Term (฿/ปี)": "{:,.0f}", "ตลอดชีพ 20 ปี (฿/ปี)": "{:,.0f}", "สุขภาพ+CI (฿/ปี)": "{:,.0f}"}),
                 hide_index=True, use_container_width=True)
    with st.expander("สมมติฐานของสูตร"):
        st.json({k: v for k, v in iu.ASSUMPTIONS.items()})

# ============================ กลุ่มลูกค้า ============================
with tab_seg:
    st.markdown("### กลุ่มลูกค้า (K-Means — Unsupervised)")
    cust = load_customers()
    st.success(f"คุณอยู่กลุ่ม: **{res['cluster_name']}**")
    st.write(res["cluster_tip"])
    prof = pd.DataFrame(bundle["cluster_profile"])
    show_cols = [c for c in ["cluster", "ชื่อกลุ่ม", "จำนวน", "อายุเฉลี่ย", "รายได้เฉลี่ย", "หนี้เฉลี่ย", "ผู้พึ่งพาเฉลี่ย", "งบเบี้ยรวมที่แนะนำเฉลี่ย"] if c in prof.columns]
    st.dataframe(prof[show_cols].style.format({"อายุเฉลี่ย": "{:.1f}", "รายได้เฉลี่ย": "{:,.0f}", "หนี้เฉลี่ย": "{:,.0f}",
                                               "ผู้พึ่งพาเฉลี่ย": "{:.1f}", "งบเบี้ยรวมที่แนะนำเฉลี่ย": "{:,.0f}"}),
                 hide_index=True, use_container_width=True)
    if cust is not None:
        plot = cust[["income", "debt", "cluster_name"]].rename(columns={"income": "รายได้ต่อปี", "debt": "หนี้สิน"}).copy()
        plot["ขนาด"] = 30
        me = pd.DataFrame({"รายได้ต่อปี": [income], "หนี้สิน": [debt], "cluster_name": ["★ คุณ"], "ขนาด": [250]})
        plot = pd.concat([plot, me], ignore_index=True)
        st.scatter_chart(plot, x="รายได้ต่อปี", y="หนี้สิน", color="cluster_name", size="ขนาด", height=420)
        st.caption("แต่ละจุดคือลูกค้าในชุดข้อมูล สีคือกลุ่ม ★ คือคุณ")

# ============================ คุณภาพโมเดล ============================
with tab_model:
    st.markdown("### ผลการทดสอบโมเดล (ชุด test ที่ไม่เคยใช้เทรน)")
    g_r, g_c = bundle["goals"]["reg"], bundle["goals"]["clf"]
    st.write(f"**เป้าที่ตั้งไว้ล่วงหน้า** — ทำนายตัวเลข: R² ≥ {g_r['r2']} และ MAPE ≤ {g_r['mape']:.0f}% · "
             f"ทำนายแผน: Accuracy ≥ {g_c['accuracy']} และ Macro-F1 ≥ {g_c['f1_macro']}")
    st.markdown("#### ทุน/งบเบี้ย (Regression)")
    rs = pd.DataFrame(bundle["reg_summary"])
    st.dataframe(rs.style.format({"R² Baseline": "{:.2f}", "R² สูตรล้วน": "{:.2f}", "R² CV": "{:.3f}", "R² Test": "{:.3f}",
                                  "MAPE% Test": "{:.1f}", "MAE Test (บาท)": "{:,.0f}"}), hide_index=True, use_container_width=True)
    cs = bundle["clf_summary"]
    st.markdown("#### แผนประกัน (Classification)")
    k1, k2, k3 = st.columns(3)
    k1.metric("โมเดลที่ชนะ", cs["best"])
    k2.metric("Accuracy (test)", f"{cs['test']['accuracy']:.1%}", f"Baseline {cs['baseline']['accuracy']:.1%}", delta_color="off")
    k3.metric("Macro-F1 (test)", f"{cs['test']['f1_macro']:.3f}", f"Baseline {cs['baseline']['f1_macro']:.3f}", delta_color="off")
    st.markdown("#### การจัดกลุ่ม")
    st.write(f"จำนวนกลุ่ม k = {bundle['cluster_k']} · Silhouette = {bundle['silhouette']:.2f} · ความเสถียรของกลุ่ม (ARI) = {bundle['cluster_ari']:.2f}")
    st.warning("ข้อมูลมีเพียงราว 295 ราย และชุด test มีประมาณ 59 ราย ค่าคะแนนจึงแกว่งได้มาก (ดู R² จาก CV ประกอบเสมอ) "
               "อีกทั้งค่าแนะนำในข้อมูลเกิดจากกติกาของผู้จัดทำชุดข้อมูล โมเดลจึงเรียนรู้ “กติกานั้น” ไม่ใช่ผลลัพธ์ที่พิสูจน์แล้วกับลูกค้าจริง")

# ============================ เกี่ยวกับ ============================
with tab_about:
    st.markdown(f"""
### วิธีทำงาน
1. **ทำความสะอาดข้อมูล** — รวมรูปแบบ เพศ/สถานภาพ, แปลงตัวเลขที่เป็นข้อความ, ตัด outlier, ลบแถวซ้ำ
2. **คำนวณเบี้ยตามอายุ (สูตร)** — Term / ตลอดชีพ / สุขภาพ+โรคร้ายแรง / อุบัติเหตุ / ออมเกษียณ จากอายุ เพศ โรค พฤติกรรม รายได้ หนี้ ผู้พึ่งพา
3. **ML** — ใช้ผลจากสูตรเป็นฟีเจอร์ แล้วเทรน Regression (ทุน + งบเบี้ย 5 ตัว) และ Classification (แผน) เทียบ Baseline, Cross-validation, Tuning
4. **Unsupervised** — K-Means จัดกลุ่มลูกค้าและให้คำแนะนำเบื้องต้นของแต่ละกลุ่ม

### ข้อจำกัด
- เบี้ยทั้งหมดเป็นการประมาณ ไม่ใช่ราคาของบริษัทประกันใด ๆ การรับประกันภัยจริงต้องผ่านการพิจารณาของบริษัท
- ไม่ใช่คำแนะนำทางการเงินหรือภาษี ควรปรึกษาตัวแทน/นักวางแผนการเงินที่มีใบอนุญาต
- scikit-learn ที่ใช้เทรน: `{bundle.get('sklearn_version', '?')}` · จำนวนข้อมูลที่ใช้: {bundle.get('n_train_rows', '?')} ราย
""")
