"""
insurance_utils.py
------------------
โค้ดส่วนกลางที่ใช้ร่วมกันระหว่าง Colab notebook (เทรนโมเดล) และ app.py (เว็บ Streamlit)
- ทำความสะอาดข้อมูล (clean_raw)
- สูตรคำนวณเบี้ยประกันคร่าว ๆ จากอายุ/เพศ/สุขภาพ/พฤติกรรม (rule-based)
- FeatureBuilder: ใส่ค่าที่หาย + สร้างฟีเจอร์ (รวมเบี้ยที่คำนวณได้) อยู่ "ใน pipeline"
  เพื่อไม่ให้ข้อมูลชุดทดสอบรั่วเข้าไปตอนเทรน (no data leakage)
- predict_customer: ฟังก์ชันเดียวที่ทั้ง notebook และเว็บเรียกใช้

** ตัวเลขเบี้ยทั้งหมดเป็นการประมาณเพื่อการศึกษา ไม่ใช่เบี้ยจริงของบริษัทประกันใดบริษัทหนึ่ง **
"""
import re
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# ---------------------------------------------------------------------------
# 1) ชื่อคอลัมน์ ไทย -> อังกฤษ (ใช้ชื่ออังกฤษตอนทำโมเดล)
# ---------------------------------------------------------------------------
TH_TO_EN = {
    "รหัสลูกค้า": "id",
    "อายุ": "age",
    "เพศ": "sex",
    "สถานภาพ": "marital",
    "จำนวนผู้พึ่งพา": "dep",
    "รายได้ต่อปี (บาท)": "income",
    "รายจ่ายต่อปี (บาท)": "expense",
    "ภาระหนี้สินคงเหลือ (บาท)": "debt",
    "สวัสดิการเดิมที่มีอยู่": "welfare",
    "ทุนประกันชีวิตเดิม (บาท)": "life_old",
    "วงเงินค่าห้องสุขภาพเดิม (บาท/วัน)": "room_old",
    "เบี้ยประกันที่จ่ายอยู่เดิมต่อปี (บาท)": "prem_old",
    "ประวัติโรคประจำตัว": "disease",
    "พฤติกรรมความเสี่ยง (บุหรี่/แอลกอฮอล์)": "risk",
    "ระดับโรงพยาบาลที่ต้องการ": "hosp",
    "อายุเป้าหมายเกษียณ (ปี)": "retire",
    "ฐานอัตราภาษีเงินได้ (%)": "tax",
    "ทุนประกันชีวิตที่แนะนำ (บาท)": "life_rec",
    "แผนประกันหลักที่แนะนำ": "plan",
    "งบเบี้ยประกันชีวิตแนะนำต่อปี (บาท)": "p_life",
    "งบเบี้ยประกันสุขภาพและโรคร้ายแรงแนะนำต่อปี (บาท)": "p_health",
    "งบเบี้ยประกันออมทรัพย์และบำนาญแนะนำต่อปี (บาท)": "p_save",
    "งบเบี้ยประกันอุบัติเหตุแนะนำต่อปี (บาท)": "p_acc",
    "งบประมาณเบี้ยประกันภัยรวมแนะนำต่อปี (บาท)": "p_total",
}
EN_TO_TH = {v: k for k, v in TH_TO_EN.items()}

NUMERIC_RAW = ["age", "dep", "income", "expense", "debt", "life_old", "room_old",
               "prem_old", "retire", "tax", "life_rec", "p_life", "p_health",
               "p_save", "p_acc", "p_total"]
CAT_RAW = ["sex", "marital", "welfare", "disease", "risk", "hosp"]

# ค่ามาตรฐานของแต่ละหมวด (map ค่าที่เขียนไม่เหมือนกันให้เป็นค่าเดียว)
SEX_MAP = {"ชาย": "ชาย", "ช.": "ชาย", "male": "ชาย", "m": "ชาย",
           "หญิง": "หญิง", "ญ.": "หญิง", "female": "หญิง", "f": "หญิง"}
MARITAL_MAP = {"โสด": "โสด", "single": "โสด",
               "สมรส": "สมรส", "แต่งงานแล้ว": "สมรส", "married": "สมรส",
               "หย่าร้าง": "หย่าร้าง", "หม้าย": "หม้าย"}

# ช่วงค่าที่ "เป็นไปได้" ถ้าเกินช่วงนี้ถือเป็น outlier -> ตั้งเป็น NaN
VALID_RANGE = {
    "age": (18, 80),
    "dep": (0, 10),
    "income": (10_000, 50_000_000),
    "expense": (0, 50_000_000),
    "debt": (0, 50_000_000),
}

# ตัวแปรเป้าหมาย (สิ่งที่โมเดลต้องทำนาย)
REG_TARGETS = {
    "life_rec": "ทุนประกันชีวิตที่แนะนำ (บาท)",
    "p_life": "งบเบี้ยประกันชีวิต (บาท/ปี)",
    "p_health": "งบเบี้ยสุขภาพ+โรคร้ายแรง (บาท/ปี)",
    "p_save": "งบเบี้ยออมทรัพย์/บำนาญ (บาท/ปี)",
    "p_acc": "งบเบี้ยอุบัติเหตุ (บาท/ปี)",
    "p_total": "งบเบี้ยรวม (บาท/ปี)",
}
CLF_TARGET = "plan"
LEAKY_COLS = list(REG_TARGETS) + [CLF_TARGET]   # คอลัมน์ "คำตอบ" ห้ามใช้เป็น input เด็ดขาด

# ---------------------------------------------------------------------------
# 2) ทำความสะอาดข้อมูล (กฎตายตัว ไม่ใช้สถิติจากข้อมูล -> ไม่มี leakage)
# ---------------------------------------------------------------------------
_UNIT = {"ล้าน": 1e6, "m": 1e6, "พัน": 1e3, "k": 1e3}


def parse_number(v):
    """'1,200,000' / '550000 บาท' / '320k' / '1.2 ล้านบาท' / '2 คน' / '34 ปี' -> float, อ่านไม่ได้ -> NaN"""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    s = str(v).strip().lower().replace(",", "").replace(" ", "").replace("฿", "")
    if s in ("", "-", "—", "nan", "none", "null"):
        return np.nan
    m = re.fullmatch(r"([+-]?(?:\d+(?:\.\d*)?|\.\d+))(ล้าน|พัน|k|m)?(?:บาท(?:/ปี|ต่อปี)?|baht|thb|ปี|คน)?", s)
    if not m:
        return np.nan
    return float(m.group(1)) * _UNIT.get(m.group(2), 1.0)


def clean_raw(raw: pd.DataFrame):
    """รับตารางดิบ (ชื่อคอลัมน์ไทย) -> (ตารางสะอาดชื่ออังกฤษ, log ของสิ่งที่แก้)"""
    log = {"แถวตั้งต้น": len(raw)}
    df = raw.rename(columns=TH_TO_EN).copy()
    missing_cols = set(TH_TO_EN.values()) - set(df.columns)
    if missing_cols:
        raise ValueError(f"ไม่พบคอลัมน์: {missing_cols}")

    # รหัสลูกค้า: 'cust_089' -> 'CUST-089'
    before_id = df["id"].copy()
    df["id"] = df["id"].astype(str).str.strip().str.upper().str.replace("_", "-", regex=False)
    log["แก้รูปแบบรหัสลูกค้า"] = int((before_id != df["id"]).sum())

    # หมวดหมู่: ตัดช่องว่าง + รวมคำที่เขียนต่างกัน
    for col, mp in (("sex", SEX_MAP), ("marital", MARITAL_MAP)):
        key = df[col].astype(str).str.strip().str.lower()
        new = key.map(mp)
        log[f"{col}: ค่าที่ไม่รู้จัก"] = int(new.isna().sum())
        log[f"{col}: แก้รูปแบบ"] = int(((df[col] != new) & new.notna()).sum())
        df[col] = new
    for col in ("welfare", "disease", "risk", "hosp"):
        df[col] = df[col].astype(str).str.strip()

    # ตัวเลข: ตัดคอมม่า/หน่วย/ข้อความ
    n_text = 0
    for col in NUMERIC_RAW:
        raw_col = df[col]
        parsed = raw_col.map(parse_number)
        n_text += int((raw_col.notna() & parsed.notna() &
                       ~raw_col.astype(str).str.replace(",", "").str.fullmatch(r"-?\d+(\.\d+)?")).sum())
        df[col] = parsed
    log["แปลงข้อความตัวเลข (เช่น '1.2 ล้านบาท', '320k')"] = n_text

    # outlier -> NaN (ไปเติมใน pipeline ทีหลัง)
    n_out = {}
    for col, (lo, hi) in VALID_RANGE.items():
        bad = df[col].notna() & ((df[col] < lo) | (df[col] > hi))
        n_out[col] = int(bad.sum())
        df.loc[bad, col] = np.nan
    log["outlier ที่ตั้งเป็น NaN"] = n_out

    # ตัดแถวซ้ำตามรหัสลูกค้า (เก็บแถวแรก)
    n_dup = int(df.duplicated(subset="id").sum())
    df = df.drop_duplicates(subset="id", keep="first").reset_index(drop=True)
    log["ลบแถวซ้ำ (รหัสซ้ำ)"] = n_dup

    # ตรวจความสอดคล้อง: เบี้ยรวม = ผลรวมของ 4 ประเภท
    parts = df[["p_life", "p_health", "p_save", "p_acc"]].sum(axis=1)
    log["แถวที่เบี้ยรวม != ผลรวม 4 ประเภท"] = int(((parts - df["p_total"]).abs() > 1).sum())
    log["NaN ที่เหลือ (จะเติมใน pipeline)"] = {c: int(v) for c, v in df[NUMERIC_RAW].isna().sum().items() if v}
    log["แถวสุดท้าย"] = len(df)
    return df, log


# ---------------------------------------------------------------------------
# 3) สูตรคำนวณเบี้ยประกันคร่าว ๆ (rule-based) -- ปรับสมมติฐานได้ที่ ASSUMPTIONS
# ---------------------------------------------------------------------------
ASSUMPTIONS = {
    "mort_base": 0.0004,        # อัตรามรณะที่อายุ 25 (Gompertz) = 0.4 ต่อพัน
    "mort_growth": 0.095,       # อัตราเพิ่มต่อปีอายุ (~ x2 ทุก 7 ปี)
    "term_loading": 1.4,        # ค่าใช้จ่าย/กำไร ของบริษัท
    "whole_rate_age20": 14.0,   # ตลอดชีพ ชำระ 20 ปี: เบี้ยต่อทุน 1,000 บาท ที่อายุ 20
    "whole_rate_per_year": 0.9, # เพิ่มขึ้นปีละ (ต่อทุน 1,000)
    "health_base_age25": 12000,  # เบี้ยสุขภาพพื้นฐาน (บาท/ปี) ที่อายุ 25 ห้องเอกชนทั่วไป = x1
    "health_growth": 0.035,     # เบี้ยสุขภาพเพิ่มต่อปีอายุ
    "ci_rate_age30": 2.5,       # โรคร้ายแรง: เบี้ยต่อทุน 1,000 บาท ที่อายุ 30
    "ci_growth": 0.07,
    "ci_sum_years_income": 2.0, # ทุนโรคร้ายแรง = 2 เท่าของรายได้ต่อปี (ขั้นต่ำ 0.5 ล้าน สูงสุด 3 ล้าน)
    "acc_base": 1500, "acc_income_rate": 0.004, "acc_min": 1800, "acc_max": 10000,
    "retire_spend_ratio": 0.70, # หลังเกษียณใช้ 70% ของรายจ่ายปัจจุบัน
    "retire_years": 20,         # ใช้เงินหลังเกษียณ 20 ปี
    "insurance_fund_share": 0.12,  # ส่วนที่อยากให้มาจากประกันออมทรัพย์/บำนาญ
    "save_return": 0.025,       # ผลตอบแทนเฉลี่ยต่อปีของเงินออม
    "save_cap_income": 0.15,    # เบี้ยออมไม่เกิน 15% ของรายได้
    "min_life_sum": 300_000,
}
HOSP_MULT = {"โรงพยาบาลรัฐบาล": 0.6, "โรงพยาบาลเอกชนทั่วไป": 1.3, "โรงพยาบาลเอกชนชั้นนำ": 2.2}
DISEASE_LIFE_MULT = {"ไม่มี": 1.0, "ภูมิแพ้/ไมเกรน": 1.05, "ความดัน/ไขมัน": 1.25,
                     "เบาหวาน/ไทรอยด์": 1.4, "โรคหัวใจ/ระบบทางเดินหายใจ": 1.7}
DISEASE_HEALTH_MULT = {"ไม่มี": 1.0, "ภูมิแพ้/ไมเกรน": 1.1, "ความดัน/ไขมัน": 1.35,
                       "เบาหวาน/ไทรอยด์": 1.5, "โรคหัวใจ/ระบบทางเดินหายใจ": 1.8}
RISK_MULT = {"ไม่สูบ/ไม่ดื่ม": 1.0, "ดื่มสังสรรค์": 1.15, "สูบบุหรี่": 1.6, "สูบและดื่ม": 1.8}

# ลดหย่อนภาษีเบี้ยประกัน (ปีภาษี 2568-2569) ตามที่ธนาคารกสิกรไทย/กรุงศรี/KTC สรุปไว้
TAX_RULES = {
    "life_max": 100_000,            # ประกันชีวิตทั่วไป/สะสมทรัพย์ (คุ้มครอง >= 10 ปี) รวมสุขภาพตนเองไม่เกิน 100,000
    "health_max": 25_000,           # สุขภาพตนเอง
    "parents_health_max": 15_000,   # สุขภาพบิดามารดา
    "pension_pct": 0.15,            # ประกันบำนาญ ไม่เกิน 15% ของเงินได้
    "pension_max": 200_000,         #   และไม่เกิน 200,000
    "retire_group_max": 500_000,    # รวมกับ กบข./PVD/RMF/กอช. ไม่เกิน 500,000
}


def _arr(x):
    return np.asarray(x, dtype=float)


def est_mortality(age):
    a = ASSUMPTIONS
    return np.clip(a["mort_base"] * np.exp(a["mort_growth"] * (_arr(age) - 25)), 0, 0.5)


def est_term_premium(age, sex, risk, disease, sum_assured):
    """เบี้ยประกันชีวิตแบบชั่วระยะเวลา (Term) = ทุน x อัตรามรณะ x loading x ตัวคูณความเสี่ยง"""
    sex_m = np.where(pd.Series(sex).astype(str).to_numpy() == "หญิง", 0.75, 1.0)
    r = pd.Series(risk).map(RISK_MULT).fillna(1.0).to_numpy()
    d = pd.Series(disease).map(DISEASE_LIFE_MULT).fillna(1.0).to_numpy()
    return _arr(sum_assured) * est_mortality(age) * ASSUMPTIONS["term_loading"] * sex_m * r * d


def est_whole_life_premium(age, sex, risk, disease, sum_assured):
    """เบี้ยประกันตลอดชีพ ชำระ 20 ปี (มีส่วนออมแฝง) -- ใช้ตารางอัตราต่อทุน 1,000 บาทแบบประมาณ"""
    a = ASSUMPTIONS
    rate = a["whole_rate_age20"] + a["whole_rate_per_year"] * (_arr(age) - 20)
    rate = np.clip(rate, 8, None)
    sex_m = np.where(pd.Series(sex).astype(str).to_numpy() == "หญิง", 0.85, 1.0)
    r = pd.Series(risk).map(RISK_MULT).fillna(1.0).to_numpy()
    d = pd.Series(disease).map(DISEASE_LIFE_MULT).fillna(1.0).to_numpy()
    return _arr(sum_assured) / 1000.0 * rate * sex_m * (1 + (r - 1) * 0.5) * (1 + (d - 1) * 0.5)


def est_health_premium(age, sex, hosp, disease, risk, income):
    """เบี้ยสุขภาพ (ค่ารักษา) + โรคร้ายแรง (CI)"""
    a = ASSUMPTIONS
    base = a["health_base_age25"] * np.exp(a["health_growth"] * (_arr(age) - 25))
    h = pd.Series(hosp).map(HOSP_MULT).fillna(1.3).to_numpy()
    d = pd.Series(disease).map(DISEASE_HEALTH_MULT).fillna(1.0).to_numpy()
    r = pd.Series(risk).map(RISK_MULT).fillna(1.0).to_numpy()
    sex_m = np.where(pd.Series(sex).astype(str).to_numpy() == "หญิง", 1.08, 1.0)
    medical = base * h * d * (1 + (r - 1) * 0.3) * sex_m
    ci_sum = np.clip(_arr(income) * a["ci_sum_years_income"], 500_000, 3_000_000)
    ci_rate = a["ci_rate_age30"] * np.exp(a["ci_growth"] * (_arr(age) - 30))
    ci = ci_sum / 1000.0 * ci_rate * d * r * sex_m
    return medical + ci


def est_accident_premium(income):
    a = ASSUMPTIONS
    return np.clip(a["acc_base"] + a["acc_income_rate"] * _arr(income), a["acc_min"], a["acc_max"])


def est_saving_premium(age, retire, expense, income):
    """เบี้ยออมต่อปี ที่ต้องเก็บเพื่อให้ได้เงินก้อนส่วนที่มาจากประกัน ณ วันเกษียณ (Future value of annuity)"""
    a = ASSUMPTIONS
    years = np.clip(_arr(retire) - _arr(age), 1, None)
    fund = _arr(expense) * a["retire_spend_ratio"] * a["retire_years"] * a["insurance_fund_share"]
    r = a["save_return"]
    fv_factor = ((1 + r) ** years - 1) / r
    prem = fund / fv_factor
    return np.minimum(prem, a["save_cap_income"] * _arr(income))


def est_life_need(debt, dep, expense, income, marital, life_old):
    """ทุนประกันชีวิตที่ควรมี แบบ DIME ย่อ: หนี้ + (ค่าใช้จ่ายผู้พึ่งพา x 3 ปี) + (รายได้ x 0.5-1.5 ปี) - ทุนเดิม"""
    a = ASSUMPTIONS
    has_family = (_arr(dep) > 0) | pd.Series(marital).isin(["สมรส", "หม้าย", "หย่าร้าง"]).to_numpy()
    income_years = np.where(has_family, 1.5, 0.5)
    need = _arr(debt) + _arr(dep) * _arr(expense) * 3 + _arr(income) * income_years
    gap = np.maximum(need - _arr(life_old), a["min_life_sum"])
    return need, gap


def tax_deduction(life_prem, health_prem, pension_prem, income, tax_rate_pct, parents_health=0.0):
    """คำนวณค่าลดหย่อนภาษีจากเบี้ยประกัน และภาษีที่ประหยัดได้ (ประมาณ ที่อัตราภาษีขั้นสูงสุดของบุคคลนั้น)"""
    t = TAX_RULES
    health_ded = min(health_prem, t["health_max"])
    life_ded = min(life_prem, t["life_max"] - health_ded)
    life_ded = max(life_ded, 0.0)
    parents_ded = min(parents_health, t["parents_health_max"])
    pension_ded = min(pension_prem, t["pension_pct"] * income, t["pension_max"], t["retire_group_max"])
    total = life_ded + health_ded + parents_ded + pension_ded
    return {
        "ลดหย่อนประกันชีวิต/สะสมทรัพย์": life_ded,
        "ลดหย่อนประกันสุขภาพตนเอง": health_ded,
        "ลดหย่อนประกันสุขภาพพ่อแม่": parents_ded,
        "ลดหย่อนประกันบำนาญ": pension_ded,
        "รวมลดหย่อน": total,
        "ภาษีที่ประหยัดได้ (โดยประมาณ)": total * tax_rate_pct / 100.0,
    }


# ---------------------------------------------------------------------------
# 4) FeatureBuilder: เติมค่าที่หาย + สร้างฟีเจอร์ (ทำใน pipeline, เรียนรู้จาก train เท่านั้น)
# ---------------------------------------------------------------------------
BASE_NUM = ["age", "dep", "income", "expense", "debt", "life_old", "room_old", "prem_old", "retire", "tax"]
BASE_CAT = ["sex", "marital", "welfare", "disease", "risk", "hosp"]
INPUT_COLS = BASE_NUM + BASE_CAT

ENGINEERED = ["yrs_to_retire", "log_income", "savings_rate", "debt_to_income",
              "life_old_to_income", "prem_old_to_income",
              "est_need_life", "est_gap_life", "est_term_prem", "est_whole_prem",
              "est_health_prem", "est_acc_prem", "est_save_prem", "est_total_prem",
              "est_total_to_income", "est_tax_saving"]
FEATURE_NUM = BASE_NUM + ENGINEERED
FEATURE_CAT = BASE_CAT

# ฟีเจอร์ rule-based ที่ใช้เป็น "baseline แบบสูตร" เทียบกับ ML (ไม่ผ่านการเทรน)
RULE_BASELINE_COL = {"life_rec": "est_gap_life", "p_life": "est_whole_prem",
                     "p_health": "est_health_prem", "p_save": "est_save_prem",
                     "p_acc": "est_acc_prem", "p_total": "est_total_prem"}


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """1) เติมรายได้ที่หายจาก 'ฐานภาษี' (รายได้กลางของแต่ละฐานภาษีใน train)
       2) เติมตัวเลขอื่นที่หายด้วย median ของ train
       3) สร้างฟีเจอร์อัตราส่วน + เบี้ยที่คำนวณจากสูตร (est_*)"""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.medians_ = {c: float(X[c].median()) for c in BASE_NUM}
        self.income_by_tax_ = X.groupby("tax")["income"].median().dropna().to_dict()
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        for c in BASE_NUM:
            X[c] = pd.to_numeric(X[c], errors="coerce")
        miss = X["income"].isna()
        if miss.any():
            X.loc[miss, "income"] = X.loc[miss, "tax"].map(self.income_by_tax_)
        for c in BASE_NUM:
            X[c] = X[c].fillna(self.medians_[c])

        X["yrs_to_retire"] = np.clip(X["retire"] - X["age"], 1, None)
        X["log_income"] = np.log1p(X["income"])
        X["savings_rate"] = np.clip((X["income"] - X["expense"]) / X["income"], -1, 1)
        X["debt_to_income"] = X["debt"] / X["income"]
        X["life_old_to_income"] = X["life_old"] / X["income"]
        X["prem_old_to_income"] = X["prem_old"] / X["income"]

        need, gap = est_life_need(X["debt"], X["dep"], X["expense"], X["income"], X["marital"], X["life_old"])
        X["est_need_life"], X["est_gap_life"] = need, gap
        X["est_term_prem"] = est_term_premium(X["age"], X["sex"], X["risk"], X["disease"], gap)
        X["est_whole_prem"] = est_whole_life_premium(X["age"], X["sex"], X["risk"], X["disease"], gap)
        X["est_health_prem"] = est_health_premium(X["age"], X["sex"], X["hosp"], X["disease"], X["risk"], X["income"])
        X["est_acc_prem"] = est_accident_premium(X["income"])
        X["est_save_prem"] = est_saving_premium(X["age"], X["retire"], X["expense"], X["income"])
        X["est_total_prem"] = (X["est_whole_prem"] + X["est_health_prem"]
                               + X["est_acc_prem"] + X["est_save_prem"])
        X["est_total_to_income"] = X["est_total_prem"] / X["income"]
        tax_saving = []
        for w, h, s, inc, t in zip(X["est_whole_prem"], X["est_health_prem"], X["est_save_prem"], X["income"], X["tax"]):
            tax_saving.append(tax_deduction(w, h, s, inc, t)["ภาษีที่ประหยัดได้ (โดยประมาณ)"])
        X["est_tax_saving"] = tax_saving
        return X[FEATURE_NUM + FEATURE_CAT]

    def get_feature_names_out(self, input_features=None):
        return np.array(FEATURE_NUM + FEATURE_CAT)


class ColumnPicker(BaseEstimator, TransformerMixin):
    """เลือกคอลัมน์จาก DataFrame (ใช้ใน pipeline จัดกลุ่ม)"""

    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X[list(self.columns)].to_numpy(dtype=float)


CLUSTER_FEATURES = ["age", "log_income", "debt_to_income", "dep"]
CLUSTER_LABELS = {
    "age": ("อายุมาก", "อายุน้อย"),
    "log_income": ("รายได้สูง", "รายได้น้อย"),
    "savings_rate": ("เหลือเก็บสูง", "เหลือเก็บต่ำ"),
    "debt_to_income": ("หนี้สูง", "หนี้น้อย"),
    "dep": ("ผู้พึ่งพาเยอะ", "ผู้พึ่งพาน้อย"),
    "life_old_to_income": ("มีทุนคุ้มครองเดิมมาก", "ทุนคุ้มครองเดิมน้อย"),
}


def name_clusters(centers_z: pd.DataFrame, z_cut=0.45, top_n=3):
    """ตั้งชื่อกลุ่มอัตโนมัติจาก z-score ของค่าเฉลี่ยกลุ่ม + เขียนคำแนะนำจากลักษณะเด่น"""
    names, tips, seen = {}, {}, {}
    for cid, row in centers_z.iterrows():
        strong = row[row.abs() >= z_cut].abs().sort_values(ascending=False).index[:top_n]
        tags = [CLUSTER_LABELS[f][0 if row[f] > 0 else 1] for f in strong]
        name = " · ".join(tags) if tags else "กลุ่มค่ากลาง"
        seen[name] = seen.get(name, 0) + 1
        names[cid] = name if seen[name] == 1 else f"{name} ({seen[name]})"

        z = {**{k: 0.0 for k in CLUSTER_LABELS}, **row.to_dict()}
        if z["debt_to_income"] >= z_cut:
            tip = "มีภาระหนี้สูง: เน้นประกันชีวิตคุ้มครองหนี้ (ทุนไม่น้อยกว่าหนี้คงเหลือ) และกันเงินสำรองฉุกเฉิน 6 เดือน"
        elif z["dep"] >= z_cut:
            tip = "มีผู้พึ่งพาเยอะ: ตั้งทุนประกันชีวิตให้ครอบคลุมค่าใช้จ่ายครอบครัว 5-10 ปี และเพิ่มประกันสุขภาพ/โรคร้ายแรง"
        elif z["savings_rate"] <= -z_cut:
            tip = "เหลือเก็บน้อย: เริ่มจากประกันสุขภาพ+อุบัติเหตุเบี้ยไม่สูง แล้วค่อยเพิ่มออมทรัพย์เมื่อรายได้ดีขึ้น"
        elif z["log_income"] >= z_cut and z["life_old_to_income"] <= -z_cut:
            tip = "รายได้สูงแต่ทุนคุ้มครองเดิมน้อย: เพิ่มประกันชีวิตและโรคร้ายแรง พร้อมใช้สิทธิลดหย่อนภาษีให้เต็ม"
        elif z["log_income"] >= z_cut:
            tip = "รายได้สูง: วางแผนลดหย่อนภาษีด้วยประกันบำนาญ/ออมทรัพย์ (ลดหย่อนบำนาญได้สูงสุด 200,000 บาท)"
        elif z["age"] >= z_cut:
            tip = "ใกล้เกษียณ: เน้นประกันสุขภาพและบำนาญ เพราะเบี้ยสุขภาพเพิ่มเร็วตามอายุ ควรทำก่อนอายุ/โรคประจำตัวเพิ่ม"
        elif z["age"] <= -z_cut:
            tip = "อายุน้อย: ล็อกเบี้ยถูกตั้งแต่เนิ่น ๆ เริ่มด้วยสุขภาพ+อุบัติเหตุ และออมระยะยาวสม่ำเสมอ"
        else:
            tip = "โปรไฟล์สมดุล: ใช้แผนคุ้มครองรอบด้าน แล้วปรับทุนตามหนี้/ผู้พึ่งพา และตั้งออมอัตโนมัติ 10-15% ของรายได้"
        tips[cid] = tip
    return names, tips


# ---------------------------------------------------------------------------
# 5) ทำนายลูกค้า 1 คน (ใช้ทั้งใน notebook และ app.py)
# ---------------------------------------------------------------------------
def make_input_frame(inputs: dict) -> pd.DataFrame:
    """inputs: dict ที่มีคีย์ตาม INPUT_COLS -> DataFrame 1 แถว"""
    row = {c: inputs.get(c, np.nan) for c in INPUT_COLS}
    return pd.DataFrame([row])


def rule_based_estimates(inputs: dict) -> dict:
    """เบี้ยแบบสูตร (ไม่ใช้ ML) ของลูกค้า 1 คน"""
    df = make_input_frame(inputs)
    fb = FeatureBuilder().fit(df.assign(income=df["income"].fillna(1.0)))
    f = fb.transform(df)
    r = f.iloc[0]
    return {c: float(r[c]) for c in ["est_need_life", "est_gap_life", "est_term_prem", "est_whole_prem",
                                     "est_health_prem", "est_acc_prem", "est_save_prem", "est_total_prem",
                                     "est_tax_saving"]}


def predict_customer(bundle: dict, inputs: dict) -> dict:
    X = make_input_frame(inputs)
    out = {"inputs": inputs}
    reg = {t: float(bundle["regressors"][t].predict(X)[0]) for t in REG_TARGETS}
    out["reg"] = reg
    out["budget_parts_sum"] = reg["p_life"] + reg["p_health"] + reg["p_save"] + reg["p_acc"]

    clf = bundle["classifier"]
    proba = clf.predict_proba(X)[0]
    out["plan"] = clf.classes_[int(np.argmax(proba))]
    out["plan_proba"] = dict(zip(clf.classes_, map(float, proba)))

    km = bundle["cluster_model"]
    cid = int(km.predict(X)[0])
    out["cluster_id"] = cid
    out["cluster_name"] = bundle["cluster_names"][cid]
    out["cluster_tip"] = bundle["cluster_tips"][cid]

    inc = inputs.get("income")
    inc = float(inc) if inc is not None and not pd.isna(inc) else float(bundle["fallback_income"])
    out["tax"] = tax_deduction(reg["p_life"], reg["p_health"], reg["p_save"], inc, float(inputs.get("tax", 0)))
    out["rule"] = rule_based_estimates(inputs)
    return out
