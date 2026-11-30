# 🛡️ Insurance Advisor

เว็บต้นแบบแนะนำ **แผนประกัน · ทุนประกันชีวิต · งบเบี้ยรายปี · ลดหย่อนภาษี** และจัดกลุ่มลูกค้า
โดยใช้ Machine Learning + สูตรคำนวณเบี้ยตามอายุ (ข้อมูลลูกค้า 295 ราย)

> ⚠️ เพื่อการศึกษาเท่านั้น เบี้ยทั้งหมดเป็นการประมาณ ไม่ใช่ใบเสนอราคาหรือคำแนะนำทางการเงิน/ภาษี

## โครงสร้างไฟล์
| ไฟล์ | หน้าที่ |
|---|---|
| `Insurance_ML_Pipeline.ipynb` | Colab: ทำความสะอาด → สูตรเบี้ย → split/baseline/เทียบโมเดล/CV/tuning → เทียบเป้า → จัดกลุ่ม → บันทึกโมเดล |
| `insurance_utils.py` | โค้ดกลาง (cleaning, สูตรเบี้ย, FeatureBuilder, predict_customer) — **notebook สร้างไฟล์นี้ให้ และต้องอยู่คู่ `app.py`** |
| `app.py` | เว็บ Streamlit |
| `insurance_models.joblib` | โมเดลที่เทรนแล้ว (regression ×6, classifier, K-Means) |
| `customers_with_clusters.csv` | ลูกค้าพร้อมกลุ่ม (ใช้วาดกราฟในเว็บ) |
| `requirements.txt` | แพ็กเกจ — เวอร์ชัน scikit-learn/pandas/numpy ต้องตรงกับตอนเทรน |
| `Raw_Dataset_300_Records.csv` | ข้อมูลดิบ |

## รันในเครื่อง
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ขึ้นเว็บ (ฟรี)
GitHub Pages รัน Python ไม่ได้ ให้เก็บโค้ดบน GitHub แล้วใช้ Streamlit Community Cloud ดึงไปรัน
1. สร้าง repo บน GitHub แล้ว push ไฟล์ทั้งหมดในตารางด้านบน
2. เข้า https://share.streamlit.io → **New app** → เลือก repo/branch → Main file path = `app.py` → **Deploy**
3. เทรนใหม่เมื่อไร: รัน notebook → ดาวน์โหลด `insurance_models.joblib`, `insurance_utils.py`, `customers_with_clusters.csv` มาทับใน repo
   และแก้เลขเวอร์ชันใน `requirements.txt` ตามที่ notebook พิมพ์ตอนท้าย

## ปรับแต่ง
- สมมติฐานสูตรเบี้ย: `ASSUMPTIONS`, `HOSP_MULT`, `DISEASE_*_MULT`, `RISK_MULT` ใน `insurance_utils.py`
- เกณฑ์ลดหย่อนภาษี: `TAX_RULES` (ปีภาษี 2568–2569: ชีวิต ≤100,000 รวมสุขภาพ ≤25,000, พ่อแม่ ≤15,000, บำนาญ ≤15% และ ≤200,000, รวมกลุ่มเกษียณ ≤500,000)
- เป้าคุณภาพโมเดล: `GOAL_REG`, `GOAL_CLF` ใน notebook
