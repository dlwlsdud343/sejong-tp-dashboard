import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import shap
import matplotlib.pyplot as plt
import koreanize_matplotlib

st.set_page_config(page_title="세종TP 선제적 기업 지원 분석 프로그램", layout="wide")

st.title("🏢 세종테크노파크 선제적 기업 지원 분석 프로그램")
st.caption("기업 데이터를 업로드하고 분석 지표(재무/비재무)를 자유롭게 선택해 위험도 예측 및 지원사업을 매칭합니다.")

# ---------------------------------------------------------
# 1. 사이드바: 데이터 업로드 & 기본 설정
# ---------------------------------------------------------
st.sidebar.header("1️⃣ 데이터 업로드")
uploaded_file = st.sidebar.file_uploader(
    "기업 데이터 파일 업로드 (CSV)",
    type=["csv"],
    help="업로드하지 않으면 기본 샘플 파일(sejong_tp_companies.csv)을 사용합니다."
)

@st.cache_data
def load_data(file):
    if file is not None:
        return pd.read_csv(file)
    return pd.read_csv("sejong_tp_companies.csv")

try:
    df_raw = load_data(uploaded_file)
except Exception as e:
    st.error(f"데이터를 불러오는 중 오류가 발생했습니다: {e}")
    st.stop()

# 기본 후보 변수 목록 (실제 파일에 존재하는 컬럼만 자동 필터링)
ALL_CANDIDATE_FEATURES = {
    "sales_growth_yoy": "매출액 증감률(YoY)",
    "op_margin": "영업이익률",
    "cost_ratio": "매출원가율",
    "debt_ratio": "부채비율",
    "current_ratio": "유동비율",
    "sales_per_emp": "1인당 매출액",
    "emp_growth_6m": "4대보험 가입자 증감률(6개월)",
    "rd_ratio": "R&D 투자 비율",
    "patent_count": "보유 특허 건수",
    "export_ratio": "수출 비중",
    "top1_client_ratio": "상위 1개 거래처 편중도",
    "bsi_index": "업종 경기실사지수(BSI)"
}

available_features = [col for col in ALL_CANDIDATE_FEATURES.keys() if col in df_raw.columns]

if "target_risk" not in df_raw.columns:
    st.error("데이터에 학습용 정답 컬럼(`target_risk`)이 포함되어 있어야 합니다.")
    st.stop()

st.sidebar.divider()
st.sidebar.header("2️⃣ 분석 지표 선택 (ON/OFF)")
selected_features = st.sidebar.multiselect(
    "모델에 포함할 재무/비재무 지표를 선택하세요",
    options=available_features,
    default=available_features,
    format_func=lambda x: f"{ALL_CANDIDATE_FEATURES[x]} ({x})"
)

if len(selected_features) == 0:
    st.warning("왼쪽 사이드바에서 분석할 지표를 최소 1개 이상 선택해 주세요.")
    st.stop()

# ---------------------------------------------------------
# 2. 모델 학습 & SHAP 계산
# ---------------------------------------------------------
df = df_raw.copy()
X = df[selected_features].fillna(df[selected_features].median())
y = df["target_risk"]

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

df["risk_prob"] = model.predict_proba(X)[:, 1] * 100
df["risk_grade"] = df["risk_prob"].apply(
    lambda p: "선제 대응 필요" if p >= 70 else ("관심" if p >= 40 else "정상")
)

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)

# 3차원/리스트 형태 호환 처리
if isinstance(shap_values, list):
    risk_shap = shap_values[1]
elif hasattr(shap_values, "ndim") and shap_values.ndim == 3:
    risk_shap = shap_values[:, :, 1]
else:
    risk_shap = shap_values

base_val = (
    explainer.expected_value[1]
    if isinstance(explainer.expected_value, (list, np.ndarray)) and len(explainer.expected_value) > 1
    else explainer.expected_value
)

# 원인 유형 및 지원사업 매핑 테이블
FEATURE_TO_CAUSE = {
    "rd_ratio": "기술·품질 정체형",
    "patent_count": "기술·품질 정체형",
    "cost_ratio": "생산성·원가 저하형",
    "sales_per_emp": "생산성·원가 저하형",
    "export_ratio": "판로·수출 부족형",
    "top1_client_ratio": "판로·수출 부족형",
    "debt_ratio": "자금·고정비 부담형",
    "current_ratio": "자금·고정비 부담형",
    "emp_growth_6m": "자금·고정비 부담형",
    "sales_growth_yoy": "판로·수출 부족형",
    "op_margin": "생산성·원가 저하형",
    "bsi_index": "자금·고정비 부담형"
}

SUPPORT_PROGRAMS = {
    "기술·품질 정체형": [
        {"name": "기술닥터제", "type": "tech", "resident_only": False},
        {"name": "SW품질 테스팅 및 컨설팅", "type": "tech", "resident_only": False},
    ],
    "생산성·원가 저하형": [
        {"name": "스마트공장 구축지원사업", "type": "mfg", "resident_only": False},
        {"name": "스마트 제조혁신 지원사업", "type": "mfg", "resident_only": False},
    ],
    "판로·수출 부족형": [
        {"name": "세종지역 성장사다리(수출초보)", "type": "export", "resident_only": False},
        {"name": "해외전시·박람회 참가 지원", "type": "export", "resident_only": False},
    ],
    "자금·고정비 부담형": [
        {"name": "입주기업 임차료 지원사업", "type": "fund", "resident_only": True},
        {"name": "비즈니스 고도화 지원", "type": "fund", "resident_only": False},
    ]
}

def get_recommendation(idx):
    row = df.iloc[idx]
    if row["risk_grade"] == "정상":
        return "정상 (유지)", "-", "성장형(선도·스타기업) 트랙 안내"

    contrib = pd.Series(risk_shap[idx], index=selected_features)
    top_feats = contrib[contrib > 0].sort_values(ascending=False).head(2).index.tolist()
    primary_cause = FEATURE_TO_CAUSE.get(top_feats[0], "자금·고정비 부담형") if top_feats else "자금·고정비 부담형"

    rec_list = []
    for prog in SUPPORT_PROGRAMS[primary_cause]:
        if prog["resident_only"] and row.get("is_resident", 0) == 0:
            continue
        if row.get("last_support_type", "None") == prog["type"]:
            rec_list.append(f"{prog['name']}(후순위:중복이력)")
        else:
            rec_list.append(prog["name"])

    return primary_cause, ", ".join(top_feats), " / ".join(rec_list)

# 전체 기업 추천 결과 컬럼 생성
causes, top_factors, recs = [], [], []
for i in range(len(df)):
    c, f, r = get_recommendation(i)
    causes.append(c)
    top_factors.append(f)
    recs.append(r)

df["주요원인유형"] = causes
df["핵심위험지표"] = top_factors
df["추천지원사업"] = recs

# ---------------------------------------------------------
# 3. 상단 요약 카드 & 탭 구성
# ---------------------------------------------------------
col1, col2, col3, col4 = st.columns(4)
col1.metric("전체 분석 기업", f"{len(df)} 개사")
col2.metric("선제 대응 필요 (70%↑)", f"{(df['risk_grade'] == '선제 대응 필요').sum()} 개사")
col3.metric("관심 기업 (40~69%)", f"{(df['risk_grade'] == '관심').sum()} 개사")
col4.metric("선택된 분석 지표", f"{len(selected_features)} 개")

tab1, tab2 = st.tabs(["📊 개별 기업 정밀 진단", "📋 전체 분석 결과 & 다운로드"])

with tab1:
    st.sidebar.divider()
    st.sidebar.header("3️⃣ 기업 필터")
    grade_filter = st.sidebar.multiselect(
        "위험 등급 필터",
        options=["선제 대응 필요", "관심", "정상"],
        default=["선제 대응 필요", "관심"]
    )
    filtered_df = df[df["risk_grade"].isin(grade_filter)].sort_values("risk_prob", ascending=False)

    if filtered_df.empty:
        st.info("선택한 등급에 해당하는 기업이 없습니다.")
    else:
        selected_name = st.selectbox("분석할 기업 선택", filtered_df["company_name"].tolist())
        idx = df[df["company_name"] == selected_name].index[0]
        row = df.iloc[idx]

        left_col, right_col = st.columns([1.3, 1])
        with left_col:
            st.subheader(f"📈 {selected_name} 위험 원인 분해 (SHAP)")
            fig, ax = plt.subplots(figsize=(7, 4.5))
            exp = shap.Explanation(
                values=risk_shap[idx],
                base_values=float(base_val),
                data=X.iloc[idx],
                feature_names=[ALL_CANDIDATE_FEATURES[c] for c in selected_features]
            )
            shap.plots.waterfall(exp, show=False)
            st.pyplot(fig)

        with right_col:
            st.subheader("🎯 진단 결과 및 맞춤 지원사업")
            st.info(f"**예측 위험 확률:** {row['risk_prob']:.1f}% ({row['risk_grade']})")
            st.write(f"**주요 하락 원인 유형:** `{row['주요원인유형']}`")
            st.write(f"**핵심 위험 지표:** {row['핵심위험지표']}")
            if "is_resident" in df.columns:
                st.write(f"**세종TP 입주 여부:** {'입주기업' if row['is_resident'] == 1 else '비입주기업'}")
            st.markdown("#### ✅ 추천 지원사업")
            st.success(row["추천지원사업"])

with tab2:
    st.subheader("전체 기업 예측 및 지원사업 매칭 결과")
    display_cols = ["company_name", "risk_prob", "risk_grade", "주요원인유형", "핵심위험지표", "추천지원사업"]
    display_cols = [c for c in display_cols if c in df.columns]
    result_table = df[display_cols].sort_values("risk_prob", ascending=False)
    st.dataframe(result_table, use_container_width=True)

    csv_data = result_table.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
    st.download_button(
        label="📥 전체 분석 결과 CSV 다운로드",
        data=csv_data,
        file_name="sejong_tp_analysis_result.csv",
        mime="text/csv"
    )
