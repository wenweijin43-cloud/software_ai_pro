from pathlib import Path

import pandas as pd
import streamlit as st

from predict import predict_label


ROOT_DIR = Path(__file__).resolve().parent


st.set_page_config(page_title="GitHub Issue Classifier", page_icon="🔎", layout="centered")
st.title("GitHub Issue 自动分类系统")

title = st.text_input("Issue Title", placeholder="app crashes on startup")
body = st.text_area(
    "Issue Body",
    placeholder="When I open the app, it immediately crashes.",
    height=180,
)

if st.button("Predict", type="primary"):
    if not title.strip() and not body.strip():
        st.warning("请输入 Issue Title 或 Issue Body。")
    else:
        try:
            label, probabilities = predict_label(title, body, ROOT_DIR / "models")
            st.success(f"Predicted label: {label}")
            if probabilities:
                probability_df = pd.DataFrame(
                    {
                        "label": list(probabilities.keys()),
                        "probability": list(probabilities.values()),
                    }
                ).sort_values("probability", ascending=False)
                st.bar_chart(probability_df.set_index("label"))
                st.dataframe(probability_df, use_container_width=True)
            else:
                st.info("当前最优模型不支持 predict_proba，因此不显示类别概率。")
        except FileNotFoundError as exc:
            st.error(str(exc))
