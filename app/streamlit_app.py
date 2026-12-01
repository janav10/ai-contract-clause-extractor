"""Streamlit app: analyze a contract and browse results.

    streamlit run app/streamlit_app.py
"""
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clausex.config import CLAUSES, RESULTS_DIR  # noqa: E402
from clausex.data import Contract  # noqa: E402
from clausex.report import review_flags  # noqa: E402

st.set_page_config(page_title="AI Contract Clause Extractor", layout="wide")
st.title("AI Contract Clause Extractor")
st.caption("Finds 10 key clauses in commercial contracts and flags the ones an attorney should review first. "
           "Trained and evaluated on CUAD, 510 contracts labeled by attorneys.")

RUNS = sorted(p.name for p in RESULTS_DIR.glob("*") if (p / "evaluation.csv").exists())


@st.cache_resource
def load_baseline():
    import joblib
    return joblib.load(RESULTS_DIR / "baseline" / "model.joblib")


tab_analyze, tab_browse, tab_accuracy = st.tabs(["Analyze a contract", "Browse test-set results", "Model accuracy"])

with tab_analyze:
    has_key = bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("OPENAI_API_KEY"))
    methods = ["Baseline (TF-IDF + logistic regression)"] + (["LLM"] if has_key else [])
    method = st.radio("Method", methods, horizontal=True)
    if not has_key:
        st.info("Set ANTHROPIC_API_KEY or OPENAI_API_KEY before launching to enable the LLM method.")
    uploaded = st.file_uploader("Upload a contract (.txt)", type=["txt"])
    text = uploaded.read().decode("utf-8", errors="ignore") if uploaded else st.text_area("...or paste contract text", height=200)

    if st.button("Extract clauses", type="primary", disabled=not text.strip()):
        contract = Contract(title="Uploaded contract", text=text)
        with st.spinner("Reviewing contract..."):
            if method.startswith("LLM"):
                from clausex.llm import LLMExtractor
                provider = "anthropic" if os.getenv("ANTHROPIC_API_KEY") else "openai"
                preds = LLMExtractor(provider=provider).predict(contract)
            else:
                preds = load_baseline().predict(contract)

        flags = review_flags({contract.title: preds})
        c1, c2, c3 = st.columns(3)
        c1.metric("Clauses found", sum(p.present for p in preds.values()), f"of {len(preds)}")
        c2.metric("High-risk flags", int((flags.risk_level == "High").sum()))
        c3.metric("Medium-risk flags", int((flags.risk_level == "Medium").sum()))

        st.subheader("Review flags")
        st.dataframe(flags[["risk_level", "clause", "issue", "evidence"]], width="stretch", hide_index=True)

        st.subheader("Extracted clauses")
        for clause, p in preds.items():
            with st.expander(f"{'✅' if p.present else '❌'}  {clause}"):
                st.caption(CLAUSES[clause]["description"])
                st.write("\n\n".join(p.extracted) if p.extracted else "_Not found in this contract._")

with tab_browse:
    if not RUNS:
        st.warning("No results yet. Run `python -m clausex.cli baseline` first.")
    else:
        run = st.selectbox("Results from", RUNS, key="browse_run")
        table = pd.read_csv(RESULTS_DIR / run / "clause_table.csv")
        summary = pd.read_csv(RESULTS_DIR / run / "contract_risk_summary.csv")
        st.subheader("Riskiest contracts")
        st.dataframe(summary.head(15), width="stretch", hide_index=True)

        st.subheader("Search clauses")
        col1, col2 = st.columns([1, 2])
        clause = col1.selectbox("Clause", ["All"] + list(CLAUSES))
        query = col2.text_input("Search text (e.g. 'Delaware', 'twelve months', 'consent')")
        view = table[table.present]
        if clause != "All":
            view = view[view.clause == clause]
        if query:
            view = view[view.extracted_text.str.contains(query, case=False, na=False)]
        st.caption(f"{len(view):,} matching clauses")
        st.dataframe(view[["contract", "clause", "extracted_text"]], width="stretch", hide_index=True)

with tab_accuracy:
    for run in RUNS:
        st.subheader(run)
        st.dataframe(pd.read_csv(RESULTS_DIR / run / "evaluation.csv"), width="stretch", hide_index=True)
        img = ROOT / "docs" / "images" / f"f1_{run}.png"
        if img.exists():
            st.image(str(img))
