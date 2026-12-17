"""Local Streamlit care desk; no credentials, network calls or hosted URL."""
import json
from pathlib import Path

import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import answer, load_chunks

ROOT = Path(__file__).resolve().parent


@st.cache_resource
def chunk_store():
    return load_chunks(rag_configuration()["strategy"])


@st.cache_resource
def rag_configuration():
    with open(ROOT / "outputs" / "rag_choice.json", encoding="utf-8") as f:
        return json.load(f)


def ask(question):
    decision = guard(question)
    if decision != "allow":
        outcome = "Blocked: " + decision
        st.warning(outcome)
    else:
        config = rag_configuration()
        result = answer(question, config["strategy"], config["k"], config["threshold"], chunk_store())
        outcome = result
        if result in (FALLBACK, REFUSAL):
            st.error(result)
        else:
            st.success(result)
    st.session_state.history.append({"question": question, "outcome": outcome})


st.title("Airtel Care Desk")
question = st.text_input("Ask the care desk", key="question")
if st.button("Ask", key="ask"):
    ask(question)

if "history" not in st.session_state:
    st.session_state.history = []
with st.sidebar:
    st.markdown("### Question history")
    for item in st.session_state.history:
        st.markdown("**Q:** " + item["question"])
        st.markdown("**Result:** " + item["outcome"])
        st.sidebar.divider()
