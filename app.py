"""Harassment Severity & Implicit Toxicity Checker (Streamlit app)

Project: Cross-Platform Harassment Severity & Implicit Toxicity Classifier
Author:  Chiam Huai Ren (23110201)
Run:     python -m streamlit run app.py
"""
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

HERE = Path(__file__).resolve().parent
MODEL_DIR, MODEL_ZIP = HERE / "app_models", HERE / "app_models.zip"

# Colour-blind-friendly colours, the same as in the EDA charts: (background, text)
COLOURS = {"Supportive": ("#0072B2", "white"), "Neutral": ("#F0E442", "black"), "Mild": ("#E69F00", "black"),
           "Moderate": ("#D55E00", "white"), "Severe": ("#8C1C13", "white")}
SCALE_MIN, SCALE_MAX = -6.0, 5.0   # ends of the severity bar


# ---------- Same cleaning as in Data Preparation ----------
URL_RE = re.compile(r"https?://\S+|www\.\S+|\bURL\b")
MENTION_RE = re.compile(r"@\w+")
SPACE_RE = re.compile(r"\s+")


def clean_text(t):
    t = URL_RE.sub("http", str(t))
    t = MENTION_RE.sub("@user", t)
    return SPACE_RE.sub(" ", t).strip()


# ---------- Models ----------
@st.cache_resource(show_spinner="Loading the models (about a minute the first time)...")
def load_models():
    if not (MODEL_DIR / "app_config.json").exists():
        with zipfile.ZipFile(MODEL_ZIP) as z:
            z.extractall(MODEL_DIR)
    config = json.loads((MODEL_DIR / "app_config.json").read_text(encoding="utf-8"))
    models = {}
    for task in ("severity", "implicit"):
        tok = AutoTokenizer.from_pretrained(MODEL_DIR / task)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR / task, torch_dtype=torch.float32)
        models[task] = (tok, model.eval())
    return config, models


def predict(text, config, models):
    """Returns the severity score, its level, the implicit score and whether the message was cut."""
    full = config["prefix"] + clean_text(text)
    out = {}
    for task, (tok, model) in models.items():
        enc = tok(full, truncation=True, max_length=config["max_len"], return_tensors="pt")
        with torch.no_grad():
            out[task] = model(**enc).logits[0]
    severity = float(out["severity"][0])
    c = config["cut_offs"]
    level = config["levels"][int(np.select([severity < c[0], severity <= c[1], severity <= c[2], severity <= c[3]],
                                           [0, 1, 2, 3], default=4))]
    implicit = float(torch.softmax(out["implicit"], dim=-1)[1])
    too_long = len(models["severity"][0](full)["input_ids"]) > config["max_len"]
    return severity, level, implicit, too_long


def summary(level, is_implicit):
    if is_implicit and level in ("Supportive", "Neutral"):
        return "The severity score is low, but the wording may hide hostility. Worth a closer look."
    if is_implicit:
        return "Likely harmful, and part of the harm may be hidden in the wording. Review this message."
    return {"Supportive": "No sign of open harassment found. Hidden harm such as sarcasm can still be missed.",
            "Neutral": "No clear sign of open harassment. Hidden harm such as sarcasm can still be missed.",
            "Mild": "Some signs of harassment. Review when possible.",
            "Moderate": "Clear signs of harassment. Review soon.",
            "Severe": "Strong signs of harassment. Review first."}[level]


def severity_bar(severity, config):
    edges = [SCALE_MIN, *config["cut_offs"], SCALE_MAX]
    pos = (min(max(severity, SCALE_MIN), SCALE_MAX) - SCALE_MIN) / (SCALE_MAX - SCALE_MIN) * 100
    parts = "".join(f'<div style="width:{(b - a) / (SCALE_MAX - SCALE_MIN) * 100:.2f}%;background:{COLOURS[l][0]}"></div>'
                    for l, a, b in zip(config["levels"], edges, edges[1:]))
    legend = "".join(f'<span style="margin-right:16px;white-space:nowrap"><span style="display:inline-block;width:12px;'
                     f'height:12px;border-radius:3px;background:{COLOURS[l][0]};margin-right:6px"></span>{l}</span>'
                     for l in config["levels"])
    return (f'<div style="position:relative;padding-top:18px"><div style="position:absolute;top:0;left:{pos:.2f}%;'
            f'transform:translateX(-50%);line-height:1">▼</div><div style="display:flex;height:20px;border-radius:6px;'
            f'overflow:hidden">{parts}</div></div><div style="margin-top:10px;font-size:0.9rem;line-height:1.8">{legend}</div>')


def result_card(title, value, detail, background, colour):
    return (f'<div style="background:{background};color:{colour};border-radius:12px;padding:18px 22px;min-height:132px">'
            f'<div style="font-size:0.95rem">{title}</div><div style="font-size:2rem;font-weight:700;line-height:1.3">{value}</div>'
            f'<div style="font-size:0.95rem">{detail}</div></div>')


# ---------- Pages ----------
def check_page(config, models):
    st.title("Harassment Severity & Implicit Toxicity Checker")
    st.write("Paste a social media message in English, Malay, Chinese or Tamil to see how severe it is "
             "and whether it contains implicit toxicity.")

    examples = [e["text"] for e in config["examples"]]
    pick = st.selectbox("Try an example (optional)", examples, index=None, placeholder="Choose an example message")
    if pick != st.session_state.get("last_pick"):
        st.session_state["last_pick"] = pick
        if pick:
            st.session_state["message"] = pick
    text = st.text_area("Message", key="message", height=120, placeholder="Type or paste a message here")

    if not st.button("Check message", type="primary"):
        return
    if not clean_text(text):
        st.warning("Please enter a message first.")
        return

    with st.spinner("Checking..."):
        severity, level, implicit, too_long = predict(text, config, models)
    threshold = config["implicit_threshold"]
    is_implicit = implicit >= threshold

    left, right = st.columns(2)
    left.markdown(result_card("Harassment severity", level, f"Score: {severity:.2f}", *COLOURS[level]),
                  unsafe_allow_html=True)
    right.markdown(result_card("Implicit toxicity", "Found" if is_implicit else "None found",
                               f"Model score: {implicit:.2f} (flagged from {threshold:.2f})",
                               *(("#4B2E83", "white") if is_implicit else ("#E9ECEF", "black"))), unsafe_allow_html=True)
    st.write("")
    st.markdown(severity_bar(severity, config), unsafe_allow_html=True)
    st.info(summary(level, is_implicit))
    if too_long:
        st.warning(f"This message is long, so only the first {config['max_len']} tokens were checked.")
    st.caption("Implicit toxicity means hidden harm. Open insults are covered by the severity level.")
    st.caption("The models can be wrong. Use the result to decide what to review, not as a final decision.")


def about_page(config, _):
    st.title("About this app")
    st.write("This app is part of the final year project **Cross-Platform Harassment Severity & Implicit Toxicity "
             "Classifier** by Chiam Huai Ren (23110201), Universiti Malaya, supervised by "
             "Prof. Ts. Dr. Vimala Balakrishnan.")

    st.subheader("What it checks")
    c = config["cut_offs"]
    ranges = [f"below {c[0]:g}", f"{c[0]:g} to {c[1]:g}", f"{c[1]:g} to {c[2]:.2f}", f"{c[2]:.2f} to {c[3]:.2f}",
              f"above {c[3]:.2f}"]
    st.markdown("- **Harassment severity:** how serious a message is, as a score and one of five levels.\n"
                "- **Implicit toxicity:** harm that is hinted at through sarcasm, stereotypes or coded wording, "
                "instead of openly offensive words.")
    st.table(pd.DataFrame({"Severity level": config["levels"], "Score": ranges}).set_index("Severity level"))

    st.subheader("Models")
    st.markdown("Both models are Multilingual-E5, each trained for one task on English data.\n"
                "- **Severity:** Measuring Hate Speech dataset (Reddit, Twitter and YouTube)\n"
                "- **Implicit toxicity:** ISHate dataset")

    st.subheader("How well they work")
    s = pd.DataFrame(config["app_model_test_scores"])
    s["Language"] = s["setting"].str.replace("language: ", "").replace("all platforms", "English")
    sev, imp = s[s["task"] == "severity"].set_index("Language"), s[s["task"] == "implicit"].set_index("Language")
    table = pd.DataFrame({"Severity: Pearson r": sev["Pearson r"], "Severity: RMSE": sev["RMSE"],
                          "Implicit: F1": imp["F1"]}).loc[sev.index]
    st.table(table.map("{:.2f}".format))
    st.caption("Scores of the models in this app, on test messages they never saw in training. Pearson r and F1: higher "
               "is better. RMSE: lower is better. Malay, Chinese and Tamil use machine-translated test messages.")

    st.subheader("Limits")
    recall = imp.loc["English", "Recall"]
    st.markdown(f"- The implicit model catches only about {recall:.0%} of implicit messages in English, and it is "
                "less accurate in other languages.\n"
                "- Sarcasm and stereotypes with no offensive words are often missed, and can even be scored as Supportive.\n"
                "- Insults in Malay and Chinese can get a lower severity score than the same insult in English.\n"
                "- Mixed-language messages and local slang (such as Manglish) were not tested.\n"
                "- Implicit toxicity is harder to detect on platforms the model was not trained on.")
    st.caption("Messages are checked on the computer running this app and are not saved.")


def main():
    st.set_page_config(page_title="Harassment Severity Checker", page_icon="🛡️", layout="centered")
    if not (MODEL_DIR / "app_config.json").exists() and not MODEL_ZIP.exists():
        st.error("The models are missing. Put app_models.zip in the same folder as app.py, then refresh this page.")
        st.stop()
    page = st.sidebar.radio("Page", ["Check a message", "About"])
    config, models = load_models()
    (check_page if page == "Check a message" else about_page)(config, models)


main()
