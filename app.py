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
IMPLICIT_COLOUR = "#4B2E83"

# Example messages: the same four in each language (kind, insult, hate, implicit)
EXAMPLES = {
    "English": ["Thanks for helping me today, you're so kind!",
                "Shut up, you ugly loser. Everyone hates you.",
                "Immigrants are filthy vermin and they all deserve to die.",
                "We are forced to economically support all of the so called 'asylum seekers'"],
    "Malay": ["Terima kasih kerana tolong saya hari ini, awak baik sangat!",
              "Diamlah, muka hodoh tak guna. Semua orang benci kau.",
              "Pendatang ialah makhluk perosak yang kotor dan mereka semua patut mati.",
              "Kita dipaksa menanggung semua yang kononnya 'pencari suaka' itu."],
    "Chinese": ["谢谢你今天帮我，你真好！",
                "闭嘴，你这个丑陋的废物。大家都讨厌你。",
                "移民都是肮脏的害虫，他们全都该死。",
                '我们被迫在经济上养活所有这些所谓的"寻求庇护者"。'],
    "Tamil": ["இன்று எனக்கு உதவியதற்கு நன்றி, நீங்கள் மிகவும் அன்பானவர்!",
              "வாயை மூடு, அசிங்கமான தோல்வியாளனே. எல்லோரும் உன்னை வெறுக்கிறார்கள்.",
              "குடியேறிகள் அசுத்தமான பூச்சிகள், அவர்கள் அனைவரும் சாக வேண்டும்.",
              "'புகலிடம் தேடுபவர்கள்' என்று சொல்லப்படும் அனைவரையும் பொருளாதார ரீதியாக ஆதரிக்க நாம் கட்டாயப்படுத்தப்படுகிறோம்."],
}


CSS = """<style>
.block-container {max-width: 800px; padding-top: 3.5rem;}
h1 {font-size: 2rem !important; line-height: 1.25 !important; letter-spacing: -0.01em;}
.verdict {font-size: 1.25rem; font-weight: 600; line-height: 1.45; margin: 0.75rem 0 1rem;}
.panel {background: #fff; border: 1px solid #D9DEE8; border-radius: 12px; padding: 20px 24px; margin-bottom: 14px;}
.panel-head {display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px;}
.panel-title {font-weight: 600;}
.panel-score {color: #525C6E; font-size: 0.9rem; margin-top: 2px;}
.badge {border-radius: 8px; padding: 5px 14px; font-size: 1.1rem; font-weight: 700;}
.track {position: relative; padding-top: 20px; margin-top: 8px;}
.marker {position: absolute; top: 0; transform: translateX(-50%); line-height: 1;}
.levels {display: flex; gap: 3px;}
.levels > div {flex: 1; min-width: 0; text-align: center; font-size: 0.82rem; color: #525C6E;}
.levels .on {color: #1B2333; font-weight: 700;}
.levels i {display: block; height: 14px; border-radius: 4px; margin-bottom: 6px;}
.meter {position: relative; height: 14px; border-radius: 4px; background: #E3E7EF; margin-top: 18px;}
.meter i {display: block; height: 100%; border-radius: 4px;}
.meter b {position: absolute; top: -5px; width: 2px; height: 24px; background: #1B2333;}
.meter-note {position: relative; height: 1.4rem; margin-top: 8px; font-size: 0.82rem; color: #525C6E;}
.meter-note span {position: absolute; transform: translateX(-50%); white-space: nowrap;}
h3 {font-size: 1.3rem !important;}
.st-key-input_card {background: #fff; border-color: #D9DEE8; border-radius: 12px;}
@media (max-width: 640px) {
  h1 {font-size: 1.6rem !important;}
  .panel {padding: 16px;}
  .levels > div {font-size: 0.7rem;}
}
</style>"""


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


def severity_panel(severity, level, config):
    """All levels are drawn equally wide so their names fit. The marker shows the place inside the level."""
    levels, edges = config["levels"], [SCALE_MIN, *config["cut_offs"], SCALE_MAX]
    i = levels.index(level)
    inside = min(max((severity - edges[i]) / (edges[i + 1] - edges[i]), 0.04), 0.96)
    pos = (i + inside) / len(levels) * 100
    background, colour = COLOURS[level]
    parts = "".join(f'<div class="{"on" if l == level else ""}"><i style="background:{COLOURS[l][0]}"></i>{l}</div>'
                    for l in levels)
    return (f'<div class="panel"><div class="panel-head"><div><div class="panel-title">Harassment severity</div>'
            f'<div class="panel-score">Score: {severity:.2f}</div></div>'
            f'<div class="badge" style="background:{background};color:{colour}">{level}</div></div>'
            f'<div class="track"><div class="marker" style="left:{pos:.2f}%">▼</div>'
            f'<div class="levels">{parts}</div></div></div>')


def implicit_panel(implicit, threshold, is_implicit):
    background, colour = (IMPLICIT_COLOUR, "white") if is_implicit else ("#E3E7EF", "#1B2333")
    bar = IMPLICIT_COLOUR if is_implicit else "#7A8499"
    return (f'<div class="panel"><div class="panel-head"><div><div class="panel-title">Implicit toxicity</div>'
            f'<div class="panel-score">Model score: {implicit:.2f}</div></div>'
            f'<div class="badge" style="background:{background};color:{colour}">'
            f'{"Found" if is_implicit else "None found"}</div></div>'
            f'<div class="meter"><i style="width:{implicit * 100:.1f}%;background:{bar}"></i>'
            f'<b style="left:{threshold * 100:.1f}%"></b></div>'
            f'<div class="meter-note"><span style="left:{threshold * 100:.1f}%">Flagged from {threshold:.2f}</span></div></div>')


# ---------- Pages ----------
def use_example():
    """Copies the clicked example into the message box, then unselects it so it can be clicked again."""
    if st.session_state["example"]:
        st.session_state["message"] = st.session_state["example"]
    st.session_state["example"] = None


def clear_message():
    st.session_state["message"] = ""


def check_page(config, models):
    st.write("Paste a social media message in English, Malay, Chinese or Tamil to see how severe it is "
             "and whether it contains implicit toxicity.")

    with st.container(border=True, key="input_card"):
        text = st.text_area("Your message", key="message", height=120,
                            placeholder="Type or paste a message here, or click an example below")
        language = st.segmented_control("Or try an example", list(EXAMPLES), default="English", key="language")
        st.pills("Example messages", EXAMPLES[language or "English"], key="example", on_change=use_example,
                 label_visibility="collapsed")
        check, clear, _ = st.columns([2, 1, 2])
        checked = check.button("Check message", type="primary", use_container_width=True)
        clear.button("Clear", on_click=clear_message, use_container_width=True)

    if not checked:
        return
    if not clean_text(text):
        st.warning("Please enter a message first.")
        return

    with st.spinner("Checking..."):
        severity, level, implicit, too_long = predict(text, config, models)
    threshold = config["implicit_threshold"]
    is_implicit = implicit >= threshold

    st.markdown(f'<div class="verdict">{summary(level, is_implicit)}</div>'
                + severity_panel(severity, level, config) + implicit_panel(implicit, threshold, is_implicit),
                unsafe_allow_html=True)
    if too_long:
        st.warning(f"This message is long, so only the first {config['max_len']} tokens were checked.")
    st.caption("Implicit toxicity means hidden harm. Open insults are covered by the severity level. "
               "The models can be wrong. Use the result to decide what to review, not as a final decision.")


def about_page(config, _):
    st.subheader("About this app")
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
    st.set_page_config(page_title="Harassment Severity and Implicit Toxicity Classifier", page_icon="🛡️", layout="centered")
    if not (MODEL_DIR / "app_config.json").exists() and not MODEL_ZIP.exists():
        st.error("The models are missing. Put app_models.zip in the same folder as app.py, then refresh this page.")
        st.stop()
    st.markdown(CSS, unsafe_allow_html=True)
    st.title("Harassment Severity & Implicit Toxicity Classifier")
    config, models = load_models()
    check_tab, about_tab = st.tabs(["Check a message", "About"])
    with check_tab:
        check_page(config, models)
    with about_tab:
        about_page(config, models)


main()
