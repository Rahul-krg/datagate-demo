"""Public demo of the DataGate.

Shows saved results of real runs (samples.json). Nothing is uploaded and no model is trained here.
Run locally:  python -m streamlit run app.py
"""
import json
import os

import pandas as pd
import streamlit as st

from mapping import combine
from verdict import CONDITIONAL, GO, NO_GO, decide, deviation

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "samples.json"), encoding="utf-8") as f:
    DATA = json.load(f)
SAMPLES = {s["id"]: s for s in DATA["samples"]}

st.set_page_config(page_title=DATA["title"], page_icon="✅", layout="wide")

GROUPS = {"leaked_value": "Carries a sensitive value from the original (real leak)",
          "unchanged": "Unchanged record: identical to an original, no value detected",
          "values_replaced": "Original record with a few words replaced (typical of masking)",
          "similar_wording": "Similar wording, many words differ",
          "distinct": "Distinct: nothing close in the original"}


def pct(value):
    return f"{100 * value:.1f}%"


def banner(label, text, detail=""):
    """A coloured result box. Always an icon and words, never colour alone."""
    box, icon = {GO: (st.success, "✅"), CONDITIONAL: (st.warning, "⚠️"), NO_GO: (st.error, "⛔"),
                 "Pass": (st.success, "✅"), "Review": (st.warning, "⚠️"), "Fail": (st.error, "⛔")}[label]
    box(f"### {icon} {text}: {label}\n{detail}")


def controls():
    """The saved-run picker and the thresholds, on the page itself so they are visible on a phone too."""
    st.subheader("⚙️ Settings")
    picked = st.selectbox("Saved run", list(SAMPLES), format_func=lambda k: SAMPLES[k]["title"])
    left, right = st.columns(2)
    go = left.number_input("Go if deviation is below (%)", 0.0, 100.0, DATA["defaults"]["go_below"], 0.5)
    nogo = right.number_input("No-Go if deviation is above (%)", 0.0, 100.0, DATA["defaults"]["nogo_above"], 0.5)
    if go < nogo:
        st.caption(f"Go below {go}%  ·  Conditional Go from {go}% to {nogo}%  ·  No-Go above {nogo}%. Deviation is how "
                   f"far the candidate-trained model falls below the original-trained one, as a percentage of the "
                   f"original's F1.")
    else:
        st.error("The Go limit must be lower than the No-Go limit.")
    return picked, go, nogo


def show_privacy(sample):
    st.subheader("Privacy")
    for note in sample.get("privacy_notes", []):
        st.markdown(f"- {note}")
    p = sample.get("privacy")
    if not p:
        st.caption("The validator's privacy badge was not computed for this run. The lines above are the "
                   "experiment's own checks.")
        return
    banner(p["badge"], "Privacy badge", "Decided by real reuse of the original's data: sensitive values found "
           "again and unchanged records. Look-alike masked records are shown for information only.")
    st.dataframe(pd.DataFrame([{"Candidate rows that are…": GROUPS[g], "Rows": p["rows_by_group"][g],
                                "Share": pct(p["share"][g])} for g in GROUPS]), hide_index=True, width="stretch")
    for line in p["explanation"]:
        st.markdown(f"- {line}")
    sensitive, deciding, status = p["sensitive"], p["checks_that_decide_badge"], p["status_by_check"]
    found = ("not assessable" if sensitive["share_found_again"] is None else
             f"{sensitive['total_found_again']} of {sensitive['total_in_original']} ({pct(sensitive['share_found_again'])})")
    measures = [("Sensitive values from the original found again", found, "sensitive_values_found_again"),
                ("Exact copies of an original row", pct(p["exact_copy_share"]), "exact_copies"),
                ("Near-copies (includes masked look-alikes)", pct(p["near_copy_share"]), "near_copies")]
    with st.expander("Measures behind the badge"):
        st.dataframe(pd.DataFrame([{"Measure": m, "Result": r, "Status": status.get(k, "Not assessable"),
                                    "Decides badge": "yes" if k in deciding else "no (information)"}
                                   for m, r, k in measures]), hide_index=True, width="stretch")
    st.caption(f"Source: {p['source']}.")


def show_column_mapping():
    """An interactive illustration of the full product's column mapping, on an invented file."""
    ex = DATA["column_mapping_example"]
    st.header("Column mapping in the full product")
    st.write(ex["intro"])
    st.caption("Invented example file. No real data is involved.")
    text = st.multiselect("Text column(s) the model reads", ex["columns"], default=ex["default_text"], key="map_text")
    label = st.selectbox("Class (label) column the model predicts", ex["columns"],
                         index=ex["columns"].index(ex["default_label"]), key="map_label")
    if label in text:
        st.error("The class column cannot also be a text column: the model would be given the answer.")
    elif not text:
        st.info("Choose at least one text column.")
    else:
        st.markdown("**The model reads:**")
        st.code(combine(ex["example_row"], text, ex["joiner"]), language=None, wrap_lines=True)
        st.markdown(f"**and learns to predict:** `{ex['example_row'][label]}`")


def main():
    st.info(DATA["banner"])
    st.title(DATA["title"])
    st.caption(DATA["tagline"])
    st.write(DATA["intro"])
    picked, go, nogo = controls()
    sample = SAMPLES[picked]
    if not go < nogo:
        return
    st.caption("In the full product you upload your own original and masked or synthetic CSV files, choose the text "
               "and class columns, and it trains both models and checks privacy.")

    st.header(sample["title"])
    st.write(sample["data"])
    dev = deviation(sample["original_f1"], sample["candidate_f1"])
    verdict = decide(dev, go, nogo)
    banner(verdict, "Utility verdict", f"Deviation **{dev:.1f}%** from the original benchmark "
           f"(Go below {go}%, No-Go above {nogo}%).")
    for warning in sample.get("warnings", []):
        st.warning(warning)
    a, b, c = st.columns(3)
    a.metric("Original-trained F1", f"{sample['original_f1']:.1f}%")
    b.metric("Candidate-trained F1", f"{sample['candidate_f1']:.1f}%")
    c.metric("Deviation", f"{dev:.1f}%")
    st.caption(sample["basis"])

    if sample.get("per_run"):
        rows = []
        for run in sample["per_run"]:
            run_dev = deviation(run["original"], run["candidate"])
            rows.append({"Run": run["label"], "Original F1": f"{run['original']:.1f}%",
                         "Candidate F1": f"{run['candidate']:.1f}%", "Deviation": f"{run_dev:.1f}%",
                         "Verdict": decide(run_dev, go, nogo)})
        st.subheader("Run by run")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        if len({r["Verdict"] for r in rows}) > 1:
            st.warning("The verdict differs between runs at these thresholds: treat it with caution.")

    show_privacy(sample)
    st.divider()
    show_column_mapping()
    with st.expander("Scope and limits"):
        for statement in DATA["statements"]:
            st.markdown(f"- {statement}")
    st.caption(DATA["footer"])


main()
