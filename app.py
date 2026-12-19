import os
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Matchmaking CEO Decision Support", layout="wide")
st.title("Matchmaking Company | CEO Decision-Support Dashboard")
st.caption("Classroom prototype • Dataset: Marriage_Data 2.xlsx • Synthetic data, not real company records")


@st.cache_data
def load_data():
    csv_path = os.path.join(os.path.dirname(__file__), "marriage_data_clean.csv")
    df_local = pd.read_csv(csv_path)
    df_local["Education_match"] = df_local["Education_match"].astype(bool)
    return df_local


df = load_data()

st.sidebar.header("Dashboard filter")
api_key = st.sidebar.text_input(
    "Optional OpenAI API key",
    type="password",
    help="Entered only for this session; never save or share it.",
)

edu_options = ["All"] + sorted(df["EduM"].dropna().unique().tolist())
edu = st.sidebar.selectbox("Male member education", edu_options)

religion_options = ["All"] + sorted(df["Religion_group"].dropna().unique().tolist())
religion = st.sidebar.selectbox("Religion category", religion_options)

f = df.copy()
if edu != "All":
    f = f[f["EduM"] == edu]
if religion != "All":
    f = f[f["Religion_group"] == religion]

n = len(f)
rate = f["Success"].mean() * 100 if n else 0.0
avg_date = f["DateMth"].mean() if n else 0.0
edu_match_rate = f["Education_match"].mean() * 100 if n else 0.0

c1, c2, c3, c4 = st.columns(4)
c1.metric("Couple records", f"{n:,}")
c2.metric("Observed success rate", f"{rate:.1f}%")
c3.metric("Average dating duration", f"{avg_date:.1f} months")
c4.metric("Education-matched records", f"{edu_match_rate:.1f}%")

if n == 0:
    st.warning("No records match the current filter selection. Reset one filter to view charts.")
    st.stop()

left, right = st.columns(2)
with left:
    g_edu = f.groupby("Education_match", dropna=False)["Success"].agg(["mean", "count"]).reset_index()
    g_edu["Education pairing"] = g_edu["Education_match"].map(
        {True: "Same education level", False: "Different education levels"}
    )
    g_edu["Success rate (%)"] = g_edu["mean"] * 100
    st.subheader("Success rate by education pairing")
    st.plotly_chart(
        px.bar(
            g_edu,
            x="Education pairing",
            y="Success rate (%)",
            text_auto=".1f",
            hover_data=["count"],
            range_y=[0, 100],
        ),
        use_container_width=True,
    )

with right:
    g_rel = f.groupby("Religion_group", dropna=False)["Success"].agg(["mean", "count"]).reset_index()
    g_rel["Success rate (%)"] = g_rel["mean"] * 100
    st.subheader("Success rate by religion data")
    st.plotly_chart(
        px.bar(
            g_rel,
            x="Religion_group",
            y="Success rate (%)",
            text_auto=".1f",
            hover_data=["count"],
            range_y=[0, 100],
        ),
        use_container_width=True,
    )

st.subheader("Dating duration and observed outcome")
dating = f.groupby("Success")["DateMth"].agg(["mean", "count"]).reset_index()
dating["Outcome"] = dating["Success"].map({1: "Successful", 0: "Not successful"})
dating["Average months"] = dating["mean"]
st.plotly_chart(
    px.bar(dating, x="Outcome", y="Average months", text_auto=".1f", hover_data=["count"]),
    use_container_width=True,
)


def explain_with_openai(key: str, question_text: str, summary_text: str):
    if not key.strip():
        return None
    try:
        from openai import OpenAI

        client = OpenAI(api_key=key.strip())
        resp = client.responses.create(
            model="gpt-4o-mini",
            input=(
                "You are an MIS consultant explaining a predefined SQL/pandas result to a matchmaking CEO. "
                "Be concise (2-3 sentences), mention sample limits and correlation vs. causation, and do not invent numbers.\n"
                f"Question: {question_text}\nSummary: {summary_text}"
            ),
        )
        return resp.output_text
    except Exception:
        return (
            "Optional OpenAI explanation is unavailable in this environment "
            "(the openai package is not installed or API call failed). Showing rule-based summary above."
        )


st.subheader("CEO AI data-analysis agent")
st.write(
    "Choose a business question. The agent runs a predefined analysis on the filtered dataset and explains its result."
)

question = st.selectbox(
    "CEO question",
    [
        "Matching: Does education compatibility relate to success?",
        "Matching: How does dating duration differ by outcome?",
        "Acquisition: Which occupation segments have higher observed success?",
        "Acquisition: Can this dataset identify the best marketing channel?",
    ],
)

role = None
if question.startswith("Acquisition: Which"):
    role = st.radio("Occupation group", ["Male occupation", "Female occupation"], horizontal=True)

if st.button("Analyze question", type="primary"):
    if question.startswith("Matching: Does"):
        g = f.groupby("Education_match")["Success"].agg(["mean", "count"])
        st.write("**Data result:**")
        st.dataframe(g.rename(index={True: "Same education level", False: "Different education levels"}))
        if True in g.index and False in g.index:
            same, diff = g.loc[True], g.loc[False]
            msg = (
                f"Observed success was {same['mean']*100:.1f}% for same-level education pairs "
                f"(n={int(same['count'])}) and {diff['mean']*100:.1f}% for different-level pairs (n={int(diff['count'])})."
            )
            st.success(msg)
            rec = "Treat education compatibility as one discussion point in matching, not an automatic rule."
            st.write(f"**Recommendation:** {rec}")
            ai_note = explain_with_openai(api_key, question, f"{msg} Recommendation: {rec}")
            if ai_note:
                st.info(f"**AI explanation:** {ai_note}")
        else:
            st.warning("Only one education-match group is present under the current filter.")

    elif question.startswith("Matching: How"):
        g = f.groupby("Success")["DateMth"].agg(["mean", "count"])
        st.dataframe(g.rename(index={1: "Successful", 0: "Not successful"}))
        if 1 in g.index and 0 in g.index:
            a, b = g.loc[1], g.loc[0]
            msg = (
                f"Successful records averaged {a['mean']:.1f} dating months (n={int(a['count'])}); "
                f"not-successful records averaged {b['mean']:.1f} months (n={int(b['count'])})."
            )
            st.info(msg)
            rec = "Encourage adequate time to understand compatibility; this association does not prove that extending dating causes success."
            st.write(f"**Recommendation:** {rec}")
            ai_note = explain_with_openai(api_key, question, f"{msg} Recommendation: {rec}")
            if ai_note:
                st.info(f"**AI explanation:** {ai_note}")
        else:
            st.warning("Only one outcome group is present under the current filter.")

    elif question.startswith("Acquisition: Which"):
        col = "JobM" if role == "Male occupation" else "JobF"
        g = (
            f.groupby(col, dropna=False)["Success"]
            .agg(["mean", "count"])
            .reset_index()
            .sort_values("mean", ascending=False)
        )
        g["Observed success rate (%)"] = g["mean"] * 100
        st.dataframe(
            g[[col, "count", "Observed success rate (%)"]].rename(columns={col: "Occupation"}),
            use_container_width=True,
        )
        rec = (
            "Use occupation groups only to describe the dataset and investigate member needs. "
            "Do not target or exclude people based on these rates; sample sizes and synthetic data limit interpretation."
        )
        st.write(f"**Recommendation:** {rec}")
        top_row = g.iloc[0]
        summary = f"Top observed {role}: {top_row[col]} ({top_row['Observed success rate (%)']:.1f}%, n={int(top_row['count'])})."
        ai_note = explain_with_openai(api_key, question, f"{summary} {rec}")
        if ai_note:
            st.info(f"**AI explanation:** {ai_note}")

    else:
        st.warning(
            "The dataset has no acquisition-channel, advertising-cost, lead-source, or conversion fields. "
            "It cannot identify the best marketing channel."
        )
        rec = (
            "Add acquisition_channel, campaign_id, signup_date, marketing_cost, and member_id to the PBL #1 Clients table, "
            "then compare qualified-lead and marriage conversion rates by channel."
        )
        st.write(f"**Recommendation:** {rec}")
        ai_note = explain_with_openai(api_key, question, rec)
        if ai_note:
            st.info(f"**AI explanation:** {ai_note}")

st.divider()
st.subheader("Data quality and management warning")
st.warning(
    "This workbook is explicitly labeled synthetic classroom microdata. Religion is missing for 2,403 of 4,051 records (59.3%). "
    "Success rates are associations, not causal effects. Do not use these results to make real-life eligibility decisions."
)
st.caption("SQL concepts reused: SELECT, WHERE, JOIN, GROUP BY. This prototype uses predefined pandas analyses; it does not execute arbitrary SQL.")
