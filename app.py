"""
Redrob AI Hackathon — Streamlit Demo (Sandbox)
Deploy to HuggingFace Spaces or Streamlit Cloud for submission.
"""
import streamlit as st
import json
import csv
import io
from rank import score_candidate, rank_candidates
import tempfile, os

st.set_page_config(
    page_title="Redrob Candidate Ranker",
    page_icon="🎯",
    layout="wide"
)

st.title("🎯 Intelligent Candidate Ranking System")
st.caption("Redrob AI Hackathon — India Runs Hack2Skill")

# Show scoring breakdown
with st.expander("📊 How we score candidates", expanded=False):
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Title Fit", "35 pts", "Role alignment to JD")
        st.metric("Skills Match", "25 pts", "Embeddings, VectorDBs, NLP")
    with col2:
        st.metric("Experience Quality", "20 pts", "5-9yr, product cos")
        st.metric("Behavioral Signals", "15 pts", "Response rate, activity")
    with col3:
        st.metric("Education", "5 pts", "CS/ML field + tier")
        st.metric("Location", "3 pts", "India cities preferred")

st.divider()
st.subheader("Upload candidates file to rank")
st.info("Upload a .jsonl file (JSONL format) or .json file (JSON array). The tool ranks all candidates and returns top 100.")

uploaded = st.file_uploader("Candidates file", type=["jsonl", "json"])

if uploaded:
    # Parse uploaded file
    content = uploaded.read().decode("utf-8")
    candidates = []
    try:
        if content.strip().startswith("["):
            candidates = json.loads(content)
        else:
            for line in content.strip().split("\n"):
                if line.strip():
                    candidates.append(json.loads(line))
        st.success(f"✅ Loaded {len(candidates):,} candidates")
    except Exception as e:
        st.error(f"Error parsing file: {e}")
        st.stop()

    if st.button("🚀 Rank Candidates", type="primary"):
        with st.spinner(f"Scoring {len(candidates):,} candidates..."):
            results = []
            for cand in candidates:
                cid = cand.get("candidate_id", "UNKNOWN")
                score, comps, reasoning = score_candidate(cand)
                results.append({
                    "candidate_id": cid,
                    "title": cand["profile"].get("current_title", ""),
                    "yoe": cand["profile"].get("years_of_experience", 0),
                    "score": score,
                    "title_pts": comps.get("title", 0),
                    "skills_pts": comps.get("skills", 0),
                    "experience_pts": comps.get("experience", 0),
                    "behavioral_pts": comps.get("behavioral", 0),
                    "reasoning": reasoning,
                })
            results.sort(key=lambda x: (-x["score"], x["candidate_id"]))
            top100 = results[:100]

        # Show results
        st.subheader(f"🏆 Top {min(len(top100), 20)} candidates")
        import pandas as pd
        df = pd.DataFrame(top100[:20])
        df["rank"] = range(1, len(df)+1)
        df["score_pct"] = (df["score"] * 100).round(1).astype(str) + "%"
        st.dataframe(
            df[["rank", "candidate_id", "title", "yoe", "score_pct",
                "title_pts", "skills_pts", "experience_pts", "behavioral_pts"]],
            hide_index=True,
            use_container_width=True
        )

        # Score breakdown chart
        if len(top100) > 0:
            st.subheader("Score component breakdown (top 10)")
            chart_data = pd.DataFrame([{
                "candidate": f"#{i+1} {r['candidate_id'][-5:]}",
                "title_fit": round(r["title_pts"], 1),
                "skills": round(r["skills_pts"], 1),
                "experience": round(r["experience_pts"], 1),
                "behavioral": round(r["behavioral_pts"], 1),
            } for i, r in enumerate(top100[:10])])
            st.bar_chart(chart_data.set_index("candidate"))

        # Download CSV
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for rank, r in enumerate(top100, 1):
            writer.writerow([r["candidate_id"], rank, f"{r['score']:.4f}", r["reasoning"]])

        st.download_button(
            "⬇️ Download submission.csv",
            data=output.getvalue(),
            file_name="submission.csv",
            mime="text/csv"
        )

st.divider()
st.caption("Built for Redrob AI Hackathon | India Runs Hack2Skill by Redrob AI")
