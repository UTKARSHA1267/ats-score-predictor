# app/streamlit_app.py

import streamlit as st
import requests
import json

# ── Page config ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="ATS Score Predictor",
    page_icon="🎯",
    layout="wide"
)

API_URL = "http://localhost:8000"

# ── Header ────────────────────────────────────────────────────────────
st.title("🎯 ATS Score Predictor")
st.markdown("Upload your resume and paste a job description to get your ATS score and improvement suggestions.")
st.divider()

# ── Input Section ─────────────────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    st.subheader("📄 Your Resume")
    input_method = st.radio(
        "Choose input method:",
        ["Upload PDF", "Paste Text"],
        horizontal=True
    )

    resume_file = None
    resume_text = None

    if input_method == "Upload PDF":
        resume_file = st.file_uploader(
            "Upload your resume PDF",
            type=["pdf"],
            help="Upload your resume in PDF format"
        )
        if resume_file:
            st.success(f"✅ Uploaded: {resume_file.name}")
    else:
        resume_text = st.text_area(
            "Paste your resume text here",
            height=300,
            placeholder="Paste your full resume text here..."
        )

with col2:
    st.subheader("📋 Job Description")
    jd_text = st.text_area(
        "Paste the job description here",
        height=350,
        placeholder="Paste the full job description here..."
    )

st.divider()

# ── Analyze Button ────────────────────────────────────────────────────
analyze_clicked = st.button(
    "🔍 Analyze My Resume",
    type="primary",
    use_container_width=True
)

# ── Results Section ───────────────────────────────────────────────────
if analyze_clicked:

    # Validation
    if not jd_text or not jd_text.strip():
        st.error("❌ Please paste a job description first.")
        st.stop()

    if input_method == "Upload PDF" and not resume_file:
        st.error("❌ Please upload your resume PDF first.")
        st.stop()

    if input_method == "Paste Text" and (not resume_text or not resume_text.strip()):
        st.error("❌ Please paste your resume text first.")
        st.stop()

    # Check API is running
    try:
        health = requests.get(f"{API_URL}/health", timeout=5)
        if health.status_code != 200:
            st.error("❌ API is not running. Please start the FastAPI server first.")
            st.stop()
    except:
        st.error("❌ Cannot connect to API. Make sure uvicorn is running on port 8000.")
        st.stop()

    # Call API
    with st.spinner("🔄 Analyzing your resume... This may take 30-60 seconds."):
        try:
            if input_method == "Upload PDF":
                response = requests.post(
                    f"{API_URL}/analyze",
                    files={"resume_file": (resume_file.name, resume_file.getvalue(), "application/pdf")},
                    data={"jd_text": jd_text},
                    timeout=120
                )
            else:
                response = requests.post(
                    f"{API_URL}/analyze/text",
                    json={
                        "resume_text": resume_text,
                        "jd_text":     jd_text
                    },
                    timeout=120
                )

            if response.status_code == 200:
                result = response.json()
            else:
                st.error(f"❌ API Error: {response.status_code} — {response.text}")
                st.stop()

        except requests.exceptions.Timeout:
            st.error("❌ Request timed out. Please try again.")
            st.stop()
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")
            st.stop()

    # ── Display Results ───────────────────────────────────────────────
    st.divider()
    st.subheader("📊 Results")

    # ATS Score
    ats_score = result.get('ats_score', 0)

    col_score, col_gauge = st.columns([1, 2])

    with col_score:
        st.metric(
            label="Your ATS Score",
            value=f"{ats_score}/100",
        )

        if ats_score >= 75:
            st.success("🟢 Strong match!")
        elif ats_score >= 50:
            st.warning("🟡 Moderate match — improvements needed")
        else:
            st.error("🔴 Weak match — significant improvements needed")

    with col_gauge:
        st.markdown("**Score Breakdown:**")
        breakdown = result.get('score_breakdown', {})
        for label, value in breakdown.items():
            clean_label = label.replace('_', ' ').title()
            st.progress(
                float(value.replace('%', '')) / 100,
                text=f"{clean_label}: {value}"
            )

    st.divider()

    # Missing Skills
    col_missing, col_improve = st.columns(2)

    with col_missing:
        st.subheader("❌ Missing Skills")
        missing = result.get('missing_skills', [])
        if missing:
            for skill in missing:
                st.markdown(f"• **{skill}**")
        else:
            st.success("✅ No critical missing skills found!")

    with col_improve:
        st.subheader("💡 Improvements")
        improvements = result.get('improvements', [])
        if improvements:
            for i, imp in enumerate(improvements, 1):
                st.markdown(f"**{i}.** {imp}")
        else:
            st.info("No specific improvements identified.")

    st.divider()

    # Gaps
    gaps = result.get('gaps', [])
    if gaps:
        st.subheader("⚠️ Gaps Identified")
        for gap in gaps:
            st.warning(gap)

    # Quality metrics
    col_q1, col_q2, col_q3 = st.columns(3)
    with col_q1:
        st.metric(
            "Verified Claims",
            f"{result.get('verified_claims', 0)}/{result.get('total_claims', 0)}"
        )
    with col_q2:
        hall_rate = result.get('hallucination_rate', 0)
        st.metric(
            "Hallucination Rate",
            f"{hall_rate*100:.1f}%"
        )
    with col_q3:
        st.metric(
            "Feedback Quality",
            "High" if hall_rate < 0.2 else "Medium" if hall_rate < 0.5 else "Low"
        )

    st.divider()

    # Raw feedback expander
    with st.expander("🤖 See Full LLM Feedback"):
        st.text(result.get('raw_feedback', 'No feedback available'))

    # Flagged items
    flagged = result.get('flagged_as_uncertain', [])
    if flagged:
        with st.expander("⚠️ Flagged as Uncertain (not shown in main results)"):
            for f in flagged:
                st.markdown(f"• {f}")

    st.success("✅ Analysis complete!")