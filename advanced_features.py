
"""Optional advanced features for HealthGuard AI.

Existing prediction code remains in app.py. This module adds supporting workflows;
it does not alter or retrain the deployed prediction models.
"""
from __future__ import annotations

import io
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

from explain_agent import EMERGENCY_REPLY, is_emergency


def _secrets_get(key, default=None):
    try:
        return st.secrets.get(key, os.getenv(key, default))
    except Exception:
        return os.getenv(key, default)


def _supabase_client():
    url = _secrets_get("SUPABASE_URL")
    key = _secrets_get("SUPABASE_ANON_KEY")
    if not url or not key:
        return None
    try:
        from supabase import create_client
        return create_client(url, key)
    except Exception:
        return None


def _db_path():
    return Path(__file__).parent / "healthguard_demo_history.sqlite3"


def _save_history(record, user_id=None):
    """Persist to Supabase when configured; otherwise use a local demo DB."""
    client = _supabase_client()
    if client and user_id and user_id != "guest":
        payload = {**record, "user_id": user_id}
        client.table("screenings").insert(payload).execute()
        return "cloud"
    with sqlite3.connect(_db_path()) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS screenings (
            id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, user_id TEXT,
            age INTEGER, bmi REAL, systolic REAL, diastolic REAL, glucose REAL,
            cholesterol REAL, diabetes_score REAL, heart_score REAL)""")
        con.execute("""INSERT INTO screenings
            (created_at,user_id,age,bmi,systolic,diastolic,glucose,cholesterol,diabetes_score,heart_score)
            VALUES (:created_at,:user_id,:age,:bmi,:systolic,:diastolic,:glucose,:cholesterol,:diabetes_score,:heart_score)""",
            {**record, "user_id": user_id or "guest"})
    return "local"


def _load_history(user_id=None):
    client = _supabase_client()
    if client and user_id and user_id != "guest":
        rows = client.table("screenings").select("*").eq("user_id", user_id).order("created_at").execute().data
        return pd.DataFrame(rows)
    if not _db_path().exists():
        return pd.DataFrame()
    with sqlite3.connect(_db_path()) as con:
        return pd.read_sql_query("SELECT * FROM screenings WHERE user_id = ? ORDER BY created_at",
                                 con, params=(user_id or "guest",))


def _pdf_bytes(title, lines):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, rightMargin=18*mm, leftMargin=18*mm,
                            topMargin=18*mm, bottomMargin=18*mm)
    styles = getSampleStyleSheet()
    story = [Paragraph(title, styles["Title"]), Spacer(1, 8*mm)]
    for heading, value in lines:
        story.append(Paragraph(f"<b>{heading}</b>", styles["Heading3"]))
        story.append(Paragraph(str(value).replace("&","&amp;").replace("<","&lt;").replace(">","&gt;"), styles["BodyText"]))
        story.append(Spacer(1, 3*mm))
    story.append(Spacer(1, 5*mm))
    story.append(Paragraph("Educational model output only. Not a diagnosis or a substitute for professional medical care.",
                           styles["Italic"]))
    doc.build(story)
    return buf.getvalue()


def _assistant_reply(question, language):
    if is_emergency(question):  # safety message first: never wait for an AI answer
        return EMERGENCY_REPLY
    api_key = _secrets_get("OPENAI_API_KEY")
    if api_key:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=api_key)
            response = client.responses.create(
                model=_secrets_get("OPENAI_MODEL", "gpt-4.1-mini"),
                instructions=("You are an educational health information assistant. Do not diagnose, prescribe, "
                              "interpret emergencies as routine, or claim risk scores are probabilities. "
                              "Encourage clinician review for personal medical decisions. If emergency symptoms "
                              "are described, tell the user to contact local emergency services immediately. "
                              f"Reply in {language}."),
                input=question,
            )
            return response.output_text
        except Exception as exc:
            return f"AI service is not configured or is temporarily unavailable ({type(exc).__name__})."
    q = question.lower()
    faq = [
        (("diabetes", "blood sugar", "glucose"), "Diabetes is a condition involving high blood glucose. A clinician may use HbA1c, fasting glucose or an oral glucose tolerance test to assess it. A single app score cannot diagnose diabetes."),
        (("blood pressure", "hypertension"), "Blood pressure is recorded as systolic over diastolic pressure. Repeated measurements with a validated cuff and clinical assessment are more useful than one reading."),
        (("heart", "chest pain"), "Heart symptoms need clinical assessment. New or severe chest discomfort, breathlessness, fainting or sweating can be an emergency; seek urgent help rather than relying on this assistant."),
        (("bmi", "weight"), "BMI is a screening measure based on height and weight. It does not directly measure body fat or diagnose disease, and should be interpreted in context."),
    ]
    for terms, answer in faq:
        if any(t in q for t in terms):
            return answer
    return ("I can provide general information about diabetes, blood pressure, heart health and BMI. "
            "For personal symptoms, test interpretation or treatment decisions, please consult a qualified clinician. "
            "Add OPENAI_API_KEY in Streamlit Secrets to enable the generative AI assistant.")


def render_advanced(DM, HM):
    st.markdown("---")
    st.header("HealthGuard AI · Advanced platform")
    st.caption("Your original diabetes and heart prediction workflow above is preserved. These are additional modules.")
    # Identity and authentication
    auth_tab, ocr_tab, assistant_tab, insights_tab, history_tab, trends_tab, voice_tab, emergency_tab, language_tab = st.tabs(
        ["👤 Account", "📄 Report OCR", "🤖 AI Assistant", "🧠 Model Insights",
         "🗂️ Health History & PDF", "📈 Trends", "🎙️ Voice", "🚨 Emergency", "🌐 Language"])

    with auth_tab:
        st.subheader("Account and profile")
        client = _supabase_client()
        if client is None:
            st.info("Guest mode is available. Configure SUPABASE_URL and SUPABASE_ANON_KEY in Streamlit Secrets to enable real account registration and login.")
            st.session_state.setdefault("hg_user_id", "guest")
            st.session_state.setdefault("hg_email", "Guest")
            st.write("Current session:", st.session_state["hg_email"])
            st.caption("Guest history is a demonstration only. Streamlit Community Cloud local files may be reset; use Supabase for durable private history.")
        else:
            if st.session_state.get("hg_user_id") == "guest" or not st.session_state.get("hg_user_id"):
                mode = st.radio("Choose", ["Sign in", "Create account"], horizontal=True)
                email = st.text_input("Email address", key="hg_auth_email")
                password = st.text_input("Password", type="password", key="hg_auth_password")
                if st.button(mode, key="hg_auth_submit"):
                    try:
                        result = (client.auth.sign_in_with_password({"email": email, "password": password})
                                  if mode == "Sign in" else
                                  client.auth.sign_up({"email": email, "password": password}))
                        user = getattr(result, "user", None)
                        if user:
                            st.session_state["hg_user_id"] = user.id
                            st.session_state["hg_email"] = user.email
                            st.success("Account action completed. If email confirmation is enabled, confirm your email and sign in.")
                            st.rerun()
                        else:
                            st.info("Check your email for confirmation, then sign in.")
                    except Exception as exc:
                        st.error(f"Authentication failed: {type(exc).__name__}. Check credentials and Supabase settings.")
            else:
                st.success(f"Signed in as {st.session_state.get('hg_email','user')}")
                if st.button("Sign out", key="hg_signout"):
                    try: client.auth.sign_out()
                    except Exception: pass
                    st.session_state["hg_user_id"] = "guest"
                    st.session_state["hg_email"] = "Guest"
                    st.rerun()
        st.markdown("#### Basic profile")
        with st.form("hg_profile_form"):
            display_name = st.text_input("Display name", value=st.session_state.get("hg_display_name", ""))
            profile_age = st.number_input("Age", min_value=1, max_value=120,
                                          value=int(st.session_state.get("hg_profile_age", 18)))
            profile_sex = st.selectbox("Sex (optional)", ["Prefer not to say", "Female", "Male", "Other"],
                                       index=["Prefer not to say", "Female", "Male", "Other"].index(
                                           st.session_state.get("hg_profile_sex", "Prefer not to say")))
            profile_language = st.selectbox("Preferred language", ["English", "Kannada", "Hindi"],
                                            index=["English", "Kannada", "Hindi"].index(
                                                st.session_state.get("hg_profile_language", "English")))
            profile_saved = st.form_submit_button("Save profile")
        if profile_saved:
            st.session_state["hg_display_name"] = display_name
            st.session_state["hg_profile_age"] = int(profile_age)
            st.session_state["hg_profile_sex"] = profile_sex
            st.session_state["hg_profile_language"] = profile_language
            st.success("Profile saved for this session.")
        st.caption("Profile fields currently remain in session state; add a protected profiles table before treating them as durable account records. Use a unique password and do not enter another person's health information without permission.")

    with ocr_tab:
        st.subheader("Upload a medical report")
        st.write("Upload a PDF, PNG or JPG. Extracted values are suggestions only; verify every value against the original report.")
        upload = st.file_uploader("Choose a lab report", type=["pdf", "png", "jpg", "jpeg"], key="hg_report")
        if upload:
            raw = upload.getvalue()
            extracted = ""
            try:
                if upload.name.lower().endswith(".pdf"):
                    import fitz
                    doc = fitz.open(stream=raw, filetype="pdf")
                    extracted = "\n".join(page.get_text() for page in doc)
                    if not extracted.strip():
                        st.warning("This PDF appears to be scanned. Install/configure OCR support or upload a clear image.")
                else:
                    from PIL import Image
                    import pytesseract
                    extracted = pytesseract.image_to_string(Image.open(io.BytesIO(raw)))
            except Exception as exc:
                st.error(f"Could not extract text ({type(exc).__name__}). Text PDFs work without image OCR; scanned images need Tesseract.")
            st.text_area("Extracted text — review before using", extracted, height=220, key="hg_ocr_text")
            if extracted:
                candidates = {}
                patterns = {
                    "Fasting glucose (mg/dL)": r"(?:fasting\s+)?(?:blood\s+)?glucose[^0-9]{0,30}(\d{2,3}(?:\.\d+)?)",
                    "HbA1c (%)": r"hba1c[^0-9]{0,20}(\d{1,2}(?:\.\d+)?)",
                    "Total cholesterol (mg/dL)": r"(?:total\s+)?cholesterol[^0-9]{0,30}(\d{2,3}(?:\.\d+)?)",
                    "Systolic BP (mmHg)": r"(?:systolic|blood pressure)[^0-9]{0,20}(\d{2,3})\s*/",
                }
                for label, pattern in patterns.items():
                    match = re.search(pattern, extracted, flags=re.I)
                    if match: candidates[label] = float(match.group(1))
                if candidates:
                    st.write("Possible values found (not yet connected to model inputs):")
                    st.dataframe(pd.DataFrame(candidates.items(), columns=["Measurement", "Candidate value"]), hide_index=True)
                st.warning("OCR does not reliably identify units, dates, reference ranges or patient identity. Confirm values manually; HbA1c is not an input to the current models.")

    with assistant_tab:
        st.subheader("AI Health Assistant")
        lang = st.selectbox("Reply language", ["English", "Kannada", "Hindi"], key="hg_assistant_lang")
        question = st.text_area("Ask a general health question", placeholder="e.g. What is the difference between fasting glucose and HbA1c?", key="hg_question")
        if st.button("Ask assistant", type="primary", key="hg_ask") and question.strip():
            with st.spinner("Preparing educational information..."):
                answer = _assistant_reply(question.strip(), lang)
            st.session_state["hg_last_answer"] = answer
        if st.session_state.get("hg_last_answer"):
            st.markdown(st.session_state["hg_last_answer"])
        st.caption("General education only; not a diagnosis. AI responses may be incomplete. No emergency should be assessed through chat. "
                   "If the AI service is on, your question is sent to the AI provider, so do not type personal details.")

    with insights_tab:
        st.subheader("Model performance and explainability")
        for title, entry in [("Diabetes Random Forest", DM), ("Heart disease Random Forest", HM)]:
            st.markdown(f"### {title}")
            metrics = entry.get("metrics", {})
            cols = st.columns(min(3, len(metrics)))
            for i, (name, value) in enumerate(metrics.items()):
                cols[i % len(cols)].metric(name, f"{value:.1%}")
            tn, fp, fn, tp = entry["cm"]
            if entry.get("compare"):
                st.write("Model comparison · 5-fold cross-validation (the app uses the Random Forest)")
                st.dataframe((pd.DataFrame(entry["compare"]).set_index("Model") * 100).round(1), use_container_width=True)
                st.caption("Values are percentages.")
            st.write("Confusion matrix · rows = actual, columns = predicted")
            st.dataframe(pd.DataFrame([[tn, fp], [fn, tp]], index=["Actual negative", "Actual positive"],
                                      columns=["Predicted negative", "Predicted positive"]))
            imp = entry.get("importance")
            if imp is not None:
                chart = imp.sort_values(ascending=True).tail(10).rename(index=lambda x: str(x))
                st.bar_chart(chart)
            st.caption(f"Evaluation set: {entry.get('n_test','?')} held-out records from {entry.get('n','?')} dataset rows. These metrics describe this dataset split, not guaranteed real-world performance.")
        st.info("Feature importance describes model reliance, not causation. Validate models on representative external data before clinical use.")

    with history_tab:
        st.subheader("Health history and downloadable report")
        st.caption("Save the current screening only after you have run a prediction above.")
        user_id = st.session_state.get("hg_user_id", "guest")
        saved = st.session_state.get("saved")
        latest = st.session_state.get("hg_latest_record")
        if saved and latest is None:
            st.info("The existing prediction view does not expose all computed result variables to this module yet. Use the Save screening button after your next assessment integration, or import verified history records.")
        if latest and st.button("Save latest screening", key="hg_save"):
            try:
                mode = _save_history(latest, user_id)
                st.success("Saved to " + ("Supabase" if mode == "cloud" else "local demo history") + ".")
            except Exception as exc:
                st.error(f"Could not save record ({type(exc).__name__}).")
        history = _load_history(user_id)
        if not history.empty:
            st.dataframe(history, use_container_width=True, hide_index=True)
            last = history.iloc[-1].to_dict()
            report_lines = [(k.replace("_", " ").title(), v) for k, v in last.items()
                            if k not in ("id", "user_id")]
            st.download_button("Download latest screening PDF",
                               _pdf_bytes("HealthGuard AI · Screening Summary", report_lines),
                               file_name="healthguard_screening_summary.pdf", mime="application/pdf")
        else:
            st.info("No saved screening records yet.")

    with trends_tab:
        st.subheader("Health trend analysis")
        history = _load_history(st.session_state.get("hg_user_id", "guest"))
        if history.empty or len(history) < 2:
            st.info("At least two dated, saved assessments are needed to display trends.")
        else:
            history["created_at"] = pd.to_datetime(history["created_at"], errors="coerce")
            st.line_chart(history.set_index("created_at")[["bmi", "systolic", "diastolic", "glucose", "cholesterol"]].apply(pd.to_numeric, errors="coerce"))
            st.line_chart(history.set_index("created_at")[["diabetes_score", "heart_score"]].apply(pd.to_numeric, errors="coerce"))
            st.caption("Trends show recorded measurements and model outputs; changes do not establish disease progression or treatment effect.")

    with voice_tab:
        st.subheader("Voice input")
        st.write("Record a short voice note or dictate a question. Transcription requires a configured speech-to-text API.")
        audio = st.audio_input("Record voice")
        if audio:
            st.audio(audio)
            api_key = _secrets_get("OPENAI_API_KEY")
            if api_key and st.button("Transcribe recording", key="hg_transcribe"):
                try:
                    from openai import OpenAI
                    client = OpenAI(api_key=api_key)
                    transcript = client.audio.transcriptions.create(model="gpt-4o-mini-transcribe", file=("voice.wav", audio.getvalue(), "audio/wav"))
                    st.text_area("Transcript — edit before using", transcript.text, height=120)
                except Exception as exc:
                    st.error(f"Transcription unavailable ({type(exc).__name__}).")
            elif not api_key:
                st.info("Add OPENAI_API_KEY in Streamlit Secrets to enable automatic transcription. Browser speech recognition is not enabled in this deployment.")

    with emergency_tab:
        st.subheader("Emergency guidance")
        st.error("If you think someone may be having a medical emergency, do not wait for this app or its AI assistant.")
        st.markdown("""
**Call India's emergency number 112 or seek emergency medical care immediately** for warning signs such as:
- Chest pressure, squeezing or pain, especially with sweating, nausea or breathlessness
- Sudden severe difficulty breathing, collapse or fainting
- Sudden face drooping, arm weakness, speech difficulty, confusion or loss of balance
- Unresponsiveness or seizure

Do not drive yourself if you may be having a serious emergency. Follow the emergency operator's instructions.
""")
        st.caption("This list is not exhaustive and cannot determine whether a symptom is safe.")

    with language_tab:
        st.subheader("Language support")
        choice = st.selectbox("Choose interface language", ["English", "ಕನ್ನಡ (Kannada)", "हिन्दी (Hindi)"], key="hg_language")
        translations = {
            "English": ("Health Risk Assessment", "Check my risk", "Your results", "Not a medical diagnosis"),
            "ಕನ್ನಡ (Kannada)": ("ಆರೋಗ್ಯ ಅಪಾಯ ಮೌಲ್ಯಮಾಪನ", "ನನ್ನ ಅಪಾಯ ಪರಿಶೀಲಿಸಿ", "ನಿಮ್ಮ ಫಲಿತಾಂಶಗಳು", "ಇದು ವೈದ್ಯಕೀಯ ರೋಗನಿರ್ಣಯವಲ್ಲ"),
            "हिन्दी (Hindi)": ("स्वास्थ्य जोखिम मूल्यांकन", "मेरा जोखिम जांचें", "आपके परिणाम", "यह चिकित्सा निदान नहीं है"),
        }
        labels = translations[choice]
        st.success("Preview")
        st.write({"Assessment": labels[0], "Action": labels[1], "Results": labels[2], "Disclaimer": labels[3]})
        st.warning("This is a language preview for core labels. Full translation of all form labels, help text, nutrition content and dynamic reports needs a complete reviewed translation catalogue.")
