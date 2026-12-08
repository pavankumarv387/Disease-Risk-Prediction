"""Explain-my-result assistant.

Design rules (why it is built this way):
  * The language model NEVER produces a risk score. It must call a tool, and the tool runs YOUR trained
    Random Forest (the same predict() the app uses). The app also checks the answer: any "NN/100" number
    that did not come from the models is flagged.
  * Emergency words are checked BEFORE any API call and go straight to the safety message.
  * It only explains this app's own results. No diagnosis, no medicines or doses.
  * It is opt-in: nothing is sent to the AI provider unless the user ticks the consent box, and only the
    health values they entered are sent (no name, email or contact details).
"""
import json
import re

EMERGENCY_PATTERNS = [
    r"chest (pain|pressure|tight)", r"heart attack", r"can'?t breathe|cannot breathe|difficulty breathing|short(ness)? of breath",
    r"faint|unconscious|passed out|collapse", r"slurred speech|droop|one side.*(weak|numb)",
    r"\b(i|he|she|they|someone)\b.*\b(having|had|got|think).*\bstroke", r"seizure|convulsion",
    r"suicid|kill myself|end my life", r"severe bleeding|vomiting blood", r"hypoglyc|diabetic (coma|emergency)",
]
EMERGENCY_REPLY = ("**This could be an emergency.** Please call **112** (India's emergency number) or go to the nearest hospital "
                   "now. Do not wait for this app or a chatbot, and do not drive yourself if you feel unwell.")

FRIENDLY = {"Pregnancies": "pregnancies", "Glucose": "glucose tolerance test value", "BloodPressure": "bottom blood pressure",
            "SkinThickness": "skin fold thickness", "Insulin": "insulin level", "BMI": "BMI",
            "DiabetesPedigreeFunction": "family history score", "Age": "age", "age": "age", "sex": "sex",
            "chest_pain_type": "chest pain type", "resting_bp": "top blood pressure", "cholesterol": "cholesterol",
            "fasting_blood_sugar": "fasting blood sugar above 120", "resting_ecg": "resting ECG",
            "max_heart_rate": "highest exercise heart rate", "exercise_angina": "chest pain on exercise",
            "oldpeak": "ST depression", "slope": "exercise ECG slope", "num_major_vessels": "blocked vessels on scan",
            "thalassemia": "thalassemia test"}
LANG_NAME = {"English": "English", "Kannada": "Kannada", "Hindi": "Hindi"}
MAX_Q_CHARS, MAX_CALLS_PER_SESSION = 300, 10


def is_emergency(text):
    t = (text or "").lower()
    return any(re.search(p, t) for p in EMERGENCY_PATTERNS)


def _isnan(v):
    return v is None or v != v


def build_context(d_vals, h_vals, assumed, sex):
    """Plain-text description of what the user entered (no names or contact details)."""
    def fmt(vals):
        return "; ".join(f"{FRIENDLY.get(k, k)} = {v:g}" for k, v in vals.items() if not _isnan(v))
    return ("Values the user entered or that the app derived:\n"
            f"- Diabetes model inputs: {fmt(d_vals)}\n- Heart model inputs: {fmt(h_vals)} (sex coded 1 = male, 0 = female)\n"
            f"- Typical (median) values were used for: {', '.join(assumed) if assumed else 'nothing'}\n"
            f"- Sex: {sex}. The diabetes model was trained on records of women, so it may be less reliable for men.")


def instructions(lang):
    return (
        "You explain the results of a disease-risk SCREENING app to a layperson in India. "
        "Rules: (1) You must call get_risk_score for any score you mention, and quote it exactly as 'NN/100'. "
        "Never calculate, estimate or invent a score. Use get_top_drivers to explain what influenced a score. "
        "(2) Scores are model outputs from small datasets, not probabilities and not a diagnosis. "
        "(3) Never diagnose, never suggest medicines or doses. For personal decisions, say to see a doctor. "
        "(4) If the user describes possible emergency symptoms, tell them to call 112 now. "
        "(5) Only discuss this app's results and closely related general health education; politely decline other topics. "
        "(6) Mention if typical values were used instead of the user's own measurements. "
        f"(7) Use simple words, under 150 words, and reply in {LANG_NAME.get(lang, 'English')}.")


TOOLS = [
    {"type": "function", "name": "get_risk_score", "strict": False,
     "description": "Run the app's trained Random Forest for one disease on the user's inputs and return its score out of 100. "
                    "Optionally pass 'changes' for a what-if (feature name -> new numeric value).",
     "parameters": {"type": "object", "properties": {
         "disease": {"type": "string", "enum": ["diabetes", "heart"]},
         "changes": {"type": "object", "description": "Optional what-if values, e.g. {\"BMI\": 24.9}"}},
         "required": ["disease"]}},
    {"type": "function", "name": "get_top_drivers", "strict": False,
     "description": "Return which of the user's inputs push the score up or down most, in points out of 100.",
     "parameters": {"type": "object", "properties": {"disease": {"type": "string", "enum": ["diabetes", "heart"]}},
                    "required": ["disease"]}},
]


def make_tools(models, base_vals, predict, drivers, level_fn):
    """models: {'diabetes': DM, 'heart': HM}; base_vals: {'diabetes': d_vals, 'heart': h_vals}."""
    def get_risk_score(disease, changes=None):
        if disease not in models:
            return {"error": "disease must be 'diabetes' or 'heart'"}
        entry, vals, applied = models[disease], dict(base_vals[disease]), {}
        for k, v in (changes or {}).items():
            if k not in entry["features"] or k == "sex":
                return {"error": f"cannot change '{k}'. Allowed: {[f for f in entry['features'] if f != 'sex']}"}
            vals[k] = float(v)
            applied[k] = float(v)
        p = predict(entry, vals)
        return {"disease": disease, "score_out_of_100": round(p * 100), "level": level_fn(p), "what_if_changes": applied}

    def get_top_drivers(disease):
        if disease not in models:
            return {"error": "disease must be 'diabetes' or 'heart'"}
        entry, vals = models[disease], base_vals[disease]
        base = predict(entry, vals)
        return {"disease": disease, "drivers": [{"input": FRIENDLY.get(k, k), "points_out_of_100": round(d * 100)}
                                                for k, d in drivers(entry, vals, base)]}
    return {"get_risk_score": get_risk_score, "get_top_drivers": get_top_drivers}


def check_numbers(text, allowed):
    """Return any 'NN/100' (or 'NN out of 100') numbers in the answer that did not come from the models."""
    found = [int(n) for n in re.findall(r"(\d{1,3})\s*(?:/\s*100|out of 100)", text or "")]
    return sorted({n for n in found if n not in allowed})


def run_agent(client, model, lang, question, ctx_text, tools_impl, allowed, max_rounds=4):
    """Tool-calling loop (OpenAI Responses API). Returns {'text', 'tools_used', 'bad_numbers'}."""
    inp = [{"role": "user", "content": f"{ctx_text}\n\nUser question: {question}"}]
    used, allowed = [], set(allowed)
    for _ in range(max_rounds):
        resp = client.responses.create(model=model, instructions=instructions(lang), input=inp, tools=TOOLS)
        calls = [it for it in resp.output if getattr(it, "type", "") == "function_call"]
        if not calls:
            text = (resp.output_text or "").strip()
            return {"text": text, "tools_used": used, "bad_numbers": check_numbers(text, allowed)}
        inp += resp.output
        for c in calls:
            try:
                result = tools_impl[c.name](**json.loads(c.arguments or "{}"))
            except Exception as e:                       # bad arguments or unknown tool
                result = {"error": str(e)}
            if isinstance(result, dict) and "score_out_of_100" in result:
                allowed.add(int(result["score_out_of_100"]))
            used.append(c.name)
            inp.append({"type": "function_call_output", "call_id": c.call_id, "output": json.dumps(result)})
    return {"text": "", "tools_used": used, "bad_numbers": []}


def _arrow(delta):
    return f"+{delta}" if delta > 0 else str(delta)


def template_explanation(name, p, lvl, lo, hi, drv):
    """Offline, rule-based explanation for one disease (no AI, nothing leaves the app)."""
    ups = [f"{FRIENDLY.get(k, k)} ({_arrow(round(d * 100))} points)" for k, d in drv if d > 0]
    downs = [f"{FRIENDLY.get(k, k)} ({_arrow(round(d * 100))} points)" for k, d in drv if d < 0]
    s = f"<b>{name}: {round(p * 100)}/100 ({lvl}).</b> Likely range {round(lo * 100)} to {round(hi * 100)}. "
    s += ("Raising it most: " + ", ".join(ups) + ". ") if ups else "No single input is pushing it up strongly. "
    if downs:
        s += "Helping to keep it lower: " + ", ".join(downs) + ". "
    return s


# ------------------------------------------------------------------ Streamlit panel
def _secret(key, default=None):
    try:
        import streamlit as st
        return st.secrets.get(key, default)
    except Exception:
        return default


def render_explain(tools_impl, ctx_text, allowed, offline_text):
    import streamlit as st
    st.markdown('<div class="section-title">Explain my result</div>'
                '<div class="section-sub">A plain-language explanation of the scores above.</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="panel"><b>Quick explanation (no AI, nothing leaves this app)</b><p>{offline_text}</p></div>',
                unsafe_allow_html=True)
    api_key = _secret("OPENAI_API_KEY")
    if not api_key:
        st.caption("Optional: the app owner can add OPENAI_API_KEY in Streamlit Secrets to enable AI follow-up questions.")
        return
    with st.expander("💬 Ask the AI to explain or answer a follow-up"):
        st.markdown('<div class="help">The AI cannot invent scores: it asks the same Random Forest models this app uses. '
                    'It will not diagnose or suggest medicines.</div>', unsafe_allow_html=True)
        agree = st.checkbox("I agree to send the health values I entered (no name or contact details) and my question to "
                            "OpenAI to get this explanation.", key="ex_consent")
        lang = st.selectbox("Reply language", ["English", "Kannada", "Hindi"], key="ex_lang")
        q = st.text_input("Your question", value="Explain my results in simple words.", max_chars=MAX_Q_CHARS, key="ex_q")
        if st.button("Explain with AI", disabled=not agree, key="ex_go"):
            if is_emergency(q):
                st.session_state["ex_out"] = {"emergency": True}
            elif st.session_state.get("ex_count", 0) >= MAX_CALLS_PER_SESSION:
                st.session_state["ex_out"] = {"error": "Limit reached for this session. Please use the quick explanation above."}
            else:
                st.session_state["ex_count"] = st.session_state.get("ex_count", 0) + 1
                try:
                    from openai import OpenAI
                    with st.spinner("Asking the models and writing the explanation..."):
                        out = run_agent(OpenAI(api_key=api_key), _secret("OPENAI_MODEL", "gpt-4.1-mini"), lang, q, ctx_text,
                                        tools_impl, allowed)
                    st.session_state["ex_out"] = out
                except Exception as e:
                    st.session_state["ex_out"] = {"error": f"The AI service is unavailable ({type(e).__name__}). The quick explanation above still applies."}
        out = st.session_state.get("ex_out")
        if out:
            if out.get("emergency"):
                st.error(EMERGENCY_REPLY)
            elif out.get("error"):
                st.warning(out["error"])
            elif not out.get("text"):
                st.warning("The AI did not return an answer. Please try again.")
            else:
                st.markdown(out["text"])
                if out["bad_numbers"]:
                    st.warning("This answer mentions " + ", ".join(f"{n}/100" for n in out["bad_numbers"]) +
                               ", which did not come from the models. Trust the score cards above, not this number.")
                st.caption("Scores in this explanation come from the Random Forest models via: " +
                           (", ".join(sorted(set(out["tools_used"]))) or "no tool call (check the cards above)") +
                           ". AI explanations can be incomplete. This is not medical advice.")
