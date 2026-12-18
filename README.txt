KANNADA / HINDI FIX  (3 steps, about 1 minute)

1. Put kn_hi.py and apply_patch.py in the SAME folder as your app.py (your GitHub repo root).
2. In that folder run:   python apply_patch.py
   (it edits app.py and saves a backup called app_backup_before_kannada.py)
3. Commit kn_hi.py and the new app.py to GitHub. Streamlit Cloud redeploys.

If you prefer to edit by hand, the patch does exactly 4 things in app.py:
  a) adds   from kn_hi import detect_lang, is_explain_request, localized_explanation   after the StandardScaler import
  b) in the ctx dictionary, changes both   {"input": FRIENDLY[k], "points": round(d * 100)}
     to   {"input": FRIENDLY[k], "key": k, "points": round(d * 100)}
  c) in offline_answer(), replaces the 4-line "hindi / kannada / translate" prefix block with:
        lang = detect_lang(question)
        if lang and is_explain_request(q):
            return localized_explanation(R, lang)
        prefix = ("Kannada and Hindi are available offline only for 'explain my results'. "
                  "Turn on the online AI assistant for other answers in that language.\n\n") if lang else ""
  d) replaces answer_question() so a failed online AI shows "(online AI failed: ...)" under the answer.

Notes
- The Kannada and Hindi wording is a first draft. Ask a Kannada speaker to read it once before you present.
- Offline, only "explain my results" is translated. Free questions in Kannada (for example "what if my BMI were 24")
  need the online AI: set ANTHROPIC_API_KEY in Streamlit Secrets and tick the consent box above the chat.
