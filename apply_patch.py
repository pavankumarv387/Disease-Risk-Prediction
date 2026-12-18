"""Run once next to your app.py:   python apply_patch.py
It adds real Kannada/Hindi explanations to the offline helper and makes the assistant say when the online AI failed.
A backup is saved as app_backup_before_kannada.py."""
import shutil
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "app.py"
src = open(path, encoding="utf8", newline="").read().replace("\r\n", "\n")
shutil.copy(path, "app_backup_before_kannada.py")


def swap(old, new, count=1):
    global src
    found = src.count(old)
    assert found == count, f"Could not find the expected code ({found} matches, wanted {count}):\n{old[:90]}"
    src = src.replace(old, new)


# 1. import the new module
swap("from sklearn.preprocessing import StandardScaler\n",
     "from sklearn.preprocessing import StandardScaler\n\nfrom kn_hi import detect_lang, is_explain_request, localized_explanation\n")

# 2. results sent to the assistant now carry the input key, so names can be translated
swap('{"input": FRIENDLY[k], "points": round(d * 100)}', '{"input": FRIENDLY[k], "key": k, "points": round(d * 100)}', count=2)

# 3. offline helper: answer in Kannada or Hindi instead of saying "translation needs online AI"
swap('''    if any(w in q for w in ("hindi", "kannada", "translate")):
        prefix = "Translation needs the online AI assistant, so here is the explanation in English.\\n\\n"
    else:
        prefix = ""
''', '''    lang = detect_lang(question)
    if lang and is_explain_request(q):
        return localized_explanation(R, lang)  # Kannada or Hindi, works offline
    prefix = ("Kannada and Hindi are available offline only for 'explain my results'. "
              "Turn on the online AI assistant for other answers in that language.\\n\\n") if lang else ""
''')

# 4. tell the user when the online AI was requested but failed
start = src.index("def answer_question(")
end_marker = '    return offline_answer(q, ctx), "offline helper"\n'
end = src.index(end_marker, start) + len(end_marker)
src = src[:start] + '''def answer_question(q, history, ctx, api_key, model, use_cloud):
    """Try online AI, then a local AI, then the built-in helper, so the assistant works with or without internet."""
    hist = [{"role": m["role"], "content": m["content"]} for m in history]
    note = ""
    if use_cloud and api_key:
        try:
            return run_agent(q, hist, ctx, api_key, model), "online AI"
        except Exception as e:
            note = f" (online AI failed: {type(e).__name__})"
    try:
        return run_local(q, hist, ctx), "local AI" + note
    except Exception:
        pass
    return offline_answer(q, ctx), "offline helper" + note
''' + src[end:]

open(path, "w", encoding="utf8", newline="").write(src)
print("Done. Backup saved as app_backup_before_kannada.py. Now run: streamlit run app.py")
