"""Kannada and Hindi explanation of the user's results that works OFFLINE (no AI, no internet).
Draft wording: please have a native speaker check the medical terms before you present."""
import re

LANG_WORDS = {"kn": ("kannada", "ಕನ್ನಡ"), "hi": ("hindi", "हिंदी", "हिन्दी")}
EXPLAIN_WORDS = ("explain", "result", "score", "mean", "understand", "summary", "why", "simple", "tell me", "ವಿವರ", "ಫಲಿತಾಂಶ", "समझ", "परिणाम", "बताओ", "बताइए")

T = {
    "kn": {
        "title": "ನಿಮ್ಮ ಫಲಿತಾಂಶಗಳ ವಿವರಣೆ",
        "Diabetes": "ಮಧುಮೇಹ", "Heart": "ಹೃದ್ರೋಗ",
        "line": "**{name}:** 100 ರಲ್ಲಿ {score} ({cat} ಅಪಾಯ). ಸಂಭವನೀಯ ವ್ಯಾಪ್ತಿ {lo} ರಿಂದ {hi}. {meaning}",
        "infl": "ಪ್ರಮುಖವಾಗಿ ಪ್ರಭಾವ ಬೀರಿದ ಅಂಶಗಳು: {items}.",
        "no_infl": "ಯಾವುದೇ ಒಂದು ಅಂಶ ವಿಶೇಷವಾಗಿ ಎದ್ದು ಕಾಣುತ್ತಿಲ್ಲ.",
        "pts": "ಅಂಕ",
        "legend": "(+ ಎಂದರೆ ಅಂಕವನ್ನು ಹೆಚ್ಚಿಸಿದೆ, − ಎಂದರೆ ಕಡಿಮೆ ಮಾಡಿದೆ)",
        "tip": "ಸಲಹೆ: {tip}",
        "typical": "ಈ ಅಂಶಗಳಿಗೆ ನಿಮ್ಮ ಸ್ವಂತ ಅಳತೆಯ ಬದಲು ಸಾಮಾನ್ಯ (ಮಧ್ಯಮ) ಮೌಲ್ಯಗಳನ್ನು ಬಳಸಲಾಗಿದೆ: {items}. ಆದ್ದರಿಂದ ಇದನ್ನು ಅಂದಾಜು ಮಾರ್ಗದರ್ಶಿಯಾಗಿ ಮಾತ್ರ ಪರಿಗಣಿಸಿ.",
        "disclaimer": "ಇವು ಮಾದರಿಯ ಅಂಕಗಳು, ರೋಗನಿರ್ಣಯವಲ್ಲ. ದಯವಿಟ್ಟು ನಿಮ್ಮ ಫಲಿತಾಂಶಗಳ ಬಗ್ಗೆ ವೈದ್ಯರೊಂದಿಗೆ ಮಾತನಾಡಿ.",
        "emergency": "ಎದೆ ನೋವು, ಉಸಿರಾಟದ ತೊಂದರೆ ಅಥವಾ ಮೂರ್ಛೆ ಇದ್ದರೆ ತಕ್ಷಣ 112 ಗೆ ಕರೆ ಮಾಡಿ.",
        "cat": {"Low": "ಕಡಿಮೆ", "Moderate": "ಮಧ್ಯಮ", "High": "ಹೆಚ್ಚು"},
        "meaning": {"Low": "ನೀವು ನೀಡಿದ ವಿವರಗಳಲ್ಲಿ ಅಪಾಯದ ಸೂಚನೆಗಳು ಕಡಿಮೆ ಕಂಡುಬಂದಿವೆ.",
                    "Moderate": "ಕೆಲವು ಅಪಾಯದ ಸೂಚನೆಗಳು ಕಂಡುಬಂದಿವೆ. ಗಮನದಲ್ಲಿಟ್ಟುಕೊಳ್ಳಿ.",
                    "High": "ಹಲವು ಅಪಾಯದ ಸೂಚನೆಗಳು ಕಂಡುಬಂದಿವೆ. ವೈದ್ಯಕೀಯ ತಪಾಸಣೆ ಮಾಡಿಸಿಕೊಳ್ಳುವುದು ಸೂಕ್ತ."},
        "tips": {"diabetes": {"Low": "ಸಮತೋಲಿತ ಆಹಾರ ಸೇವಿಸಿ ಮತ್ತು ಚುರುಕಾಗಿರಿ.",
                              "Moderate": "ಸಿಹಿ ಪಾನೀಯಗಳನ್ನು ಕಡಿಮೆ ಮಾಡಿ, ಪ್ರತಿದಿನ ನಡೆಯಿರಿ ಮತ್ತು ಕೆಲವು ತಿಂಗಳ ನಂತರ ರಕ್ತದ ಸಕ್ಕರೆಯನ್ನು ಮತ್ತೆ ಪರೀಕ್ಷಿಸಿ.",
                              "High": "ದಯವಿಟ್ಟು ಉಪವಾಸದ ರಕ್ತದ ಸಕ್ಕರೆ ಅಥವಾ HbA1c ಪರೀಕ್ಷೆ ಮಾಡಿಸಿ ಮತ್ತು ವೈದ್ಯರೊಂದಿಗೆ ಮಾತನಾಡಿ."},
                 "heart": {"Low": "ವ್ಯಾಯಾಮ ಮುಂದುವರಿಸಿ ಮತ್ತು ಧೂಮಪಾನ ತಪ್ಪಿಸಿ.",
                           "Moderate": "ರಕ್ತದೊತ್ತಡ ಮತ್ತು ಕೊಲೆಸ್ಟ್ರಾಲ್ ಮೇಲೆ ಗಮನವಿಡಿ ಮತ್ತು ನಿಯಮಿತ ವ್ಯಾಯಾಮ ಸೇರಿಸಿ.",
                           "High": "ದಯವಿಟ್ಟು ವೈದ್ಯರನ್ನು ಭೇಟಿಯಾಗಿ; ಇಸಿಜಿ ಮತ್ತು ಕೊಲೆಸ್ಟ್ರಾಲ್ ಪರೀಕ್ಷೆಯ ಬಗ್ಗೆ ಯೋಚಿಸಿ."}},
        "names": {"Pregnancies": "ಗರ್ಭಧಾರಣೆಗಳು", "Glucose": "ರಕ್ತದ ಗ್ಲೂಕೋಸ್ (2 ಗಂಟೆಯ ಪರೀಕ್ಷೆ)", "BloodPressure": "ರಕ್ತದೊತ್ತಡ (ಕೆಳಗಿನ ಸಂಖ್ಯೆ)",
                  "SkinThickness": "ಚರ್ಮದ ಮಡಿಕೆಯ ದಪ್ಪ", "Insulin": "ಇನ್ಸುಲಿನ್ ಮಟ್ಟ", "BMI": "ಬಿಎಂಐ",
                  "DiabetesPedigreeFunction": "ಕುಟುಂಬ ಇತಿಹಾಸದ ಅಂಕ", "Age": "ವಯಸ್ಸು", "age": "ವಯಸ್ಸು", "sex": "ಲಿಂಗ",
                  "chest_pain_type": "ಎದೆ ನೋವು", "resting_bp": "ರಕ್ತದೊತ್ತಡ (ಮೇಲಿನ ಸಂಖ್ಯೆ)", "cholesterol": "ಕೊಲೆಸ್ಟ್ರಾಲ್",
                  "fasting_blood_sugar": "ಉಪವಾಸದ ರಕ್ತದ ಸಕ್ಕರೆ", "resting_ecg": "ವಿಶ್ರಾಂತಿಯ ಇಸಿಜಿ", "max_heart_rate": "ಗರಿಷ್ಠ ಹೃದಯ ಬಡಿತ",
                  "exercise_angina": "ವ್ಯಾಯಾಮದಲ್ಲಿ ಎದೆ ನೋವು", "oldpeak": "ಎಸ್‌ಟಿ ಡಿಪ್ರೆಷನ್", "slope": "ಎಸ್‌ಟಿ ಇಳಿಜಾರು",
                  "num_major_vessels": "ಪ್ರಮುಖ ರಕ್ತನಾಳಗಳು", "thalassemia": "ಥಲಸ್ಸೀಮಿಯಾ"},
        "assumed": {"blood glucose from a glucose tolerance test": "ಗ್ಲೂಕೋಸ್ ಟಾಲರೆನ್ಸ್ ಪರೀಕ್ಷೆಯ ರಕ್ತದ ಗ್ಲೂಕೋಸ್",
                    "blood pressure (top number)": "ರಕ್ತದೊತ್ತಡ (ಮೇಲಿನ ಸಂಖ್ಯೆ)", "blood pressure (bottom number)": "ರಕ್ತದೊತ್ತಡ (ಕೆಳಗಿನ ಸಂಖ್ಯೆ)",
                    "cholesterol": "ಕೊಲೆಸ್ಟ್ರಾಲ್", "fasting blood sugar": "ಉಪವಾಸದ ರಕ್ತದ ಸಕ್ಕರೆ", "insulin level": "ಇನ್ಸುಲಿನ್ ಮಟ್ಟ",
                    "skin fold thickness": "ಚರ್ಮದ ಮಡಿಕೆಯ ದಪ್ಪ", "family history score": "ಕುಟುಂಬ ಇತಿಹಾಸದ ಅಂಕ",
                    "highest exercise heart rate": "ವ್ಯಾಯಾಮದಲ್ಲಿ ಗರಿಷ್ಠ ಹೃದಯ ಬಡಿತ", "ST depression": "ಎಸ್‌ಟಿ ಡಿಪ್ರೆಷನ್",
                    "resting ECG": "ವಿಶ್ರಾಂತಿಯ ಇಸಿಜಿ", "exercise ECG slope": "ವ್ಯಾಯಾಮ ಇಸಿಜಿ ಇಳಿಜಾರು",
                    "blocked vessels on scan": "ಸ್ಕ್ಯಾನ್‌ನಲ್ಲಿ ಕಂಡ ಅಡಚಣೆಯ ರಕ್ತನಾಳಗಳು", "thalassemia test": "ಥಲಸ್ಸೀಮಿಯಾ ಪರೀಕ್ಷೆ"},
    },
    "hi": {
        "title": "आपके परिणामों की व्याख्या",
        "Diabetes": "मधुमेह", "Heart": "हृदय रोग",
        "line": "**{name}:** 100 में से {score} ({cat} जोखिम)। संभावित सीमा {lo} से {hi}। {meaning}",
        "infl": "मुख्य रूप से प्रभाव डालने वाले कारक: {items}।",
        "no_infl": "कोई एक कारक खास तौर पर प्रभावी नहीं रहा।",
        "pts": "अंक",
        "legend": "(+ का अर्थ है स्कोर बढ़ाया, − का अर्थ है घटाया)",
        "tip": "सुझाव: {tip}",
        "typical": "इन कारकों के लिए आपकी अपनी माप के बजाय सामान्य (औसत) मान इस्तेमाल किए गए: {items}। इसलिए इसे केवल मोटा अनुमान समझें।",
        "disclaimer": "ये मॉडल के स्कोर हैं, निदान नहीं। कृपया अपने परिणामों के बारे में डॉक्टर से बात करें।",
        "emergency": "सीने में दर्द, सांस लेने में तकलीफ या बेहोशी हो तो तुरंत 112 पर कॉल करें।",
        "cat": {"Low": "कम", "Moderate": "मध्यम", "High": "उच्च"},
        "meaning": {"Low": "आपके दिए विवरण में जोखिम के संकेत कम मिले।",
                    "Moderate": "कुछ जोखिम संकेत मिले हैं। ध्यान रखें।",
                    "High": "कई जोखिम संकेत मिले हैं। जाँच कराने की सलाह है।"},
        "tips": {"diabetes": {"Low": "संतुलित आहार लें और सक्रिय रहें।",
                              "Moderate": "मीठे पेय कम करें, रोज़ टहलें और कुछ महीनों में ब्लड शुगर दोबारा जाँचें।",
                              "High": "कृपया फास्टिंग ब्लड शुगर या HbA1c जाँच कराएँ और डॉक्टर से बात करें।"},
                 "heart": {"Low": "व्यायाम जारी रखें और धूम्रपान से बचें।",
                           "Moderate": "ब्लड प्रेशर और कोलेस्ट्रॉल पर नज़र रखें और नियमित व्यायाम जोड़ें।",
                           "High": "कृपया डॉक्टर को दिखाएँ और ईसीजी व कोलेस्ट्रॉल जाँच पर विचार करें।"}},
        "names": {"Pregnancies": "गर्भधारण की संख्या", "Glucose": "रक्त ग्लूकोज़ (2 घंटे की जाँच)", "BloodPressure": "रक्तचाप (निचली संख्या)",
                  "SkinThickness": "त्वचा की तह की मोटाई", "Insulin": "इंसुलिन स्तर", "BMI": "बीएमआई",
                  "DiabetesPedigreeFunction": "पारिवारिक इतिहास स्कोर", "Age": "आयु", "age": "आयु", "sex": "लिंग",
                  "chest_pain_type": "सीने में दर्द", "resting_bp": "रक्तचाप (ऊपरी संख्या)", "cholesterol": "कोलेस्ट्रॉल",
                  "fasting_blood_sugar": "खाली पेट ब्लड शुगर", "resting_ecg": "आराम की स्थिति का ईसीजी", "max_heart_rate": "अधिकतम हृदय गति",
                  "exercise_angina": "व्यायाम में सीने का दर्द", "oldpeak": "एसटी डिप्रेशन", "slope": "एसटी ढलान",
                  "num_major_vessels": "प्रमुख रक्त वाहिकाएँ", "thalassemia": "थैलेसीमिया"},
        "assumed": {"blood glucose from a glucose tolerance test": "ग्लूकोज़ टॉलरेंस टेस्ट का रक्त ग्लूकोज़",
                    "blood pressure (top number)": "रक्तचाप (ऊपरी संख्या)", "blood pressure (bottom number)": "रक्तचाप (निचली संख्या)",
                    "cholesterol": "कोलेस्ट्रॉल", "fasting blood sugar": "खाली पेट ब्लड शुगर", "insulin level": "इंसुलिन स्तर",
                    "skin fold thickness": "त्वचा की तह की मोटाई", "family history score": "पारिवारिक इतिहास स्कोर",
                    "highest exercise heart rate": "व्यायाम में अधिकतम हृदय गति", "ST depression": "एसटी डिप्रेशन",
                    "resting ECG": "आराम की स्थिति का ईसीजी", "exercise ECG slope": "व्यायाम ईसीजी ढलान",
                    "blocked vessels on scan": "स्कैन में दिखी रुकावट वाली रक्त वाहिकाएँ", "thalassemia test": "थैलेसीमिया जाँच"},
    },
}


def detect_lang(text):
    t = (text or "").lower()
    for code, words in LANG_WORDS.items():
        if any(w in t or w in (text or "") for w in words):
            return code
    return None


def is_explain_request(text):
    t = (text or "").lower()
    return not t.strip() or any(w in t or w in (text or "") for w in EXPLAIN_WORDS)


def localized_explanation(R, lang):
    """R is the results dictionary the app already builds (scores, ranges, main influences, typical values)."""
    L = T[lang]
    out = [f"**{L['title']}**", ""]
    for key, disease, name in (("diabetes", "diabetes", L["Diabetes"]), ("heart_disease", "heart", L["Heart"])):
        r = R[key]
        cat = r["category"]
        out.append("- " + L["line"].format(name=name, score=r["score"], cat=L["cat"][cat], lo=r["likely_range"][0],
                                           hi=r["likely_range"][1], meaning=L["meaning"][cat]))
        items = [f"{L['names'].get(x.get('key'), x['input'])} ({x['points']:+d} {L['pts']})" for x in r["main_influences"][:3]]
        out.append("  " + (L["infl"].format(items=", ".join(items)) if items else L["no_infl"]))
        out.append("  " + L["tip"].format(tip=L["tips"][disease][cat]))
    out.append("")
    out.append(L["legend"])
    assumed = [L["assumed"].get(a, a) for a in R.get("typical_values_used_for", [])]
    if assumed:
        out += ["", L["typical"].format(items=", ".join(assumed))]
    out += ["", L["disclaimer"], L["emergency"]]
    return "\n".join(out)
