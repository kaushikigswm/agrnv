import streamlit as st
import pandas as pd
import numpy as np
import re
import html
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# -----------------------------------------------------------------------------
# 1. PAGE CONFIG
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="RepuGuard | AI Email Security",
    page_icon="🛡️",
    layout="wide"
)

# -----------------------------------------------------------------------------
# 2. CUSTOM CSS (Dashboard Style)
# -----------------------------------------------------------------------------
st.markdown("""
<style>
.stApp {
    background-color: #0e1117;
    color: white;
}
.highlight-red {
    background-color: #ff4b4b;
    color: white;
    padding: 2px 4px;
    border-radius: 4px;
}
.highlight-yellow {
    background-color: #ffa500;
    color: black;
    padding: 2px 4px;
    border-radius: 4px;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 3. KEYWORDS
# -----------------------------------------------------------------------------
HIGH_RISK_KEYWORDS = ["urgent", "winner", "money", "free", "click here", "bank",
                      "password", "verify", "irs", "bitcoin", "limited time", "act now"]

MEDIUM_RISK_KEYWORDS = ["meeting", "project", "update", "deadline",
                        "schedule", "invoice", "review"]

# -----------------------------------------------------------------------------
# 4. TRAIN MODEL (Synthetic)
# -----------------------------------------------------------------------------
@st.cache_resource
def train_model():
    data = {
        "text": [
            "Urgent click here now",
            "Schedule a meeting tomorrow",
            "You won free money",
            "Please review the report",
            "Verify your password immediately",
            "Team meeting update",
            "Make money fast click here",
            "See the project schedule",
            "IRS payment required immediately",
            "Thanks and regards"
        ] * 20,
        "label": [1,0,1,0,1,0,1,0,1,0] * 20
    }

    df = pd.DataFrame(data)

    vectorizer = TfidfVectorizer(stop_words='english')
    X = vectorizer.fit_transform(df["text"])
    y = df["label"]

    model = LogisticRegression()
    model.fit(X, y)

    return vectorizer, model

vectorizer, model = train_model()

# -----------------------------------------------------------------------------
# 5. ANALYSIS FUNCTION
# -----------------------------------------------------------------------------
def analyze_email(text):

    text_vec = vectorizer.transform([text])
    spam_prob = model.predict_proba(text_vec)[0][1]

    links = re.findall(r'http[s]?://\\S+', text)
    link_count = len(links)

    caps_count = len(re.findall(r'[A-Z]', text))
    total_chars = len(text.replace(" ", ""))
    caps_ratio = (caps_count / total_chars) if total_chars > 0 else 0

    found_high = [w for w in HIGH_RISK_KEYWORDS if w in text.lower()]
    found_medium = [w for w in MEDIUM_RISK_KEYWORDS if w in text.lower()]

    score = 100
    score -= spam_prob * 50
    score -= link_count * 5
    score -= len(found_high) * 10
    score -= len(found_medium) * 3
    if caps_ratio > 0.2:
        score -= 10

    score = max(0, min(100, score))

    if score < 40:
        risk = "High"
    elif score < 70:
        risk = "Medium"
    else:
        risk = "Low"

    heatmap = html.escape(text)

    for word in found_high:
        heatmap = re.sub(word, f"<span class='highlight-red'>{word}</span>", heatmap, flags=re.IGNORECASE)

    for word in found_medium:
        heatmap = re.sub(word, f"<span class='highlight-yellow'>{word}</span>", heatmap, flags=re.IGNORECASE)

    return {
        "score": int(score),
        "risk": risk,
        "spam_prob": round(spam_prob * 100, 2),
        "links": link_count,
        "caps_ratio": round(caps_ratio * 100, 2),
        "heatmap": heatmap
    }

# -----------------------------------------------------------------------------
# 6. UI
# -----------------------------------------------------------------------------
st.title("🛡️ RepuGuard – AI Email Reputation Analyzer")

email_text = st.text_area("Paste Email Content Here")

if st.button("Analyze Email"):

    if email_text.strip() == "":
        st.warning("Please paste email content.")
    else:
        result = analyze_email(email_text)

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Reputation Score", f"{result['score']}/100")

        with col2:
            st.metric("Spam Probability", f"{result['spam_prob']}%")

        with col3:
            st.metric("Blacklist Risk", result["risk"])

        st.subheader("📊 Risk Breakdown")
        st.write(f"Links Found: {result['links']}")
        st.write(f"Capital Letters: {result['caps_ratio']}%")

        st.subheader("🧠 Highlighted Risk Words")
        st.markdown(result["heatmap"], unsafe_allow_html=True)
        
        