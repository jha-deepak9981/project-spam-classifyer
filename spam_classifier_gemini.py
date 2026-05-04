"""
Project 5.1 — Email Spam Classifier using Gemini
Module 5: Machine Learning Fundamentals

How to run:
    pip install google-generativeai python-dotenv streamlit
    streamlit run spam_classifier_gemini.py

Put your Gemini key in .env:
    GEMINI_API_KEY=AI...
"""

import streamlit as st
import google.generativeai as genai
import os, json, time
from dotenv import load_dotenv

load_dotenv()

# ── PAGE CONFIG ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="Spam Classifier — Module 5",
    page_icon="📧",
    layout="wide"
)

# ── API SETUP ─────────────────────────────────────────────────────────
# Priority: Streamlit secrets (cloud) → OS env var / .env (local) → sidebar input
api_key = st.secrets.get("GEMINI_API_KEY", os.environ.get("GEMINI_API_KEY", ""))

with st.sidebar:
    st.markdown("### 🔑 API Key")
    if api_key:
        st.success("API key loaded from environment.")
    else:
        api_key = st.text_input(
            "Gemini API Key",
            type="password",
            placeholder="AIzaSy...",
            help="Set GEMINI_API_KEY in your .env (local) or Streamlit Secrets (cloud)."
        )
    st.markdown("---")

if not api_key:
    st.error("GEMINI_API_KEY not found. Add it to your .env file (local) or Streamlit Secrets (cloud).")
    st.stop()

genai.configure(api_key=api_key)
model = genai.GenerativeModel("gemini-pro-latest")

# ── HELPER: CLASSIFY ONE EMAIL ────────────────────────────────────────
def classify_email(email_text: str) -> dict:
    """
    Send one email to Gemini and ask it to classify spam vs legitimate.
    Returns a dict with: label, confidence, reason, suspicious_words
    """
    prompt = f"""You are an expert email spam classifier.

Analyse the email below and respond with ONLY valid JSON (no markdown, no explanation outside the JSON).

Email to classify:
\"\"\"
{email_text}
\"\"\"

Respond with this exact JSON structure:
{{
  "label": "SPAM" or "LEGITIMATE",
  "confidence": a number from 0 to 100 (your confidence percentage),
  "reason": "one clear sentence explaining WHY this is spam or legitimate",
  "suspicious_words": ["list", "of", "words", "that", "raised", "flags"],
  "ml_concept": "one sentence connecting this classification to an ML concept from Module 5"
}}"""

    response = model.generate_content(prompt)
    raw = response.text.strip()

    # Strip markdown code fences if Gemini adds them
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()

    return json.loads(raw)

# ── HELPER: BATCH CLASSIFY ────────────────────────────────────────────
def batch_classify(emails: list[str]) -> dict:
    """
    Send multiple emails to Gemini in one call for efficiency.
    Returns aggregate metrics: precision, recall, F1.
    """
    numbered = "\n\n".join(
        [f"EMAIL {i+1}:\n{email}" for i, email in enumerate(emails)]
    )
    prompt = f"""You are an expert email spam classifier.

Classify each of the following emails. Respond with ONLY valid JSON array.

{numbered}

Respond with this exact JSON array (one object per email, in order):
[
  {{
    "email_num": 1,
    "label": "SPAM" or "LEGITIMATE",
    "confidence": 0-100,
    "reason": "brief reason"
  }},
  ...
]"""

    response = model.generate_content(prompt)
    raw = response.text.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]

    return json.loads(raw.strip())

# ── SAMPLE EMAILS ─────────────────────────────────────────────────────
SAMPLE_EMAILS = {
    "🔴 Obvious Spam": "CONGRATULATIONS! You have WON a FREE iPhone 15 Pro! Click here NOW to claim your prize before it expires! Limited offer — only 10 left! Act immediately!!!",
    "🟡 Tricky Spam": "Your recent order could not be processed. Please update your payment information at the link below to avoid cancellation of your account.",
    "🟢 Legitimate (work)": "Hi team, the standup has been moved to 10:30am tomorrow due to a conflict with the client call. See you then!",
    "🟢 Legitimate (receipt)": "Your payment of Rs 2,499 to Netflix was successful. Transaction ID: NF-2024-0847. This is an automated confirmation.",
    "🟡 Tricky Legit": "Congratulations on completing your first month! As a thank you, we are offering you 20% off your next purchase with code THANKS20.",
}

BATCH_TEST_EMAILS = [
    ("Win a crore in our lucky draw! Register now, free entry!",    "SPAM"),
    ("The project deadline has been extended to next Friday.",       "LEGITIMATE"),
    ("Your account will be suspended. Verify your details now!",    "SPAM"),
    ("Please review the attached meeting notes when you get a chance.", "LEGITIMATE"),
    ("Hot investment opportunity: 300% returns guaranteed!",        "SPAM"),
    ("Your delivery is scheduled for tomorrow between 2-5pm.",      "LEGITIMATE"),
    ("Work from home — earn Rs 50,000/month. No experience needed!","SPAM"),
    ("The quarterly report is ready for your review.",              "LEGITIMATE"),
]

# ── UI ────────────────────────────────────────────────────────────────
st.title("📧 Email Spam Classifier")
st.caption("Module 5 Project — Using Gemini to understand classification, precision, and recall")

tab1, tab2, tab3 = st.tabs([
    "🔍 Single Email Classifier",
    "📊 Batch Test + Metrics",
    "📚 ML Concepts Explained"
])

# ─────────────────────────────────────────────────────────────────────
# TAB 1 — SINGLE EMAIL
# ─────────────────────────────────────────────────────────────────────
with tab1:
    st.subheader("Classify a Single Email")
    st.info("Type your own email or pick a sample. Gemini will classify it and explain why — connecting each decision to Module 5 concepts.")

    col_left, col_right = st.columns([1.2, 1])

    with col_left:
        # Sample picker
        sample_choice = st.selectbox(
            "Quick load a sample email:",
            ["(type your own)"] + list(SAMPLE_EMAILS.keys())
        )

        if sample_choice != "(type your own)":
            default_text = SAMPLE_EMAILS[sample_choice]
        else:
            default_text = ""

        email_input = st.text_area(
            "Email content:",
            value=default_text,
            height=180,
            placeholder="Paste or type an email here..."
        )

        classify_btn = st.button("Classify This Email", type="primary", use_container_width=True)

    with col_right:
        st.markdown("**Module 5 concept reminder:**")
        st.markdown("""
The classifier is doing **binary classification**:
- Input (X) = email text
- Output (Y) = SPAM or LEGITIMATE

Gemini learned patterns from millions of examples.
It doesn't use rules someone wrote — it learned them.
        """)
        st.markdown("---")
        st.markdown("**Confidence score = probability**")
        st.markdown("A 92% confidence means the model is\n92% sure this is spam. Below 50% → LEGITIMATE.")

    if classify_btn and email_input.strip():
        with st.spinner("Gemini is analysing the email..."):
            try:
                result = classify_email(email_input)

                # Display result
                is_spam = result["label"] == "SPAM"
                label_color = "red" if is_spam else "green"
                label_emoji = "🔴 SPAM" if is_spam else "🟢 LEGITIMATE"

                st.markdown("---")
                col_a, col_b, col_c = st.columns(3)

                col_a.metric("Verdict", label_emoji)
                col_b.metric("Confidence", f"{result['confidence']}%")
                col_c.metric("Suspicious words found", len(result.get("suspicious_words", [])))

                # Confidence bar
                conf = result["confidence"]
                bar_color = "red" if is_spam else "green"
                st.progress(conf / 100, text=f"Model confidence: {conf}%")

                # Reason
                st.markdown(f"**Why:** {result['reason']}")

                # Suspicious words
                if result.get("suspicious_words"):
                    words = " · ".join([f"`{w}`" for w in result["suspicious_words"]])
                    st.markdown(f"**Flagged words/phrases:** {words}")

                # ML concept connection
                st.info(f"**Module 5 connection:** {result.get('ml_concept', '')}")

            except json.JSONDecodeError:
                st.error("Gemini returned unexpected output. Try again.")
            except Exception as e:
                st.error(f"Error: {e}")

    elif classify_btn:
        st.warning("Please enter an email to classify.")

# ─────────────────────────────────────────────────────────────────────
# TAB 2 — BATCH TEST + METRICS
# ─────────────────────────────────────────────────────────────────────
with tab2:
    st.subheader("Batch Classification — See Precision, Recall, F1 in Action")
    st.info(
        "This tab sends 8 test emails to Gemini at once and calculates "
        "the real precision, recall, and F1 score — the same metrics from Module 5 theory."
    )

    # Show the test set
    st.markdown("**Test dataset (8 emails with known labels):**")
    for i, (email, true_label) in enumerate(BATCH_TEST_EMAILS):
        icon = "🔴" if true_label == "SPAM" else "🟢"
        st.markdown(f"{icon} **Email {i+1}** (actual: {true_label}): *{email[:70]}...*" if len(email)>70 else f"{icon} **Email {i+1}** (actual: {true_label}): *{email}*")

    run_batch = st.button("Run Batch Classification", type="primary")

    if run_batch:
        with st.spinner("Sending all 8 emails to Gemini... this takes a few seconds"):
            try:
                emails_only = [e for e, _ in BATCH_TEST_EMAILS]
                true_labels  = [l for _, l in BATCH_TEST_EMAILS]
                results = batch_classify(emails_only)

                # Parse predictions
                pred_labels = [r["label"] for r in sorted(results, key=lambda x: x["email_num"])]

                st.markdown("---")
                st.subheader("Results")

                # Show each prediction
                col1, col2 = st.columns(2)
                tp = fp = tn = fn = 0

                for i, (res, true) in enumerate(zip(pred_labels, true_labels)):
                    pred = res
                    correct = pred == true
                    icon = "✅" if correct else "❌"

                    # Update confusion matrix counts
                    if true == "SPAM" and pred == "SPAM":   tp += 1
                    elif true == "SPAM" and pred != "SPAM": fn += 1
                    elif true != "SPAM" and pred == "SPAM": fp += 1
                    else:                                   tn += 1

                    col = col1 if i < 4 else col2
                    with col:
                        status = "CORRECT" if correct else f"WRONG (Gemini said {pred})"
                        st.markdown(f"{icon} **Email {i+1}:** Actual={true}, Predicted={pred} — *{status}*")

                # Metrics
                st.markdown("---")
                st.subheader("Calculated Metrics")

                precision = tp / (tp + fp) if (tp + fp) > 0 else 0
                recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
                f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
                accuracy  = (tp + tn) / len(true_labels)

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Accuracy",  f"{accuracy:.0%}")
                m2.metric("Precision", f"{precision:.0%}", help="Of all emails Gemini called SPAM, what % were actually spam?")
                m3.metric("Recall",    f"{recall:.0%}",    help="Of all actual SPAM emails, what % did Gemini catch?")
                m4.metric("F1 Score",  f"{f1:.2f}",        help="Harmonic mean of precision and recall (0-1)")

                # Confusion matrix
                st.markdown("**Confusion Matrix:**")
                conf_data = {
                    "": ["Predicted SPAM", "Predicted LEGIT"],
                    "Actual SPAM":  [f"✅ TP = {tp}", f"❌ FN = {fn}"],
                    "Actual LEGIT": [f"❌ FP = {fp}", f"✅ TN = {tn}"],
                }
                import pandas as pd
                st.table(pd.DataFrame(conf_data).set_index(""))

                # ML concept explanation
                st.info(
                    f"**What these numbers mean:**\n\n"
                    f"- **Precision {precision:.0%}**: For every 10 emails Gemini flags as spam, "
                    f"{'most' if precision > 0.7 else 'some'} are actually spam.\n"
                    f"- **Recall {recall:.0%}**: Gemini caught {'most' if recall > 0.7 else 'some'} "
                    f"of the actual spam emails.\n"
                    f"- If precision is low → too many false alarms (legitimate emails blocked).\n"
                    f"- If recall is low → too much spam gets through."
                )

            except Exception as e:
                st.error(f"Error during batch classification: {e}")

# ─────────────────────────────────────────────────────────────────────
# TAB 3 — ML CONCEPTS
# ─────────────────────────────────────────────────────────────────────
with tab3:
    st.subheader("Ask Gemini to Explain Any ML Concept from Module 5")
    st.info("Type any ML question. Gemini will explain it in simple terms and connect it to spam classification.")

    quick_questions = [
        "Why is accuracy not enough for spam detection?",
        "What is the difference between precision and recall?",
        "How does TF-IDF convert email text into numbers?",
        "What would overfitting look like in a spam classifier?",
        "Why do we split data into training and test sets?",
        "What is a confusion matrix and how do I read it?",
    ]

    selected_q = st.selectbox("Quick question:", ["(type your own)"] + quick_questions)
    user_q = st.text_input("Your question:", value="" if selected_q == "(type your own)" else selected_q)

    if st.button("Ask Gemini") and user_q.strip():
        with st.spinner("Gemini is answering..."):
            prompt = f"""You are teaching Module 5: Machine Learning Fundamentals to beginner developers.

A student asks: "{user_q}"

Answer in 3-5 sentences using simple language. 
Connect the answer to email spam classification as a concrete example.
Avoid jargon — if you use a technical term, explain it immediately."""

            response = model.generate_content(prompt)
            st.markdown("**Gemini says:**")
            st.markdown(response.text)
