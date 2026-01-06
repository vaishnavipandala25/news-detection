import streamlit as st
import pickle

# 1. Load the saved model and vectorizer
model = pickle.load(open('news_model.pkl', 'rb'))
vectorizer = pickle.load(open('tfidf_vectorizer.pkl', 'rb'))

# 2. Page Configuration
st.set_page_config(page_title="Fake News Detector", page_icon="🔍", layout="centered")

# 3. Define the Clear Function
def clear_text():
    st.session_state["news_input"] = ""

# 4. UI Elements
st.title("🔍 Fake vs Real News Detector")
st.markdown("---")
st.write("Paste a news article below to check if it is **Real** or **Fake**.")

# 5. Text Area with Session State
user_input = st.text_area("Enter News Text Here:", height=250, key="news_input")

# 6. Buttons in Columns
col1, col2 = st.columns([1, 1])

with col1:
    predict_btn = st.button("Predict 🚀", use_container_width=True)

with col2:
    # This button calls the clear_text function
    st.button("Clear Text 🗑️", on_click=clear_text, use_container_width=True)

# 7. Prediction Logic
if predict_btn:
    if user_input.strip() == "":
        st.warning("⚠️ Please enter some text first!")
    else:
        # Transform the input and predict
        data = vectorizer.transform([user_input])
        prediction = model.predict(data)
        
        st.markdown("### Result:")
        if prediction[0] == 'REAL':
            st.success(f"✅ This news appears to be **REAL**.")
        else:
            st.error(f"🚨 This news appears to be **FAKE**.")

st.markdown("---")
st.info("Model Info: Passive Aggressive Classifier | Accuracy: ~99.5%")