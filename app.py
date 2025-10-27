import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_PATH = "models/t5_summarizer"  # or "your-username/t5-news-summarizer"

@st.cache_resource
def load_model(path):
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSeq2SeqLM.from_pretrained(path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return tokenizer, model, device

tokenizer, model, device = load_model(MODEL_PATH)

st.set_page_config(page_title="Text Summarization App")
st.title("Text Summarization App")
st.write("Summarize long news articles into concise summaries using your fine-tuned T5 model.")

text = st.text_area("Enter article text:")

if st.button("Generate Summary"):
    if not text.strip():
        st.warning("Please enter some text.")
    else:
        inputs = tokenizer("summarize: " + text, return_tensors="pt", truncation=True, padding="max_length", max_length=512).to(device)
        with torch.no_grad():
            outputs = model.generate(**inputs, max_length=150, num_beams=4, early_stopping=True)
        summary = tokenizer.decode(outputs[0], skip_special_tokens=True)
        st.subheader("Generated Summary")
        st.text_area("Output:", summary, height=250)

st.markdown("---")
st.caption("Fine-tuned T5 model for abstractive text summarization — 24F-7812")
