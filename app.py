import streamlit as st
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

# Load model and tokenizer
@st.cache_resource
def load_model():
    model_name = "t5-small"  # Change to your fine-tuned model path if available
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return tokenizer, model

tokenizer, model = load_model()

# Streamlit app interface
st.title("Text Summarization using T5 Transformer")
st.write("This application summarizes long news articles into concise summaries using a pre-trained T5 model.")

# Input area
input_text = st.text_area("Enter a news article:", height=250, placeholder="Paste or type an article here...")

# Summarization
if st.button("Summarize"):
    if input_text.strip() == "":
        st.warning("Please enter some text to summarize.")
    else:
        st.info("Generating summary... please wait.")
        with torch.no_grad():
            input_ids = tokenizer(
                "summarize: " + input_text,
                return_tensors="pt",
                truncation=True,
                padding="max_length",
                max_length=512
            ).input_ids

            output_ids = model.generate(
                input_ids=input_ids,
                max_length=150,
                min_length=30,
                num_beams=4,
                length_penalty=2.0,
                early_stopping=True
            )

            summary = tokenizer.decode(output_ids[0], skip_special_tokens=True)

        st.subheader("Generated Summary:")
        st.write(summary)
