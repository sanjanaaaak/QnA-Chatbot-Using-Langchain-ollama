import streamlit as st
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Local AI Chatbot",
    page_icon="🤖",
    layout="centered"
)

# -----------------------------
# Title
# -----------------------------
st.title("🤖 Local AI Chatbot")
st.markdown("Powered by Ollama + LangChain")

# -----------------------------
# Model Selection
# -----------------------------
model = st.sidebar.selectbox(
    "Choose Model",
    ["llama3", "mistral", "gemma"]
)

temperature = st.sidebar.slider(
    "Temperature",
    0.0,
    1.0,
    0.7
)

# -----------------------------
# Prompt Template
# -----------------------------
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a helpful AI assistant. Give short and clear answers."
    ),
    (
        "user",
        "Question: {question}"
    )
])

# -----------------------------
# Generate Response
# -----------------------------
def generate_response(question):

    llm = OllamaLLM(
        model=model,
        temperature=temperature
    )

    parser = StrOutputParser()

    chain = prompt | llm | parser

    response = chain.invoke({
        "question": question
    })

    return response

# -----------------------------
# User Input
# -----------------------------
user_input = st.text_input("Ask a question:")

# -----------------------------
# Output
# -----------------------------
if user_input:

    with st.spinner("Thinking..."):

        response = generate_response(user_input)

    st.markdown("### 🤖 Answer")
    st.write(response)