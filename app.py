import streamlit as st
from rag import ask_question  # Your RAG + memory function

# --- Page config ---
st.set_page_config(page_title="Government Schemes Assistant", layout="centered")
st.title("💬 Government Schemes Chatbot")

# --- Initialize chat history ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Clear chat button ---
if st.button("🗑️ Clear Chat"):
    st.session_state.messages = []

# --- Display previous chat ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# --- User input ---
user_input = st.chat_input("Ask about government schemes...")

if user_input:
    # Show user message
    st.chat_message("user").write(user_input)
    st.session_state.messages.append({"role": "user", "content": user_input})

    # Get bot response from RAG + memory
    response = ask_question(user_input)

    # Show assistant response
    st.chat_message("assistant").write(response)
    st.session_state.messages.append({"role": "assistant", "content": response})