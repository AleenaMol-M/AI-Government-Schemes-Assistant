# AI-Powered Government Schemes Assistant

This project is a RAG-based chatbot that answers questions from government scheme PDF documents.

## Features
- Document-based Question Answering
- Retrieval-Augmented Generation (RAG)
- Context-aware follow-up questions
- Streamlit chat interface

## Technologies Used
- Python
- LLM- LLaMA 3.3 via GRoq cloud
- LangChain
- ChromaDB
- HuggingFace Embeddings
- Streamlit

## How to Run
1. Clone the repository
2. Create a virtual environment
3. Install requirements:
   pip install -r requirements.txt
4. Add your GROQ API key in .env file
5. Run:
   streamlit run app.py
