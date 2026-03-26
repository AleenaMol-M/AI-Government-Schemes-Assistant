from dotenv import load_dotenv
import os

load_dotenv()

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

import os

#setting Groq API key


api_key = os.getenv("GROQ_API_KEY")

#load PDF
print("Loading PDF...")
loader=PyPDFLoader("Schemes.pdf")
documents=loader.load()

#split text into chunks
print("Splitting text...")
text_splitter=RecursiveCharacterTextSplitter(chunk_size=700,chunk_overlap=150)
texts=text_splitter.split_documents(documents)

#create embeddings
print("Creating embeddings...")
embeddings=HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

#store embeddings in chroma
print("Creating vector store...")
vectorstore=Chroma.from_documents(texts,embeddings)
retriever=vectorstore.as_retriever(search_kwargs={"k":4})

#initialize Groq LLM
print("Initiatlizing LLM...")
llm=ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.3,
    max_tokens=512
)


#create RAG prompt template
template = """
You are a helpful assistant for government schemes.

Use ONLY the information provided in the context.

IMPORTANT:
- If the question refers to a specific scheme, answer ONLY about that scheme.
- Do NOT include information from other schemes.
- If multiple schemes are present, choose the most relevant one.

Context:
{context}

Question:
{question}

If the answer is NOT available, say:
"This information is not available in the provided data."

Answer:
"""
prompt=ChatPromptTemplate.from_template(template)

#format documents function
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

#Create RAG chain
rag_chain=(
    {"context":retriever|format_docs,"question":RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)



def rewrite_query(query, history):
    prompt = f"""
You are a helpful assistant.

Rewrite the user's question into a clear standalone question.

Use the conversation history to resolve words like:
- it
- its
- this
- that

Do NOT answer the question.

Conversation:
{history}

Question:
{query}

Rewritten Question:
"""

    rewritten = llm.invoke(prompt).content.strip()
    return rewritten
chat_history = []

def ask_question(query):
    if not query:
        return "Please enter a question"

    history = "\n".join(chat_history[-2:])

    # 🔥 Rewrite query
    rewritten_query = rewrite_query(query, history)

    response = rag_chain.invoke(rewritten_query)

    chat_history.append(f"User: {query}")
    chat_history.append(f"Assistant: {response}")

    return response
#Ask Question
# print("\nAsking question...")
# query = input("Ask your question: ")
# response=rag_chain.invoke(query)
# print("\n" + "="*50)
# print("ANSWER:")
# print("="*50)
# print(response)



# def ask_question(query):
#     if not query:
#         return "Please enter a question"
#     return rag_chain.invoke(query)

