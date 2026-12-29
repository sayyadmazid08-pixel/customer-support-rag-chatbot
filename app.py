import streamlit as st
import os
import chromadb

from io import BytesIO
from pypdf import PdfReader

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma



st.set_page_config(
    page_title="Customer Support Chatbot",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 Customer Support Chatbot")
st.write("Ask questions about our products and services.")



@st.cache_resource
def load_models():

    embeddings = OllamaEmbeddings(
        model="nomic-embed-text"
    )

    llm = ChatOllama(
        model="llama3.2",
        temperature=0
    )

    return embeddings, llm


embeddings, llm = load_models()



DB_PATH = "./chroma_db"
COLLECTION_NAME = "customer_support"

client = chromadb.PersistentClient(
    path=DB_PATH
)


def load_existing_database():

    if client.get_collection(COLLECTION_NAME):

        return Chroma(
            client=client,
            collection_name=COLLECTION_NAME,
            embedding_function=embeddings
        )

    return None


if "vectorstore" not in st.session_state:

    try:
        st.session_state.vectorstore = load_existing_database()

    except Exception:
        st.session_state.vectorstore = None



def load_documents(uploaded_files):

    documents = []

    for file in uploaded_files:

        if file.name.lower().endswith(".txt"):

            text = file.getvalue().decode("utf-8")

            if text.strip():

                documents.append(
                    Document(
                        page_content=text,
                        metadata={"source": file.name}
                    )
                )

        elif file.name.lower().endswith(".pdf"):

            pdf = PdfReader(
                BytesIO(file.getvalue())
            )

            text = ""

            for page in pdf.pages:

                text += page.extract_text() or ""

            if text.strip():

                documents.append(
                    Document(
                        page_content=text,
                        metadata={"source": file.name}
                    )
                )

    return documents



def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_documents(
        documents
    )

    return chunks



def create_vector_database(chunks):

    # Delete previous collection to avoid duplicate data

    try:

        client.delete_collection(
            COLLECTION_NAME
        )

    except Exception:

        pass

    vectorstore = Chroma(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings
    )

    vectorstore.add_documents(chunks)

    return vectorstore



def retrieve_documents(question, vectorstore):

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 3}
    )

    relevant_docs = retriever.invoke(
        question
    )

    return relevant_docs


def generate_answer(question, vectorstore):

    relevant_docs = retrieve_documents(
        question,
        vectorstore
    )

    if not relevant_docs:

        return "Sorry, I don't have that information in my documents."

    context = "\n\n".join(
        doc.page_content
        for doc in relevant_docs
    )

    prompt = f"""
You are a professional customer support assistant.

Answer the customer question using ONLY the context below.

Do not invent information.

If the answer is not available in the context,
reply:
"Sorry, I don't have that information in my documents."

CONTEXT:
{context}

CUSTOMER QUESTION:
{question}

ANSWER:
"""

    response = llm.invoke(prompt)

    return response.content



st.subheader("Upload Customer Documents")

uploaded_files = st.file_uploader(
    "Upload PDF or TXT files",
    type=["pdf", "txt"],
    accept_multiple_files=True
)



if st.button("Process Documents", type="primary"):

    if not uploaded_files:

        st.warning("Please upload PDF or TXT documents.")

    else:

        try:

            with st.spinner("Processing documents..."):

                documents = load_documents(
                    uploaded_files
                )

                if not documents:

                    st.error(
                        "No readable text found in uploaded files."
                    )

                else:

                    chunks = split_documents(
                        documents
                    )

                    if not chunks:

                        st.error("No text chunks were created.")

                    else:

                        vectorstore = create_vector_database(
                            chunks
                        )

                        st.session_state.vectorstore = vectorstore

                        st.success(
                            f"Successfully processed {len(chunks)} text chunks!"
                        )

        except Exception as e:

            st.error(f"Document processing error: {e}")



if "messages" not in st.session_state:

    st.session_state.messages = []


st.divider()

st.subheader("Chat with Customer Support")


for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.write(message["content"])



question = st.chat_input(
    "Ask your question here..."
)



if question:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    with st.chat_message("user"):

        st.write(question)

    with st.chat_message("assistant"):

        if st.session_state.vectorstore is None:

            answer = (
                "Please upload and process your customer "
                "support documents first."
            )

            st.warning(answer)

        else:

            try:

                with st.spinner("Finding your answer..."):

                    answer = generate_answer(
                        question,
                        st.session_state.vectorstore
                    )

                st.write(answer)

            except Exception as e:

                answer = f"Error generating answer: {e}"

                st.error(answer)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )



if st.button("Clear Chat"):

    st.session_state.messages = []

    st.rerun()


st.divider()

st.caption(
    "Customer Support Chatbot | Powered by "
    "Python, LangChain, Ollama, ChromaDB and Streamlit"
)
