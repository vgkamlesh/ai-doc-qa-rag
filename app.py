import streamlit as st
from pypdf import PdfReader
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


st.set_page_config(page_title="AI Document Q&A using RAG", layout="wide")

st.title("AI Document Q&A using Free Local RAG")
st.write("Upload a PDF, ask a question, get an AI answer, and view the chunks used.")


@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


@st.cache_resource
def load_local_llm():
    model_name = "google/flan-t5-small"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return tokenizer, model


def extract_text_from_pdf(pdf_file):
    reader = PdfReader(pdf_file)
    text = ""

    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"

    return text


def create_vector_database(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=60
    )

    chunks = splitter.split_text(text)
    embeddings = load_embeddings()

    vector_db = FAISS.from_texts(chunks, embeddings)
    return vector_db


def generate_local_answer(question, source_docs):
    context = "\n\n".join(
        [f"Source Chunk {i + 1}: {doc.page_content}" for i, doc in enumerate(source_docs)]
    )

    prompt = f"""
Answer the question using only the context.

Context:
{context}

Question:
{question}

Answer:
"""

    tokenizer, model = load_local_llm()

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    outputs = model.generate(
        **inputs,
        max_new_tokens=120
    )

    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return answer


uploaded_file = st.file_uploader("Upload your PDF", type=["pdf"])

if uploaded_file is not None:
    st.success("PDF uploaded successfully.")

    with st.spinner("Extracting text from PDF..."):
        text = extract_text_from_pdf(uploaded_file)

    if text.strip() == "":
        st.error("Could not extract text from this PDF. Try another PDF with selectable text.")
    else:
        st.success("Text extracted successfully.")

        with st.spinner("Creating vector database... First run may take time."):
            vector_db = create_vector_database(text)

        st.success("Vector database created.")

        question = st.text_input("Ask a question about the PDF:")

        if question:
            with st.spinner("Finding relevant chunks..."):
                source_docs = vector_db.similarity_search(question, k=3)

            with st.spinner("Generating local AI answer..."):
                answer = generate_local_answer(question, source_docs)

            st.subheader("AI Answer")
            st.write(answer)

            st.divider()

            st.subheader("Chunks Used")
            for i, doc in enumerate(source_docs, start=1):
                with st.expander(f"Source Chunk {i}"):
                    st.write(doc.page_content)

else:
    st.info("Please upload a PDF to begin.")