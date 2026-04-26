The project ive made is an AI-based document question answering system where users can upload a PDF and ask questions about its content.
It focuses on retrieving meaningful information from large documents and generating answers based on the actual text instead of simple keyword search.
The system is built using Python with Streamlit for the user interface, FAISS for vector similarity search, Sentence Transformers for generating embeddings,
and a Hugging Face model for local answer generation.
The PDF is first converted into text and split into smaller chunks. These chunks are transformed into embeddings and stored in a vector database.
When a user asks a question, the system retrieves the most relevant chunks using similarity search and then generates a concise answer using a language model,
while also displaying the source chunks used.
