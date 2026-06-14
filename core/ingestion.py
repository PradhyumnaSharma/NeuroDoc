import fitz  # PyMuPDF
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore

def ingest_pdf(uploaded_file) -> InMemoryVectorStore:
    """
    Extracts text from an uploaded PDF file, splits it into chunks,
    generates embeddings, and stores them in an in-memory vectorstore.
    
    Args:
        uploaded_file: A file-like object containing the uploaded PDF (from Streamlit).
        
    Returns:
        InMemoryVectorStore: An initialized vectorstore containing the document chunks.
    """
    # 1. Extract text from PDF using PyMuPDF
    # The uploaded_file is read as bytes since it comes from Streamlit's file uploader
    pdf_bytes = uploaded_file.read()
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    
    # We will iterate through pages and keep page numbers in metadata for accurate citations
    documents = []
    for page_num, page in enumerate(doc):
        page_text = page.get_text()
        # Only add pages that actually contain text
        if page_text.strip():
            documents.append(
                Document(
                    page_content=page_text, 
                    metadata={"page": page_num + 1}
                )
            )
            
    # 2. Split into chunks using LangChain RecursiveCharacterTextSplitter
    # As specified: chunk_size=1000, chunk_overlap=200
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    
    # Split the page documents into smaller chunks
    chunks = text_splitter.split_documents(documents)
    
    # 3. & 4. Embed chunks using text-embedding-3-small and store vectors in Memory
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    
    # Create the InMemoryVectorStore from the document chunks
    vectorstore = InMemoryVectorStore.from_documents(chunks, embeddings)
    
    return vectorstore, chunks
