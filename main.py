import os
import shutil
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA

load_dotenv(dotenv_path=Path(__file__).parent / ".env")

app = FastAPI(title="RAG Application")

# --------------- state ---------------
UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

vector_store = None  # will hold the FAISS index after upload


# --------------- helpers ---------------

def load_document(file_path: str):
    """Load a PDF or text file and return LangChain Documents."""
    file_path = Path(file_path)
    suffix = file_path.suffix.lower()

    if suffix == ".pdf":
        loader = PyPDFLoader(str(file_path))
    elif suffix == ".txt":
        loader = TextLoader(str(file_path), encoding="utf-8")
    else:
        raise ValueError("Only .pdf and .txt files are supported.")

    return loader.load()


def build_vector_store(documents):
    """Split documents into chunks and build a FAISS vector store."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    
    chunks = text_splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    store = FAISS.from_documents(chunks, embeddings)
    return store


def get_qa_chain(store):
    """Create a RetrievalQA chain from the vector store."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY environment variable not set")
    
    llm = ChatGroq(
        api_key=api_key,
        model="llama-3.3-70b-versatile",
        temperature=0
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=store.as_retriever(search_kwargs={"k": 3}),
        return_source_documents=True
    )
    
    return qa_chain


# --------------- routes ---------------

@app.get("/", response_class=HTMLResponse)
async def home():
    # Serve the static index.html
    static_dir = Path("static")
    index_path = static_dir / "index.html"
    
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="index.html not found in static folder")
    
    return index_path.read_text(encoding="utf-8")


class QueryRequest(BaseModel):
    question: str


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    global vector_store

    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded")

    # Check file extension
    suffix = Path(file.filename).suffix.lower()
    if suffix not in [".pdf", ".txt"]:
        raise HTTPException(status_code=400, detail="Only .pdf and .txt files are supported.")

    # Sanitize filename to prevent path traversal
    safe_name = Path(file.filename).name
    file_path = UPLOAD_DIR / safe_name

    # Save the uploaded file
    try:
        with open(file_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {str(e)}")

    try:
        # Load and process the document
        documents = load_document(str(file_path))
        vector_store = build_vector_store(documents)

        return {
            "message": f"'{safe_name}' uploaded and indexed successfully.",
            "pages": len(documents)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing document: {str(e)}")


query_Cache: dict[str, str] = {}

@app.post("/query")
async def query_document(req: QueryRequest):
    global vector_store


    if vector_store is None:
        raise HTTPException(
            status_code=400, 
            detail="No document uploaded yet. Please upload a document first."
        )

    try:
        
        if req.question in query_Cache:
            return {"answer":query_Cache[req.question], "source": "cache"}
        
        chain = get_qa_chain(vector_store)
        result = chain.invoke({"query": req.question})

        # Store answer in cache
        query_Cache[req.question] = result["result"]

        # Prepare sources
        sources = []
        for doc in result.get("source_documents", []):
            sources.append({
                "content": doc.page_content[:300] + "..." if len(doc.page_content) > 300 else doc.page_content,
                "metadata": doc.metadata
            })

        return {
            "answer": result["result"],
            "sources": sources
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating answer: {str(e)}")