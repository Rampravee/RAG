from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from typing import List

from io import BytesIO
from pypdf import PdfReader

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

vectorstore = None
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

@app.post("/upload")
async def upload_pdfs(files: List[UploadFile] = File(...)):
    global vectorstore

    docs = []

    for file in files:
        reader = PdfReader(BytesIO(await file.read()))
        for page in reader.pages:
            text = page.extract_text()
            if text:
                docs.append(Document(page_content=text))

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = splitter.split_documents(docs)

    vectorstore = FAISS.from_documents(chunks, embeddings)
    return {"status": "Knowledge base built", "chunks": len(chunks)}


@app.get("/search")
def search(query: str):
    if not vectorstore:
        return {"error": "Upload PDFs first"}

    docs = vectorstore.similarity_search(query, k=4)

    return {
        "results": [
            d.page_content[:500] for d in docs
        ]
    }
