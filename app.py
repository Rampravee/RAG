from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from io import BytesIO
from typing import List

from pypdf import PdfReader

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

app = Flask(__name__, static_folder=".")
CORS(app)

# Global vectorstore
vectorstore = None


# -----------------------------
# HELPERS
# -----------------------------

def extract_docs(files) -> List[Document]:
    docs = []
    for f in files:
        pdf = PdfReader(BytesIO(f.read()))
        for page_no, page in enumerate(pdf.pages):
            text = page.extract_text()
            if text:
                docs.append(
                    Document(
                        page_content=text,
                        metadata={"source": f.filename, "page": page_no + 1},
                    )
                )
    return docs


def build_faiss(docs: List[Document]) -> FAISS:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    return FAISS.from_documents(chunks, embeddings)


def detect_intent(question: str):
    q = question.lower()
    if "skill" in q:
        return "skills"
    if "experience" in q or "intern" in q or "worked" in q:
        return "experience"
    if "project" in q:
        return "projects"
    if "education" in q:
        return "education"
    return "general"


def extract_candidate_name(question: str):
    known_names = [
        "john doe",
        "jane smith",
        "alex kumar",
        "rampraveen"
    ]
    q = question.lower()
    for name in known_names:
        if name in q:
            return name
    return None


def filter_docs(docs, intent, candidate_name):
    filtered = []

    for d in docs:
        text = d.page_content.lower()

        if candidate_name and candidate_name not in text:
            continue

        if intent == "skills" and "skills" in text:
            filtered.append(d)
        elif intent == "experience" and "experience" in text:
            filtered.append(d)
        elif intent == "projects" and "project" in text:
            filtered.append(d)
        elif intent == "education" and "education" in text:
            filtered.append(d)

    return filtered if filtered else docs


# -----------------------------
# ROUTES
# -----------------------------

@app.route("/")
def index():
    return send_from_directory(".", "index.html")


@app.route("/build", methods=["POST"])
def build():
    global vectorstore

    files = request.files.getlist("files")
    if not files:
        return jsonify({"ok": False, "error": "No PDFs uploaded"}), 400

    docs = extract_docs(files)
    if not docs:
        return jsonify({"ok": False, "error": "No readable text in PDFs"}), 400

    vectorstore = build_faiss(docs)
    return jsonify({"ok": True, "num_docs": len(docs)})


@app.route("/ask", methods=["POST"])
def ask():
    global vectorstore

    if vectorstore is None:
        return jsonify({"ok": False, "error": "Knowledge base not built"}), 400

    data = request.get_json()
    question = data.get("question", "").strip()
    if not question:
        return jsonify({"ok": False, "error": "Empty question"}), 400

    intent = detect_intent(question)
    candidate_name = extract_candidate_name(question)

    docs = vectorstore.similarity_search(question, k=8)
    filtered = filter_docs(docs, intent, candidate_name)

    answer = "\n\n---\n\n".join(
        f"From {d.metadata['source']} (page {d.metadata['page']}):\n{d.page_content}"
        for d in filtered
    )

    return jsonify({
        "ok": True,
        "answer": answer,
        "intent": intent,
        "candidate": candidate_name
    })


if __name__ == "__main__":
    app.run(debug=True)
