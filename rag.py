"""RAG over the PDF and TXT files in ./data.

python rag.py         ask questions
python rag.py eval    retrieval hit rate on questions.csv (columns: question,source)
"""
import csv
import os
import sys
from getpass import getpass
from pathlib import Path

import chromadb
from langchain_community.document_loaders import DirectoryLoader, PyMuPDFLoader, TextLoader
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")


def load_documents(folder="data"):
    txt = DirectoryLoader(folder, glob="**/*.txt", loader_cls=TextLoader,
                          loader_kwargs={"encoding": "utf-8"})
    pdf = DirectoryLoader(folder, glob="**/*.pdf", loader_cls=PyMuPDFLoader)
    return txt.load() + pdf.load()


def split_documents(documents, chunk_size=1000, chunk_overlap=200):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(documents)


class EmbeddingManager:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def embed(self, texts):
        return self.model.encode(texts).tolist()


class VectorStore:
    def __init__(self, path="vector_store", name="documents"):
        client = chromadb.PersistentClient(path=path)
        # Rebuild on each run so the same chunks are never stored twice
        client.get_or_create_collection(name)
        client.delete_collection(name)
        self.collection = client.create_collection(name, metadata={"hnsw:space": "cosine"})

    def add(self, chunks, embeddings):
        self.collection.add(
            ids=[f"chunk_{i}" for i in range(len(chunks))],
            embeddings=embeddings,
            documents=[c.page_content for c in chunks],
            metadatas=[c.metadata for c in chunks],
        )

    def search(self, embedding, k=4):
        result = self.collection.query(query_embeddings=[embedding], n_results=k)
        return list(zip(result["documents"][0], result["metadatas"][0]))


def retrieve(question, embedder, store):
    return store.search(embedder.embed([question])[0])


def answer(question, embedder, store, llm):
    hits = retrieve(question, embedder, store)
    context = "\n\n".join(text for text, _ in hits)
    prompt = (
        "Answer using only the context. If the answer is not there, say you don't know.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    sources = sorted({Path(m["source"]).name for _, m in hits})
    return llm.invoke(prompt).content, sources


def evaluate(embedder, store, path="questions.csv"):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    hits = 0
    for row in rows:
        found = {Path(m["source"]).name for _, m in retrieve(row["question"], embedder, store)}
        hits += row["source"] in found
        if row["source"] not in found:
            print("MISS:", row["question"])
    print(f"Retrieval hit rate: {hits}/{len(rows)}")


def main():
    chunks = split_documents(load_documents())
    if not chunks:
        sys.exit("No text found. Put PDF or TXT files in ./data")
    embedder = EmbeddingManager()
    store = VectorStore()
    store.add(chunks, embedder.embed([c.page_content for c in chunks]))

    if sys.argv[1:] == ["eval"]:
        evaluate(embedder, store)
        return

    if not os.getenv("GROQ_API_KEY"):
        os.environ["GROQ_API_KEY"] = getpass("Groq API key: ")
    llm = ChatGroq(model=MODEL, temperature=0)
    while question := input("\nQuestion (blank to quit): ").strip():
        text, sources = answer(question, embedder, store, llm)
        print(f"\n{text}\n\nRetrieved from: {', '.join(sources)}")


if __name__ == "__main__":
    main()
