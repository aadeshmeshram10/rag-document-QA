# RAG Document Q&A

Ask questions about your PDF and TXT files and see which files the context came from.

**Stack:** Python, LangChain loaders and splitter, SentenceTransformers (MiniLM), ChromaDB, Groq LLM

**Flow:** load → split → embed → store → retrieve → answer

## Run
    pip install -r requirements.txt
    python rag.py          # put your files in ./data first
    python rag.py eval     # needs questions.csv

`questions.csv` has the header `question,source`, where `source` is the file name that holds the answer.

## Limits
No OCR for scanned PDFs. The evaluation checks retrieval only, not answer quality.
