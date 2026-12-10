# Task 03 – Retrieval-Augmented Answers (RAG)

A small local Python RAG project. It reads text documents, splits them into overlapping chunks, converts chunks into TF-IDF vector embeddings, retrieves relevant passages for a question, and displays each source file. If no passage matches, it says **Not found in the documents.**

## Files
- `rag_app.py` – main application
- `documents/` – sample knowledge documents; add your own `.txt` files here
- `test_rag.py` – basic tests
- `requirements.txt` – required package

## Run on Windows
1. Extract this ZIP.
2. Open the extracted folder in File Explorer.
3. Click the address bar, type `cmd`, and press Enter.
4. Install the dependency: `py -m pip install -r requirements.txt`
5. Run: `py rag_app.py`
6. Ask a question. Type `exit` to close.

## Run tests
`py -m unittest -v`

## Add your own documents
Put `.txt` files in the `documents` folder and run the program again.

## How it works
1. Loads text documents.
2. Splits them into overlapping chunks.
3. Creates TF-IDF numerical vector embeddings.
4. Uses cosine similarity to retrieve matching passages.
5. Shows the retrieved passage and source filename. If no passage reaches the match threshold, it returns `Not found in the documents.`

## Note
This beginner project uses local TF-IDF embeddings instead of a paid hosted embedding service. The answer is the retrieved text itself, so the program stays grounded in the source documents.
