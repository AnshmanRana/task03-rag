from pathlib import Path
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DOCS_DIR = Path(__file__).parent / "documents"
MIN_SCORE = 0.08

def load_documents(folder=DOCS_DIR):
    result = []
    for path in sorted(Path(folder).glob("*.txt")):
        text = path.read_text(encoding="utf-8").strip()
        if text:
            result.append((path.name, text))
    return result

def split_into_chunks(text, size=450, overlap=80):
    text = re.sub(r"\s+", " ", text).strip()
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start:
                end = boundary
        part = text[start:end].strip()
        if part:
            chunks.append(part)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks

def build_index(documents):
    chunks = []
    for filename, text in documents:
        for n, part in enumerate(split_into_chunks(text), 1):
            chunks.append({"source": filename, "chunk": n, "text": part})
    if not chunks:
        return chunks, None, None
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform([c["text"] for c in chunks])
    return chunks, vectorizer, matrix

def answer_question(question, chunks, vectorizer, matrix, top_k=3):
    if not question.strip() or vectorizer is None or matrix is None:
        return {"found": False, "passages": []}
    query_vector = vectorizer.transform([question])
    scores = cosine_similarity(query_vector, matrix).flatten()
    ranked = scores.argsort()[::-1][:top_k]
    passages = []
    for idx in ranked:
        if float(scores[idx]) >= MIN_SCORE:
            item = chunks[idx].copy()
            item["score"] = float(scores[idx])
            passages.append(item)
    return {"found": bool(passages), "passages": passages}

def main():
    documents = load_documents()
    if not documents:
        print("No .txt documents found in the documents folder.")
        return
    chunks, vectorizer, matrix = build_index(documents)
    print(f"Loaded {len(documents)} documents and created {len(chunks)} chunks.")
    print("Ask a question about the documents. Type 'exit' to stop.")
    while True:
        question = input("\nYour question: ").strip()
        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break
        result = answer_question(question, chunks, vectorizer, matrix)
        if not result["found"]:
            print("\nAnswer: Not found in the documents.")
            continue
        print("\nAnswer (retrieved from your documents):")
        for i, p in enumerate(result["passages"], 1):
            print(f"\n[{i}] {p['text']}")
            print(f"Source: {p['source']} | Chunk: {p['chunk']} | Match: {p['score']:.3f}")

if __name__ == "__main__":
    main()
