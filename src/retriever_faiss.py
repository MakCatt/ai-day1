import re
from typing import List, Tuple

import faiss
from sentence_transformers import SentenceTransformer


def chunk_text_sentences_word_overlap(s: str, max_chars: int = 160, overlap_words: int = 8) -> List[str]:
    s = re.sub(r"\s+", " ", s).strip()
    sentences = re.split(r"(?<=[.!?])\s+", s)

    chunks = []
    cur = ""
    for sent in sentences:
        if not sent:
            continue
        if len(cur) + len(sent) + 1 <= max_chars:
            cur = (cur + " " + sent).strip()
        else:
            if cur:
                chunks.append(cur)
            cur = sent
    if cur:
        chunks.append(cur)

    if overlap_words > 0 and len(chunks) > 1:
        out = [chunks[0]]
        for i in range(1, len(chunks)):
            prev_words = out[-1].split()
            tail = " ".join(prev_words[-overlap_words:]) if len(prev_words) >= overlap_words else out[-1]
            out.append((tail + " " + chunks[i]).strip())
        chunks = out

    return chunks


class FaissRetriever:
    def __init__(self, model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"):
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.chunks: List[str] = []

    def build(self, chunks: List[str]) -> None:
        if not chunks:
            raise ValueError("No chunks to index")

        self.chunks = chunks
        X = self.model.encode(chunks, normalize_embeddings=True).astype("float32")
        dim = X.shape[1]

        self.index = faiss.IndexFlatIP(dim)  # cosine similarity при normalize=True
        self.index.add(X)

    def retrieve(self, query: str, top_k: int = 3) -> List[Tuple[str, float]]:
        if self.index is None:
            raise RuntimeError("Index not built. Call build() first.")

        top_k = min(top_k, self.index.ntotal)
        q = self.model.encode([query], normalize_embeddings=True).astype("float32")
        scores, idx = self.index.search(q, top_k)

        results = []
        for score, i in zip(scores[0], idx[0]):
            if i == -1:
                continue
            results.append((self.chunks[int(i)], float(score)))
        return results


if __name__ == "__main__":
    text = """
    RAG (Retrieval-Augmented Generation) — это подход, где LLM сначала ищет релевантные документы, а затем отвечает по найденным источникам.
    Embeddings — это векторное представление текста, по которому можно сравнивать смысл через cosine similarity.
    Пайплайн базы знаний: загрузка документов → очистка → разбиение на чанки → embeddings → vector store → retrieval top-k → генерация ответа с цитатами.
    Chunking важен, потому что в LLM есть ограничение на контекст, а ещё маленькие чанки повышают точность поиска.
    """

    chunks = chunk_text_sentences_word_overlap(text, max_chars=160, overlap_words=8)

    r = FaissRetriever()
    r.build(chunks)

    while True:
        q = input("Query (enter to exit): ").strip()
        if not q:
            break
        for i, (chunk, score) in enumerate(r.retrieve(q, top_k=3), 1):
            print(f"\n#{i} score={score:.3f}\n{chunk}")
        print()
