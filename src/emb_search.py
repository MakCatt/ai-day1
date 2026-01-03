from sentence_transformers import SentenceTransformer
import numpy as np

DOCS = [
    "Kaspi рассрочка и оплата картой",
    "Как выбрать шторы день-ночь для кухни",
    "Сроки изготовления мебели на заказ",
    "Как работает RAG и зачем нужны embeddings",
    "В чем разница между CNN и Transformers",
    "Как подключить чат-бота к CRM",
]

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
emb = model.encode(DOCS, normalize_embeddings=True)

def search(query: str, top_k: int = 3):
    q = model.encode([query], normalize_embeddings=True)[0]
    scores = emb @ q
    idx = np.argsort(-scores)[:top_k]
    return [(DOCS[i], float(scores[i])) for i in idx]

if __name__ == "__main__":
    while True:
        query = input("Query (enter to exit): ").strip()
        if not query:
            break
        for doc, score in search(query, top_k=3):
            print(f"{score:.3f}  {doc}")
        print()
