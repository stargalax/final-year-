# from sentence_transformers import SentenceTransformer
# import faiss, numpy as np, json

# model = SentenceTransformer("all-MiniLM-L6-v2")

# with open("chunks_all.json", "r", encoding="utf-8") as f:
#     chunks = json.load(f)

# embs = model.encode([c["text"] for c in chunks], show_progress_bar=True)
# index = faiss.IndexFlatL2(embs.shape[1])
# index.add(np.array(embs).astype("float32"))

# def retrieve_text(query, k=3):
#     q_emb = model.encode([query])
#     D, I = index.search(np.array(q_emb).astype("float32"), k)
#     return [chunks[i] for i in I[0]]


# query = "Kalaignar Kaivinai Thittam financial benefits"
# results = retrieve_text(query, k=3)

# print(f"Top {len(results)} relevant chunks for query: '{query}'\n")
# for i, chunk in enumerate(results, 1):
#     print(f"--- Chunk {i} (source: {chunk['source']}, page: {chunk['page']}) ---")
#     print(chunk['text'])
#     print()
from sentence_transformers import SentenceTransformer
import faiss, numpy as np, json

model = SentenceTransformer("all-MiniLM-L6-v2")

with open("chunks_all.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

embs = model.encode([c["text"] for c in chunks], show_progress_bar=True)
index = faiss.IndexFlatL2(embs.shape[1])
index.add(np.array(embs).astype("float32"))

def retrieve_text(query, k=3):
    q_emb = model.encode([query])
    D, I = index.search(np.array(q_emb).astype("float32"), k)
    return [chunks[i] for i in I[0]]
