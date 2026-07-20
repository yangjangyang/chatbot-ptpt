import faiss
import numpy as np
import time
from sentence_transformers import SentenceTransformer


# load model
model = SentenceTransformer(
    "BAAI/bge-m3"
)


# load knowledge
with open(
    "knowledge.txt",
    encoding="utf-8"
) as f:
    docs = [
        x.strip()
        for x in f.read().split("===")
        if x.strip()
    ]


print("Total:", len(docs))


# create embeddings

start=time.time()

embeddings = model.encode(
    docs,
    normalize_embeddings=True
)

build_time=time.time()-start


# create FAISS

dim = embeddings.shape[1]

index = faiss.IndexFlatIP(dim)

index.add(
    np.array(
    embeddings,
    dtype="float32"
    )
)


correct=0

scores=[]


for i, doc in enumerate(docs):

    q_vector = model.encode(
        [doc],
        normalize_embeddings=True
    )

    D,I = index.search(
        np.array(
        q_vector,
        dtype="float32"
        ),
        1
    )


    scores.append(D[0][0])


    if I[0][0] == i:
        correct += 1



accuracy = correct / len(docs)*100


print("================")
print("Knowledge:",len(docs))
print("Correct:",correct)
print("Accuracy:",accuracy,"%")
print(
"Average Similarity:",
sum(scores)/len(scores)
)

print(
"Embedding Time:",
build_time,"seconds"
)