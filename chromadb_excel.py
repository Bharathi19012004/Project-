import chromadb
from sentence_transformers import SentenceTransformer
import pandas as pd

client = chromadb.Client()
collections = client.create_collection("tag")
model1 = SentenceTransformer('all-MiniLM-L6-v2')
df = pd.read_excel("/home/ghost/Desktop/hospi.xlsx")
documents = df.apply(lambda row: ' '.join(row.astype(str)), axis=1).tolist()
embeddings = model1.encode(documents)

collections.add(
    documents=documents,
    embeddings=embeddings,
    metadatas=[{"category": "doctor"}, {"category": "patient"}, {"category": "appointment"}],  # Add any additional metadata if needed
    ids=[str(i) for i in range(1, len(df) + 1)]
)

query_texts = input("Enter the Message: ")
query_embedding = model1.encode([query_texts])[0]
results = collections.query(
    query_embeddings=[query_embedding],
    n_results=4,
)
for i in range(len(results['ids'])):
    print(f"\nMessage   : {results['distances'][i]}")
    print(f"{results['documents'][i]}")


