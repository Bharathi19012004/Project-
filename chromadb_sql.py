import chromadb
from sentence_transformers import SentenceTransformer
import mysql.connector

client = chromadb.Client()
collections = client.create_collection("tag")
model1 = SentenceTransformer('all-MiniLM-L6-v2')
connections = mysql.connector.connect(
    host='localhost',
    username='root',
    password='ubuntu',
    database='bharathi'
)
conn = connections.cursor()
conn.execute('select *from hospital;')
rows = conn.fetchall()
documents = []
for row in rows:
    document = ' '.join(str(x) for x in row if x is not None)
    documents.append(document)
embeddings = model1.encode(documents)
metadatas = [{"category": "doctor"}] * len(documents)
ids = [str(i + 1) for i in range(len(documents))]
collections.add(
    documents=documents,
    embeddings=embeddings,
    metadatas=metadatas,
    ids=ids
)

query_texts = input("Enter the Message: ")
query_embedding = model1.encode([query_texts])[0]
results = collections.query(
    query_embeddings=[query_embedding],
    n_results=3,
)
print("Results IDs:", results['ids'][0])
for i in range(len(results['ids'])):
    result_id = results['ids'][i]
    if isinstance(result_id, list):
        result_id = result_id[0]
    result_index = int(result_id) - 1
    result_embedding = embeddings[result_index]
    document_content = results['documents'][i]
    if isinstance(document_content, list):
        document_content = ' '.join(str(x) for x in document_content if x is not None)
    print(f"Document: {document_content}")

conn.close()
connections.close()
