from langchain_ollama import OllamaEmbeddings
from qdrant_client import QdrantClient
from chunking import corpus,chunks

embedding_model=OllamaEmbeddings(
    model="bge-m3:latest"
)
vector=embedding_model.embed_documents(corpus)
client=QdrantClient(path="./vector_db")

