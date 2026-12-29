from langchain_ollama import OllamaEmbeddings
from qdrant_client import QdrantClient
from chunking import corpus, chunks
from qdrant_client.models import (
    VectorParams,
    Distance,
    PointStruct
)

embedding_model = OllamaEmbeddings(
    model="bge-m3:latest"
)

client = QdrantClient(path="./vector_db")

if not client.collection_exists("clock_story"):

    client.create_collection(
        collection_name="clock_story",
        vectors_config=VectorParams(
            size=1024,
            distance=Distance.COSINE
        )
    )

if client.count(collection_name="clock_story").count == 0:

    vectors = embedding_model.embed_documents(corpus)

    points = []

    for i in range(len(chunks)):

        point = PointStruct(
            id=chunks[i]["id"],
            vector=vectors[i],
            payload=chunks[i]
        )

        points.append(point)

    client.upsert(
        collection_name="clock_story",
        points=points
    )


def embedresults(query):

    query_vector = embedding_model.embed_query(query)

    response = client.query_points(
        collection_name="clock_story",
        query=query_vector,
        limit=3,
        with_payload=True
    )

    retrieved_chunks = []

    for point in response.points:
        retrieved_chunks.append(point.payload)

    return retrieved_chunks