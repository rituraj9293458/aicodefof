from chunking import search, chunks,correct_query
from embeddings import embedresults


def hybrid_search(query):
    corrected_query=correct_query(query)
    bm25_results = search(corrected_query)
    dense_results = embedresults(query)

    rrf_scores = {}
    k = 60

    # Calculate BM25 contribution
    for i in range(len(bm25_results)):

        chunk_id = bm25_results[i]["id"]
        rank = i + 1
        score = 1 / (k + rank)

        rrf_scores[chunk_id] = score

    # Calculate dense retrieval contribution
    for i in range(len(dense_results)):

        chunk_id = dense_results[i]["id"]
        rank = i + 1
        score = 1 / (k + rank)

        if chunk_id in rrf_scores:
            rrf_scores[chunk_id] += score
        else:
            rrf_scores[chunk_id] = score

    # Sort chunk IDs by RRF score
    ranked_ids = sorted(
        rrf_scores,
        key=rrf_scores.get,
        reverse=True
    )

    # Retrieve the top 3 chunks
    retrieved_chunks = []

    for idx in ranked_ids[:3]:
        retrieved_chunks.append(chunks[idx])
    
    return retrieved_chunks
