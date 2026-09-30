def RRF(semantic_ids, keyword_ids,top_k=15,k=60):
    scores = {}

    for rank, doc_id in enumerate(semantic_ids):
        scores[doc_id]=scores.get(doc_id,0) + 1/ (k + rank + 1)
    for rank, doc_id in enumerate(keyword_ids):
        scores[doc_id]=scores.get(doc_id,0) + 1/ (k + rank + 1)

    ranked = sorted(
        scores.items(),
        key = lambda x: x[1],
        reverse= True
    )

    return ranked[:top_k]