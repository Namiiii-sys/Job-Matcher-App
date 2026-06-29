from rank_bm25 import BM25Okapi

class keywordSearch:
    def __init__(self, collection):
        self.collection = collection


    def search(self,query:str, top_k:int = 20):
        all_docs = self.collection.get()

        tokenized_Corpus = [
            doc.lower().split()
            for doc in all_docs["documents"]
        ]

        bm25 = BM25Okapi(tokenized_Corpus)

        tokenized_query = query.lower().split()

        scores = bm25.get_scores(tokenized_query)

        ranked = sorted(
            zip(all_docs['ids'], scores),
            key= lambda x: x[1],
            reverse=True
        )
        ranked = [
            item
            for item in ranked
            if item[1] > 0
            ][:top_k]
        
        print("\n================ BM25 ================")

        for rank, (doc_id, score) in enumerate(ranked[:10], start=1):
             metadata = all_docs["metadatas"][
             all_docs["ids"].index(doc_id)
            ]

        print(
             f"{rank}. "
             f"{metadata['title']} "
             f"| {score:.2f}"
        )

        print("="*60)

        return ranked, all_docs
        

        
