from langchain_text_splitters import RecursiveCharacterTextSplitter
import pymupdf
import bm25s
import Stemmer
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
import re
pdfpath = "story/clock.pdf"
doc = pymupdf.open(pdfpath)

full_text = ""

for page in doc:
    full_text += page.get_text() + "\n"

doc.close()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=600,
    chunk_overlap=100,
    separators=["\n\n", "\n", ". ", " ", ""],
)

chunks = []
idx = 0

pieces = splitter.split_text(full_text)

for piece in pieces:
    chunks.append({
        "id": idx,
        "text": piece.strip()
    })
    idx += 1

corpus = []
stemmer=Stemmer.Stemmer("english")
for chunk in chunks:
    corpus.append(chunk["text"])
raw_tokens=bm25s.tokenize(
    corpus,
    lower=True,
    stopwords="en",
    return_ids=True
)
vocabulary = list(raw_tokens.vocab.keys())

corpus_tokens = bm25s.tokenize(
    corpus,
    lower=True,
    stopwords="en",
    return_ids=True,
    stemmer=stemmer
)

retriever = bm25s.BM25(
    k1=1.5,
    b=0.75
)

retriever.index(corpus_tokens)


def search(query):
   
    query_tokens = bm25s.tokenize(
        [query],
        lower=True,
        stopwords="en",
        stemmer=stemmer
    )

    results, scores = retriever.retrieve(
        query_tokens,
        k=min(3, len(chunks))
    )

    retrieved_chunks = []

    for idx in results[0]:
        retrieved_chunks.append(chunks[idx])

    return retrieved_chunks
def correct_word(word):

    if word in raw_tokens.vocab:
        return word

    result = process.extractOne(
        word,
        vocabulary,
        scorer=Levenshtein.normalized_similarity,
        score_cutoff=0.8
    )

    if result is not None:
        return result[0]

    return word
def correct_query(query):

    words = bm25s.tokenize(
        [query],
        lower=True,
        stopwords="en",
        return_ids=False
    )[0]

    for word in words:

        corrected = correct_word(word)

        if corrected != word:

            query = re.sub(
                r"\b" + re.escape(word) + r"\b",
                corrected,
                query,
                flags=re.IGNORECASE
            )

    return query