from functools import lru_cache
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langsmith import traceable

from src.agent.rag_pipeline import get_llm

EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@lru_cache(maxsize=1)
def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


@lru_cache(maxsize=1)
def get_cross_encoder():
    return HuggingFaceCrossEncoder(model_name=RERANKER_MODEL)


@traceable(name="load_embedding_model", run_type="tool")
def _load_embeddings_traced():
    return get_embeddings()


@traceable(name="embed_and_index_faiss", run_type="tool")
def _index_faiss_traced(chunks, embeddings):
    return FAISS.from_documents(chunks, embeddings)


@traceable(name="build_faiss_vectorstore", run_type="tool")
def build_vector_store(chunks):
    embeddings = _load_embeddings_traced()
    return _index_faiss_traced(chunks, embeddings)


def get_retriever(vector_store):
    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4},
    )


def get_reranking_retriever(vector_store):
    base_retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 20},
    )
    encoder = get_cross_encoder()
    reranker = CrossEncoderReranker(model=encoder, top_n=4)

    return ContextualCompressionRetriever(
        base_compressor=reranker,
        base_retriever=base_retriever,
    )


def get_multiquery_reranking_retriever(vector_store):
    # 1. Base Vector Search (fetch 20 chunks)
    base_retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 8},
    )

    # 2. Multi-Query: Generate 3 versions of the question
    multiquery_retriever = MultiQueryRetriever.from_llm(
        retriever=base_retriever,
        llm=get_llm(),
    )

    # 3. Reranker: Pick the absolute best 4 chunks (cached in RAM)
    encoder = get_cross_encoder()
    reranker = CrossEncoderReranker(model=encoder, top_n=4)

    # 4. Combine everything
    return ContextualCompressionRetriever(
        base_compressor=reranker,
        base_retriever=multiquery_retriever,
    )