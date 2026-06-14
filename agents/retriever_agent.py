from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from typing import List
from core.logger import get_logger

logger = get_logger("retriever_agent")

def retrieve_chunks(query: str, vectorstores: List[InMemoryVectorStore], k: int = 8) -> List[Document]:
    """
    Retrieves the most relevant chunks from ALL uploaded vectorstores for a given query.
    Results are merged and deduplicated by content fingerprint.
    """
    logger.info(f"Retriever called — query='{query[:60]}...', vectorstores={len(vectorstores)}")
    all_docs = []
    seen_contents: set[str] = set()

    for idx, vs in enumerate(vectorstores):
        try:
            retriever = vs.as_retriever(search_type="similarity", search_kwargs={"k": k})
            docs = retriever.invoke(query)
            before = len(all_docs)
            for doc in docs:
                fingerprint = doc.page_content[:120]
                if fingerprint not in seen_contents:
                    seen_contents.add(fingerprint)
                    all_docs.append(doc)
            logger.debug(f"  Vectorstore [{idx}]: pulled {len(docs)} docs, {len(all_docs)-before} new after dedup")
        except Exception as e:
            logger.error(f"  Vectorstore [{idx}] retrieval FAILED: {e}", exc_info=True)

    logger.info(f"Retriever done — {len(all_docs)} unique chunks returned")
    return all_docs
