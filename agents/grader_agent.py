from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from langchain_core.documents import Document
from typing import List
from core.logger import get_logger

logger = get_logger("grader_agent")

class GradeResult(BaseModel):
    """Binary score for relevance check."""
    binary_score: str = Field(description="Relevance score 'yes' or 'no'")

def grade_chunks(query: str, chunks: List[Document]) -> List[Document]:
    """
    Evaluates each chunk against the query using an LLM grader.
    Returns only the chunks deemed relevant. Falls back to all chunks if none pass.
    """
    logger.info(f"Grader called — query='{query[:60]}...', chunks_in={len(chunks)}")

    if not chunks:
        logger.warning("Grader received 0 chunks — returning empty list")
        return []

    try:
        llm = ChatOpenAI(model="gpt-4o", temperature=0)
        structured_llm_grader = llm.with_structured_output(GradeResult)

        system_prompt = """You are a grader assessing relevance of a retrieved document to a user question. 
        If the document contains keyword(s) or semantic meaning related to the user question, grade it as relevant.
        It does not need to be a stringent test. The goal is to filter out erroneous retrievals.
        Give a binary score 'yes' or 'no' to indicate whether the document is relevant to the question."""

        grade_prompt = PromptTemplate(
            template="{system_prompt}\n\nRetrieved document: \n{document}\n\nUser question: {question}",
            input_variables=["system_prompt", "document", "question"]
        )

        retrieval_grader = grade_prompt | structured_llm_grader

        filtered_chunks = []
        for i, doc in enumerate(chunks):
            try:
                result = retrieval_grader.invoke({
                    "system_prompt": system_prompt,
                    "question":      query,
                    "document":      doc.page_content,
                })
                score = result.binary_score.strip().lower()
                logger.debug(f"  Chunk [{i}] page={doc.metadata.get('page','?')} → score='{score}'")
                if "yes" in score:
                    filtered_chunks.append(doc)
            except Exception as e:
                logger.error(f"  Chunk [{i}] grading FAILED: {e}", exc_info=True)

        if not filtered_chunks:
            logger.warning("Grader filtered out ALL chunks — falling back to original set")
            return chunks

        logger.info(f"Grader done — {len(filtered_chunks)}/{len(chunks)} chunks approved")
        return filtered_chunks

    except Exception as e:
        logger.error(f"Grader LLM setup FAILED: {e}", exc_info=True)
        return chunks
