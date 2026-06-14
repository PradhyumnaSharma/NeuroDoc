from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document
from typing import List
from pydantic import BaseModel, Field
from core.logger import get_logger

logger = get_logger("generator_agent")

def generate_answer(query: str, chunks: List[Document], chat_history: str = "", callbacks: list = None) -> str:
    """
    Generates an answer using only the provided graded chunks and conversation history.
    """
    logger.info(f"Generator called — query='{query[:60]}...', chunks={len(chunks)}")

    try:
        llm = ChatOpenAI(model="gpt-4o", temperature=0, streaming=True, callbacks=callbacks)

        if not chunks:
            logger.warning("Generator received 0 chunks — returning fallback message")
            return "I cannot answer this based on the provided document. None of the retrieved sections seemed relevant."

        context = "\n\n".join(
            f"--- Page {doc.metadata.get('page', 'Unknown')} ---\n{doc.page_content}"
            for doc in chunks
        )

        system_prompt = (
            "You are a helpful expert assistant answering questions based on an uploaded document.\n"
            "If the user says a simple greeting like 'hi' or 'hello', just greet them back politely and ask how you can help.\n"
            "Otherwise, answer the question using ONLY the provided context.\n"
            "You are allowed to make obvious logical inferences (e.g., a list of names under a title are the authors).\n"
            "If you cannot find the explicit answer, make your best educated guess based on the context but state it is a guess.\n"
            "Cite page numbers when applicable.\n"
            "Do not use external knowledge.\n\n"
            "Previous Conversation History:\n"
            "{chat_history}\n\n"
            "Context:\n"
            "{context}\n\n"
            "User's Question: {query}\n"
            "Answer:"
        )

        prompt_template = PromptTemplate(
            template=system_prompt,
            input_variables=["chat_history", "context", "query"]
        )

        chain = prompt_template | llm
        response = chain.invoke({"chat_history": chat_history, "context": context, "query": query})
        logger.info("Generator produced answer successfully")
        return response.content

    except Exception as e:
        logger.error(f"Generator FAILED: {e}", exc_info=True)
        return f"⚠️ An error occurred while generating the answer. Please check the logs. Error: {e}"


class FollowUps(BaseModel):
    questions: list[str] = Field(description="List of 3 follow-up questions")

def generate_followups(answer: str, context: str) -> list[str]:
    """Generates 3 logical follow-up questions for the user to ask next."""
    logger.info("Generating follow-up questions...")
    try:
        llm = ChatOpenAI(model="gpt-4o", temperature=0.5)
        structured_llm = llm.with_structured_output(FollowUps)
        prompt = PromptTemplate.from_template(
            "Based on this answer and document context, suggest 3 intelligent follow-up questions a user might ask.\n\n"
            "Context:\n{context}\n\nAnswer:\n{answer}"
        )
        chain = prompt | structured_llm
        result = chain.invoke({"answer": answer, "context": context})
        logger.info(f"Follow-ups generated: {result.questions}")
        return result.questions
    except Exception as e:
        logger.error(f"Follow-up generation FAILED: {e}", exc_info=True)
        return []
