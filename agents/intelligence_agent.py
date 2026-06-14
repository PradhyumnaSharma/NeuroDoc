from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field
from typing import List
from langchain_core.documents import Document

class DocIntel(BaseModel):
    summary: str = Field(description="A 3-sentence executive summary of the document.")
    topics: List[str] = Field(description="Top 5 key topics or entities detected in the document.")

def generate_doc_intelligence(docs: List[Document]) -> dict:
    """Generates document intelligence from the first few chunks of a document."""
    # To save tokens and time, only analyze the first 5 chunks
    sample_text = "\n\n".join([doc.page_content for doc in docs[:5]])
    
    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    structured_llm = llm.with_structured_output(DocIntel)
    
    prompt = PromptTemplate.from_template(
        "Analyze the following document excerpts and provide a 3-sentence executive summary and the top 5 key topics.\n\nDocument:\n{text}"
    )
    
    chain = prompt | structured_llm
    
    try:
        result = chain.invoke({"text": sample_text})
        return {
            "summary": result.summary,
            "topics": result.topics,
            "total_chunks": len(docs)
        }
    except Exception as e:
        print(f"Doc Intel failed: {e}")
        return {
            "summary": "Could not generate summary.",
            "topics": [],
            "total_chunks": len(docs)
        }
