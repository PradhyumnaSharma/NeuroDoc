from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate

class EvalScores(BaseModel):
    faithfulness: float = Field(description="Score between 0.0 and 1.0 indicating if the answer is completely faithful to the context.")
    answer_relevancy: float = Field(description="Score between 0.0 and 1.0 indicating if the answer directly and concisely addresses the user's query.")
    context_precision: float = Field(description="Score between 0.0 and 1.0 indicating if the provided contexts are highly relevant and precise for the query.")
    context_recall: float = Field(description="Score between 0.0 and 1.0 indicating if the provided contexts contain ALL the necessary information to answer the query.")

def evaluate_rag_turn(query: str, answer: str, contexts: list[str]) -> dict:
    """
    Custom pure-Python evaluator that calculates the 4 core RAGAS metrics 
    using GPT-4o as a judge. This avoids all heavy C++ dependencies.
    """
    if not contexts or not answer or "I could not find" in answer:
        return {
            "faithfulness": 0.0,
            "answer_relevancy": 0.0,
            "context_precision": 0.0,
            "context_recall": 0.0
        }
        
    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    structured_llm = llm.with_structured_output(EvalScores)
    
    prompt_text = """You are an expert RAG evaluation judge. Evaluate the following RAG interaction based on these four metrics:
    
1. Faithfulness: Is the generated answer completely derived from the provided contexts? (1.0 = completely faithful, 0.0 = completely hallucinated)
2. Answer Relevancy: Does the generated answer directly and completely answer the user's query without unnecessary tangents? (1.0 = perfectly relevant, 0.0 = completely irrelevant)
3. Context Precision: Are the provided contexts highly relevant to the user's query? (1.0 = all contexts are relevant, 0.0 = contexts are useless)
4. Context Recall: Do the provided contexts contain all the necessary information to fully answer the query? (1.0 = yes, 0.0 = missing crucial info)

User Query: {query}
Generated Answer: {answer}
Retrieved Contexts: {contexts}

Return your scores strictly as floats between 0.0 and 1.0.
"""
    
    prompt = PromptTemplate(
        template=prompt_text,
        input_variables=["query", "answer", "contexts"]
    )
    
    eval_chain = prompt | structured_llm
    
    try:
        context_str = "\n".join(contexts)
        result = eval_chain.invoke({
            "query": query,
            "answer": answer,
            "contexts": context_str
        })
        return result.model_dump()
    except Exception as e:
        print(f"Eval failed: {e}")
        return {
            "faithfulness": 0.0,
            "answer_relevancy": 0.0,
            "context_precision": 0.0,
            "context_recall": 0.0
        }
