from typing import List, Dict

class SimpleMemory:
    def __init__(self):
        self.messages: List[Dict[str, str]] = []
        
    def add_user_message(self, message: str):
        self.messages.append({"role": "User", "content": message})
        
    def add_ai_message(self, message: str):
        self.messages.append({"role": "Assistant", "content": message})

def init_memory() -> SimpleMemory:
    """
    Initializes a simple memory instance to be stored in Streamlit session_state.
    """
    return SimpleMemory()

def get_formatted_history(memory: SimpleMemory) -> str:
    """
    Extracts and formats the conversation history from the memory object.
    """
    formatted = ""
    for msg in memory.messages:
        formatted += f"{msg['role']}: {msg['content']}\n"
    return formatted
