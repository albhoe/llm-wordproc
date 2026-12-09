# Load variables from the .env file into the environment
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent

MAX_CONTEXT_WINDOW = 4096

env=load_dotenv(dotenv_path=".env", override=True)

gemini_key = os.getenv("GOOGLE_API_KEY")
openrouter_key = os.getenv("OPENROUTER_API_KEY")

def get_llm():
    global llm
    try:
        if llm is None:
            #We're gonna replace this with a different model at some point
            llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", google_api_key=gemini_key, thinking_level="medium",include_thoughts=True)
        assert llm is not None, "Failed to initialize LLM."
        return llm
    except Exception as e:
        #Fallback system
        llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", google_api_key=gemini_key, thinking_level="medium",include_thoughts=True)
    return llm

class WriterSubagent:
    def __init__(self, doc):
        self.doc = doc
        self.llm = get_llm()

    def invoke(self, prompt: str):
        agent = create_agent(model = llm, system_prompt = """
            You are a writing assistant fills in text that belongs in the gap between a starting and ending buffer.
        """)