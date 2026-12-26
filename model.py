from langchain_ollama import ChatOllama
llm=ChatOllama(
    model="qwen3:4b",
    temprature=0.8,
    base_url="http://localhost:11434"
)
