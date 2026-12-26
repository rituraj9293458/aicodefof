from model import llm
from prompt import prompt
from langchain_core.messages import SystemMessage
from langchain_core.messages import HumanMessage
from langchain_core.messages import AIMessage
from aistructured import RAGoutput
struc_llm=llm.with_structured_output(RAGoutput)
chain=prompt|struc_llm
history=[]
while True:
    q=input("YOU: ")
    if q == "exit":
        break
    aimessage=chain.invoke({"history":history,"q":q})
   
    print("bot",aimessage.content)
    
    history.append(HumanMessage(content=q))
    history.append(AIMessage(content=aimessage.content))
    