from model import llm
from prompt import prompt
from langchain_core.messages import HumanMessage
from langchain_core.messages import AIMessage
from chunking import search
from aistructured import RAGOutput
from ranking import hybrid_search

struc_llm = llm.with_structured_output(RAGOutput)

chain = prompt | struc_llm

history = []

while True:

    q = input("YOU: ")

    if q == "exit":
        break
    retrieved_chunks=hybrid_search(q)

    context = ""

    for chunk in retrieved_chunks:
        context += f"Chunk ID: {chunk['id']}\n"
        context += chunk["text"] + "\n\n"
    print(context)
    aimessage = chain.invoke({
        "context": context,
        "history": history,
        "q": q
    })

    print("BOT:", aimessage.answer)

    print(aimessage.model_dump())

    history.append(HumanMessage(content=q))

    history.append(
        AIMessage(content=aimessage.answer)
    )