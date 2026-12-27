from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)

prompt = ChatPromptTemplate.from_messages([
    ("system", """
You are a helpful conversational RAG chatbot.

Use conversation history to understand the user
and their previous questions.

Use the retrieved document context to answer
questions related to the document.

If the answer is not available in the context,
DO NOT invent information.

Retrieved context:
{context}
"""),

    MessagesPlaceholder(variable_name="history"),

    ("human", "{q}")
])