from langchain_core.messages import SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

prompt = ChatPromptTemplate.from_messages([
    SystemMessage(content="you are a chatbot your task is to remember the user and tell things asked by the user"),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{q}"),
])