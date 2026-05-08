from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.tools import create_retriever_tool

load_dotenv()

embeddings = OpenAIEmbeddings(model='text-embedding-3-large')

texts = [
    'Apple makes very good computers.',
    'I believe Apple is innivative.',
    'I like to eat apple pie.',
    'The apple is a fruit.',
    'I have a pet dog.',
    'Dogs are very loyal animals.',
    ]

vector_store = FAISS.from_texts(texts, embeddings)

print(vector_store.similarity_search('What company makes good computers?'))


retriever = vector_store.as_retriever(search_kwargs={'k': 3}) #Give me top 3 answers

retriever_tool = create_retriever_tool(retriever, name='faiss_retriever', description="Useful to answer questions about apples")

agent = create_agent(
    model = 'gpt-4.1-mini',
    tools= [retriever_tool],
    system_prompt = "You are a helpful assistant that can answer questions about apples. You can use the faiss_retriever tool to find relevant information about apples.",
)

result = agent.invoke({
    'message':[{
        'role': 'user',
        'content': 'What company makes good computers?'
    }]
})  

print(result)

