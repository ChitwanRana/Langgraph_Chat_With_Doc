from langchain.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
from langchain.chat_models import AzureChatOpenAI
from langchain.chains import ConversationalRetrievalChain
import os
import pickle

UPLOAD_FOLDER = "uploads"
VECTOR_DB_PATH = "vectorstore.pkl"

def build_vectorstore(documents):
    embeddings = OpenAIEmbeddings(
        model="text-embedding-ada-002",
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        openai_api_base=os.getenv("AZURE_OPENAI_ENDPOINT")
    )
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    splits = text_splitter.create_documents([documents])
    vectorstore = FAISS.from_documents(splits, embeddings)
    with open(VECTOR_DB_PATH, "wb") as f:
        pickle.dump(vectorstore, f)
    return vectorstore

def load_vectorstore():
    if os.path.exists(VECTOR_DB_PATH):
        with open(VECTOR_DB_PATH, "rb") as f:
            return pickle.load(f)
    return None

def build_graph():
    llm = AzureChatOpenAI(
        deployment_name="gpt-4o-mini",
        temperature=0.2,
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        openai_api_base=os.getenv("AZURE_OPENAI_ENDPOINT")
    )
    vectorstore = load_vectorstore()
    if not vectorstore:
        raise ValueError("Vectorstore not found.")
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    chain = ConversationalRetrievalChain.from_llm(llm=llm, retriever=retriever)
    return chain
