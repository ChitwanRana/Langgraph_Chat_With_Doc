import os
import fitz
import json
from typing import List, TypedDict
from langgraph.graph import StateGraph
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory

# ----- Persistent Chat Memory -----
MEMORY_FILE = "chat_memory.json"

def load_memory():
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "r") as f:
            return json.load(f)
    return []

def save_memory(memory_data):
    with open(MEMORY_FILE, "w") as f:
        json.dump(memory_data, f, indent=2)

# ----- PDF Handling -----
def get_pdf_files_from_folder(folder_path: str) -> List[str]:
    """Scan a folder and return full paths of all PDF files."""
    if not os.path.exists(folder_path):
        raise FileNotFoundError(f"Folder does not exist: {folder_path}")
    pdf_paths = [
        os.path.join(folder_path, f)
        for f in os.listdir(folder_path)
        if f.lower().endswith(".pdf") and os.path.isfile(os.path.join(folder_path, f))
    ]
    if not pdf_paths:
        raise FileNotFoundError(f"No PDF files found in folder: {folder_path}")
    return pdf_paths

def load_pdf(file_path: str) -> str:
    """Extract text from a single PDF with error handling."""
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"PDF file not found: {file_path}")
    text = ""
    try:
        with fitz.open(file_path) as doc:
            for page in doc:
                text += page.get_text()
    except Exception as e:
        raise RuntimeError(f"Failed to read PDF {file_path}: {str(e)}")
    return text

def load_multiple_pdfs(pdf_paths: List[str]) -> str:
    """Combine text from multiple PDFs, skip invalid files with warning."""
    combined_text = ""
    for path in pdf_paths:
        if not os.path.isfile(path):
            print(f"[WARNING] Skipping non-file or missing path: {path}")
            continue
        combined_text += f"\n\n--- FILE: {os.path.basename(path)} ---\n\n"
        combined_text += load_pdf(path)
    if combined_text.strip() == "":
        raise FileNotFoundError("No valid PDFs were loaded.")
    return combined_text

# ----- Text Splitting -----
def split_text(text: str):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    return splitter.create_documents([text])

# ----- Vectorstore -----
def create_vectorstore_from_pdfs(pdf_paths: List[str]):
    combined_text = load_multiple_pdfs(pdf_paths)
    docs = split_text(combined_text)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return FAISS.from_documents(docs, embeddings)

# ----- Build LangGraph -----
def build_graph(pdf_source: str):
    """
    pdf_source: can be a folder path or a single PDF file path
    """
    if os.path.isdir(pdf_source):
        pdf_paths = get_pdf_files_from_folder(pdf_source)
    elif os.path.isfile(pdf_source) and pdf_source.lower().endswith(".pdf"):
        pdf_paths = [pdf_source]
    else:
        raise FileNotFoundError(f"Invalid folder or PDF file: {pdf_source}")

    print(f"[INFO] PDFs loaded: {pdf_paths}")

    vectorstore = create_vectorstore_from_pdfs(pdf_paths)
    llm = ChatGroq(model="llama-3.1-70b-versatile", temperature=0)
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(),
        memory=memory,
        return_source_documents=True
    )

    class PDFChatState(TypedDict):
        user_input: str
        response: str
        task_type: str  # qa, summary, mcq

    graph = StateGraph(PDFChatState)

    # ----- Nodes -----
    @graph.node
    def qa_node(state: PDFChatState):
        result = chain({"question": state.user_input})
        return {"response": result["answer"]}

    @graph.node
    def summarize_node(state: PDFChatState):
        query = state.user_input or "Summarize all documents"
        docs = vectorstore.similarity_search(query, k=6)
        context = "\n\n".join([d.page_content for d in docs])
        prompt = f"Summarize the following excerpts from multiple PDFs:\n\n{context}"
        result = llm.invoke(prompt)
        return {"response": result.content}

    @graph.node
    def mcq_node(state: PDFChatState):
        query = state.user_input or "Generate questions"
        docs = vectorstore.similarity_search(query, k=6)
        context = "\n\n".join([d.page_content for d in docs])
        prompt = f"""
You are a professional exam question writer. Based strictly on the following text excerpts
from one or more PDFs, generate 5 multiple-choice questions (MCQs) with 4 options each and
mark the correct answer. Avoid unrelated content.

{context}
"""
        result = llm.invoke(prompt)
        return {"response": result.content}

    @graph.node
    def router(state: PDFChatState):
        query = state.user_input.lower()
        if "summarize" in query or "summary" in query:
            return {"task_type": "summary"}
        elif "mcq" in query or "quiz" in query:
            return {"task_type": "mcq"}
        else:
            return {"task_type": "qa"}

    # ----- Graph Connections -----
    graph.add_edge("input", "router")
    graph.add_conditional_edges(
        "router",
        {
            "qa": "qa_node",
            "summary": "summarize_node",
            "mcq": "mcq_node",
        },
        lambda s: s["task_type"]
    )
    graph.add_edge("qa_node", "output")
    graph.add_edge("summarize_node", "output")
    graph.add_edge("mcq_node", "output")

    compiled = graph.compile()
    compiled.memory = memory
    return compiled

# ----- Chat Memory Utilities -----
def update_chat_history(user_msg, bot_reply):
    history = load_memory()
    history.append({"user": user_msg, "bot": bot_reply})
    save_memory(history)
