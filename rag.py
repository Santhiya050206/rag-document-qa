"""Core RAG logic.

Pipeline:
  PDF -> extract text per page -> split into chunks -> embed chunks
      -> store in FAISS vector database -> retrieve top matches for a question
      -> send matches + question to an LLM with a restrictive prompt.
"""
import os

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # free, runs locally
CHUNK_SIZE = 800      # characters per chunk
CHUNK_OVERLAP = 150   # characters shared between neighbouring chunks
TOP_K = 4             # how many chunks to retrieve per question

PROMPT_TEMPLATE = """You are a document assistant. Answer the question using ONLY the context below.
If the answer is not in the context, reply exactly: "I could not find this in the uploaded documents."
Do not use outside knowledge. Be concise.

Context:
{context}

Question: {question}

Answer:"""


# ---------- Step 1: extract text from PDFs (keeps file name + page number) ----------
def load_pdfs(files):
    docs = []
    for f in files:
        name = getattr(f, "name", str(f))
        reader = PdfReader(f)
        for page_number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:  # scanned/image-only pages return no text
                docs.append(
                    Document(page_content=text, metadata={"source": name, "page": page_number})
                )
    return docs


# ---------- Step 2: split text into chunks ----------
def split_documents(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    return splitter.split_documents(docs)  # metadata (source, page) is kept on every chunk


# ---------- Step 3: embeddings + vector database ----------
def get_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def build_index(chunks, embeddings):
    return FAISS.from_documents(chunks, embeddings)


# ---------- Step 4: the LLM ----------
def get_llm():
    provider = os.getenv("LLM_PROVIDER", "anthropic").lower()
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5"),
            temperature=0,
            max_tokens=1000,
        )
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"), temperature=0
        )
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=os.getenv("OLLAMA_MODEL", "llama3.2"), temperature=0)
    raise ValueError(f"Unknown LLM_PROVIDER: {provider}")


def _to_text(content):
    """Some models return a list of content blocks instead of a plain string."""
    if isinstance(content, str):
        return content
    return "".join(
        block.get("text", "") if isinstance(block, dict) else str(block) for block in content
    )


# ---------- Step 5: retrieve + generate ----------
def answer_question(index, llm, question, k=TOP_K):
    sources = index.similarity_search(question, k=k)  # retrieve
    context = "\n\n".join(
        f"[{d.metadata['source']} - page {d.metadata['page']}]\n{d.page_content}"
        for d in sources
    )
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)  # augment
    answer = _to_text(llm.invoke(prompt).content)  # generate
    return answer, sources