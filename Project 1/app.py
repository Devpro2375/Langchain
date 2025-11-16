import streamlit as st
from dotenv import load_dotenv
import os
import hashlib
import langchain
import re
from typing import List, Dict, Optional

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.callbacks.streamlit import StreamlitCallbackHandler

langchain.debug = False
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DB_BASE_DIR = "vector_stores"

load_dotenv()
GEMINI_KEY = os.getenv("GEMINI_API_KEY")

# ---------------------------
# UTILITY FUNCTIONS
# ---------------------------
def get_file_hash(file_bytes):
    return hashlib.sha256(file_bytes).hexdigest()

def get_db_path(file_hash):
    return os.path.join(DB_BASE_DIR, file_hash)

def get_structure_path(file_hash):
    return os.path.join(DB_BASE_DIR, f"{file_hash}_structure.txt")

def get_pages_path(file_hash):
    """Store full page content separately for direct access"""
    return os.path.join(DB_BASE_DIR, f"{file_hash}_pages.txt")

@st.cache_resource(show_spinner=False)
def get_embeddings_model():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )

@st.cache_resource(show_spinner=False)
def get_llm():
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=GEMINI_KEY,
        temperature=0.2,
        verbose=False
    )

# ---------------------------
# DOCUMENT STRUCTURE EXTRACTION
# ---------------------------
def extract_document_structure(docs) -> Dict:
    """Extract chapters and build outline"""
    structure = {
        "chapters": [],
        "total_chapters": 0,
        "total_pages": len(docs),
        "document_outline": ""
    }
    
    chapter_patterns = [
        r'CHAPTER\s+(\d+)[:\s]+(.+?)(?=\n|$)',
        r'Chapter\s+(\d+)[:\s]+(.+?)(?=\n|$)',
        r'^(\d+)\.\s+([A-Z][^.]+)$',
    ]
    
    for doc in docs:
        page_num = doc.metadata.get('page', 0)
        content = doc.page_content
        
        for pattern in chapter_patterns:
            matches = re.finditer(pattern, content, re.MULTILINE | re.IGNORECASE)
            for match in matches:
                chapter_num = match.group(1)
                chapter_title = match.group(2).strip()
                
                chapter_key = f"{chapter_num}:{chapter_title}"
                if chapter_key not in [f"{c['number']}:{c['title']}" for c in structure["chapters"]]:
                    structure["chapters"].append({
                        "number": chapter_num,
                        "title": chapter_title,
                        "page": page_num + 1
                    })
    
    structure["chapters"].sort(key=lambda x: int(x["number"]))
    structure["total_chapters"] = len(structure["chapters"])
    
    if structure["chapters"]:
        outline_lines = ["Document Structure:", ""]
        for ch in structure["chapters"]:
            outline_lines.append(f"Chapter {ch['number']}: {ch['title']} (Page {ch['page']})")
        structure["document_outline"] = "\n".join(outline_lines)
    
    return structure

def store_full_pages(docs, file_hash):
    """
    ✅ Store full page content for direct page access
    """
    pages_path = get_pages_path(file_hash)
    
    import json
    pages_data = {}
    for doc in docs:
        page_num = doc.metadata.get('page', 0) + 1  # 1-indexed
        pages_data[str(page_num)] = {
            "content": doc.page_content,
            "metadata": doc.metadata
        }
    
    with open(pages_path, 'w', encoding='utf-8') as f:
        json.dump(pages_data, f, indent=2)
    
    return pages_data

# ---------------------------
# QUERY DETECTION & ROUTING
# ---------------------------
def detect_query_type(query: str) -> str:
    """
    ✅ Intelligent query type detection
    """
    query_lower = query.lower()
    
    # Page-specific queries
    page_patterns = [
        r'page\s+(\d+)',
        r'on\s+page\s+(\d+)',
        r'what.*page\s+(\d+)',
        r'page\s+number\s+(\d+)'
    ]
    
    for pattern in page_patterns:
        match = re.search(pattern, query_lower)
        if match:
            return f"page:{match.group(1)}"
    
    # Structure queries
    structure_keywords = [
        "how many chapters", "list chapters", "chapter titles",
        "table of contents", "outline", "structure",
        "all chapters", "chapters in", "chapter list"
    ]
    
    if any(keyword in query_lower for keyword in structure_keywords):
        return "structure"
    
    # Default: semantic search
    return "semantic"

def get_page_content(page_num: int, pages_data: Dict) -> Optional[str]:
    """
    ✅ Get full content of specific page
    """
    page_key = str(page_num)
    if page_key in pages_data:
        return pages_data[page_key]["content"]
    return None

# ---------------------------
# DOCUMENT PROCESSING
# ---------------------------
def load_docs(path):
    try:
        loader = PyPDFLoader(path)
        docs = loader.load()
        if not docs:
            raise ValueError("No content extracted")
        return docs
    except Exception as e:
        raise Exception(f"Error loading PDF: {str(e)}")

def split_docs(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(docs)

def load_or_create_vectordb(file_hash, splits=None, structure=None, pages_data=None):
    """
    ✅ Load or create vector DB with full page storage
    """
    db_path = get_db_path(file_hash)
    structure_path = get_structure_path(file_hash)
    pages_path = get_pages_path(file_hash)
    embeddings = get_embeddings_model()
    
    # Check cache
    if os.path.exists(db_path) and os.path.exists(structure_path) and os.path.exists(pages_path):
        try:
            st.info("📦 Loading cached data...")
            
            vectordb = Chroma(
                persist_directory=db_path,
                embedding_function=embeddings
            )
            
            import json
            with open(structure_path, 'r', encoding='utf-8') as f:
                structure = json.load(f)
            
            with open(pages_path, 'r', encoding='utf-8') as f:
                pages_data = json.load(f)
            
            collection = vectordb._collection
            if collection.count() > 0:
                st.success(f"✅ Loaded {collection.count()} embeddings + {len(pages_data)} pages + structure")
                return vectordb, structure, pages_data
        except Exception as e:
            st.warning(f"⚠️ Cache error: {str(e)}")
    
    if splits is None or structure is None or pages_data is None:
        raise ValueError("Missing data for creation")
    
    st.info("🔄 Creating embeddings and metadata...")
    os.makedirs(db_path, exist_ok=True)
    
    # Create vector database
    vectordb = Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        persist_directory=db_path
    )
    
    # Save structure and pages
    import json
    with open(structure_path, 'w', encoding='utf-8') as f:
        json.dump(structure, f, indent=2)
    
    with open(pages_path, 'w', encoding='utf-8') as f:
        json.dump(pages_data, f, indent=2)
    
    st.success(f"✅ Created {len(splits)} embeddings + {len(pages_data)} pages + structure")
    return vectordb, structure, pages_data

# ---------------------------
# ANSWER GENERATION
# ---------------------------
def answer_page_query(page_num: int, pages_data: Dict, query: str) -> str:
    """
    ✅ Answer page-specific queries with full page content
    """
    content = get_page_content(page_num, pages_data)
    
    if not content:
        return f"❌ Page {page_num} not found. Document has {len(pages_data)} pages."
    
    # Use LLM to answer based on full page content
    llm = get_llm()
    
    prompt = f"""You are analyzing page {page_num} of a document.

Page {page_num} Content:
{content}

User Question: {query}

Provide a detailed answer based on the page content above. If the question asks "what is on page {page_num}", summarize the main content and key points."""
    
    response = llm.invoke(prompt)
    return response.content

def answer_structure_query(query: str, structure: Dict) -> str:
    """Answer structure questions"""
    if structure["total_chapters"] == 0:
        return "No chapter headings detected in this document."
    
    answer_parts = [f"This document contains **{structure['total_chapters']} chapters**:\n"]
    
    for ch in structure["chapters"]:
        answer_parts.append(f"**Chapter {ch['number']}:** {ch['title']} (Page {ch['page']})")
    
    return "\n".join(answer_parts)

def create_semantic_chain(_vectordb):
    """Create chain for semantic RAG queries"""
    llm = get_llm()
    
    prompt = ChatPromptTemplate.from_template("""
    Answer based on the context provided.
    
    Context:
    {context}
    
    Question: {input}
    
    Answer:
    """)
    
    document_chain = create_stuff_documents_chain(llm, prompt)
    
    retriever = _vectordb.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 10, "fetch_k": 25, "lambda_mult": 0.5}
    )
    
    return create_retrieval_chain(retriever, document_chain)

# ---------------------------
# SESSION STATE
# ---------------------------
if "current_file_hash" not in st.session_state:
    st.session_state.current_file_hash = None
if "vectordb" not in st.session_state:
    st.session_state.vectordb = None
if "chain" not in st.session_state:
    st.session_state.chain = None
if "doc_name" not in st.session_state:
    st.session_state.doc_name = None
if "structure" not in st.session_state:
    st.session_state.structure = None
if "pages_data" not in st.session_state:
    st.session_state.pages_data = None

# ---------------------------
# UI
# ---------------------------
st.set_page_config(page_title="Universal PDF Q&A", page_icon="📚", layout="wide")

st.title("📚 Universal PDF Q&A System")
st.markdown("**Intelligent Routing:** Page queries • Structure queries • Semantic search • Full document access")

# Sidebar
with st.sidebar:
    st.header("⚙️ Document Info")
    
    if st.session_state.structure is not None:
        st.success("✅ System Ready")
        st.info(f"📄 **{st.session_state.doc_name}**")
        
        structure = st.session_state.structure
        st.metric("Total Pages", structure["total_pages"])
        st.metric("Detected Chapters", structure["total_chapters"])
        st.metric("Full Pages Stored", len(st.session_state.pages_data or {}))
        
        if structure["total_chapters"] > 0:
            with st.expander("📑 Chapter Outline"):
                for ch in structure["chapters"]:
                    st.write(f"**Ch {ch['number']}:** {ch['title']}")
                    st.caption(f"Page {ch['page']}")
    else:
        st.warning("⏳ Upload PDF")
    
    st.divider()
    st.write("**Query Types Supported:**")
    st.code("✅ 'What is on page 55?'")
    st.code("✅ 'How many chapters?'")
    st.code("✅ 'Explain monetization...'")
    
    st.divider()
    
    if st.button("🗑️ Clear All Cache"):
        import shutil
        if os.path.exists(DB_BASE_DIR):
            shutil.rmtree(DB_BASE_DIR)
        if os.path.exists("data"):
            shutil.rmtree("data")
        st.session_state.clear()
        st.rerun()

# Upload
uploaded_file = st.file_uploader("📤 Upload PDF Document", type=["pdf"])

if uploaded_file:
    try:
        file_bytes = uploaded_file.getbuffer()
        file_hash = get_file_hash(file_bytes)
        
        if file_hash != st.session_state.current_file_hash:
            st.info("🔍 Processing document...")
            
            os.makedirs("data", exist_ok=True)
            temp_path = "data/temp_input.pdf"
            with open(temp_path, "wb") as f:
                f.write(file_bytes)
            
            with st.status("Processing...", expanded=True) as status:
                # Load
                docs = load_docs(temp_path)
                st.write(f"✅ Loaded {len(docs)} pages")
                
                # Extract structure
                st.write("🔍 Extracting structure...")
                structure = extract_document_structure(docs)
                st.write(f"✅ Found {structure['total_chapters']} chapters")
                
                # ✅ Store full pages
                st.write("💾 Storing full page content...")
                pages_data = store_full_pages(docs, file_hash)
                st.write(f"✅ Stored {len(pages_data)} pages")
                
                # Create embeddings
                splits = split_docs(docs)
                st.write(f"✅ Created {len(splits)} chunks")
                
                vectordb, structure, pages_data = load_or_create_vectordb(
                    file_hash, splits, structure, pages_data
                )
                
                chain = create_semantic_chain(vectordb)
                
                status.update(label="✅ Ready!", state="complete")
            
            st.session_state.current_file_hash = file_hash
            st.session_state.vectordb = vectordb
            st.session_state.chain = chain
            st.session_state.doc_name = uploaded_file.name
            st.session_state.structure = structure
            st.session_state.pages_data = pages_data
            
            st.success(f"✅ **{uploaded_file.name}** fully processed!")
            st.balloons()
        else:
            st.success(f"✅ **{uploaded_file.name}** ready (cached)")
            
    except Exception as e:
        st.error(f"⚠️ Error: {str(e)}")

# ---------------------------
# QUERY INTERFACE WITH INTELLIGENT ROUTING
# ---------------------------
if st.session_state.chain is not None:
    st.divider()
    st.header("💬 Ask Anything")
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        query = st.text_input(
            "🔎 Your question:",
            placeholder="What is on page 55? / How many chapters? / Explain monetization strategies",
            key="query_input"
        )
    
    with col2:
        show_routing = st.checkbox("Show routing", value=True)
    
    if query:
        # ✅ DETECT QUERY TYPE
        query_type = detect_query_type(query)
        
        if show_routing:
            if query_type.startswith("page:"):
                st.info(f"🎯 Detected: **Page-specific query** (Page {query_type.split(':')[1]})")
            elif query_type == "structure":
                st.info("🎯 Detected: **Structure query**")
            else:
                st.info("🎯 Detected: **Semantic search query**")
        
        # ✅ ROUTE TO APPROPRIATE HANDLER
        try:
            if query_type.startswith("page:"):
                # PAGE-SPECIFIC QUERY
                page_num = int(query_type.split(":")[1])
                
                with st.spinner(f"📖 Retrieving page {page_num}..."):
                    answer = answer_page_query(
                        page_num,
                        st.session_state.pages_data,
                        query
                    )
                
                st.divider()
                st.markdown(f"### 💡 Page {page_num} Analysis")
                st.markdown(answer)
                
                with st.expander(f"📄 Full Page {page_num} Content"):
                    content = get_page_content(page_num, st.session_state.pages_data)
                    st.text(content)
                
                st.success(f"✅ Answered from full page {page_num} content")
            
            elif query_type == "structure":
                # STRUCTURE QUERY
                answer = answer_structure_query(query, st.session_state.structure)
                
                st.divider()
                st.markdown("### 💡 Answer (Document Structure)")
                st.markdown(answer)
                
                st.success("✅ Answered from pre-extracted structure metadata")
            
            else:
                # SEMANTIC RAG QUERY
                with st.spinner("🤔 Analyzing document..."):
                    response = st.session_state.chain.invoke({"input": query})
                
                st.divider()
                st.markdown("### 💡 Answer")
                st.markdown(response['answer'])
                
                with st.expander("📚 Retrieved Context"):
                    for i, doc in enumerate(response.get('context', []), 1):
                        st.markdown(f"**Chunk {i}** (Page {doc.metadata.get('page', 'N/A') + 1}):")
                        st.text(doc.page_content[:300] + "...")
                        st.divider()
                
                st.success(f"✅ Answered using {len(response.get('context', []))} relevant chunks")
        
        except Exception as e:
            st.error(f"⚠️ Error: {str(e)}")

else:
    st.info("👆 Upload a PDF to enable universal Q&A")

st.divider()
st.caption("🧠 3-way routing: Page queries • Structure queries • Semantic RAG | Full document access | Production-ready caching")
