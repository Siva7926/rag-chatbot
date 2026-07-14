import os
import re
import json
import requests
import streamlit as st
from typing import List, Dict, Tuple, Optional

# Configure page settings with premium aesthetics
st.set_page_config(
    page_title="Enterprise RAG Chatbot",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Premium UI Theme Custom styling (Glassmorphism & Sleek Dark Accents)
st.markdown("""
<style>
    /* Main body background & text styling */
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
        color: #f1f5f9;
    }
    
    /* Customize Sidebar */
    [data-testid="stSidebar"] {
        background-color: #0b0f19;
        border-right: 1px solid #1e293b;
    }
    
    /* Beautiful title */
    .app-title {
        background: linear-gradient(to right, #818cf8, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.5rem;
        font-weight: 800;
        margin-bottom: 0.5rem;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    
    .app-subtitle {
        color: #94a3b8;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }

    /* Card styling */
    .source-card {
        background: rgba(30, 41, 59, 0.4);
        border: 1px solid rgba(148, 163, 184, 0.1);
        border-radius: 8px;
        padding: 10px 15px;
        margin: 5px 0;
    }

    /* Buttons custom transitions */
    div.stButton > button {
        background-color: #4f46e5 !important;
        color: white !important;
        border-radius: 6px !important;
        border: none !important;
        font-weight: 600 !important;
        transition: all 0.3s ease !important;
    }
    div.stButton > button:hover {
        background-color: #6366f1 !important;
        transform: translateY(-1px);
        box-shadow: 0px 4px 10px rgba(99, 102, 241, 0.3);
    }
    
    /* Clean chat input background */
    [data-testid="stChatInput"] {
        background-color: #0f172a;
        border: 1px solid #334155;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)

# Configuration from environment
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")
API_ROUTE = f"{BACKEND_URL}/api/v1"
SECRET_API_KEY = os.getenv("SECRET_API_KEY", "dev_secret_key_12345")

# HTTP headers helper
headers = {
    "X-API-Key": SECRET_API_KEY,
    "Content-Type": "application/json"
}

# Session state initialization
if "messages" not in st.session_state:
    st.session_state.messages = []
if "history" not in st.session_state:
    # stateless history in role/content format
    st.session_state.history = []

def list_uploaded_documents() -> List[str]:
    """Fetches list of active indexed files from FastAPI backend."""
    try:
        response = requests.get(
            f"{API_ROUTE}/documents",
            headers={"X-API-Key": SECRET_API_KEY}
        )
        if response.status_code == 200:
            return response.json()
        return []
    except Exception:
        return []

def upload_document(file) -> bool:
    """Uploads file to backend index endpoint."""
    try:
        files = {"file": (file.name, file.getvalue(), file.type)}
        response = requests.post(
            f"{API_ROUTE}/documents/upload",
            headers={"X-API-Key": SECRET_API_KEY},
            files=files
        )
        if response.status_code == 200:
            st.toast(f"✅ Indexed: {file.name} successfully!", icon="🔥")
            return True
        else:
            st.sidebar.error(f"Upload failed: {response.json().get('detail', 'Unknown error')}")
            return False
    except Exception as e:
        st.sidebar.error(f"Error connecting to backend: {e}")
        return False

def delete_document(filename: str) -> bool:
    """Deletes document chunks from backend."""
    try:
        response = requests.delete(
            f"{API_ROUTE}/documents/{filename}",
            headers={"X-API-Key": SECRET_API_KEY}
        )
        if response.status_code == 200:
            st.toast(f"🗑️ Deleted: {filename}", icon="✔️")
            return True
        else:
            st.error(f"Delete failed: {response.json().get('detail', 'Unknown error')}")
            return False
    except Exception as e:
        st.error(f"Connection failed: {e}")
        return False

# ==============================================================================
# SIDEBAR - Controls & Uploads
# ==============================================================================
st.sidebar.markdown("<h2 style='color:#818cf8;'>⚙️ RAG Options</h2>", unsafe_allow_html=True)

# Toggle switches for retrieval strategies
use_hybrid = st.sidebar.toggle("Hybrid Search (Vector + BM25)", value=True, help="Combine keyword lookup with context similarity embeddings.")
use_compression = st.sidebar.toggle("Context Compression", value=False, help="Filter out low-scoring vector blocks using similarity thresholding.")
top_k = st.sidebar.slider("Top-K Chunks to Retrieve", min_value=1, max_value=10, value=5)

st.sidebar.markdown("---")

# Document upload area
st.sidebar.markdown("<h3 style='color:#f1f5f9;'>📤 Ingest Documents</h3>", unsafe_allow_html=True)
uploaded_file = st.sidebar.file_uploader(
    "Choose Document", 
    type=["pdf", "docx", "csv", "txt", "md"],
    label_visibility="collapsed"
)

if uploaded_file:
    with st.sidebar.spinner("Parsing & Indexing..."):
        success = upload_document(uploaded_file)
        if success:
            st.rerun()

st.sidebar.markdown("---")

# Indexed documents checklist & file filter options
st.sidebar.markdown("<h3 style='color:#f1f5f9;'>📚 Active Corpus</h3>", unsafe_allow_html=True)
indexed_files = list_uploaded_documents()

if indexed_files:
    # Allow filtering chat focus on a specific file
    selected_filter_file = st.sidebar.selectbox(
        "Focus Search on File",
        options=["All Documents"] + indexed_files,
        index=0
    )
    filter_arg = None if selected_filter_file == "All Documents" else selected_filter_file
    
    st.sidebar.markdown("<h5 style='color:#94a3b8;'>Manage Files:</h5>", unsafe_allow_html=True)
    for filename in indexed_files:
        col_name, col_btn = st.sidebar.columns([4, 1])
        col_name.write(f"📄 {filename}")
        if col_btn.button("🗑️", key=f"del_{filename}"):
            if delete_document(filename):
                st.rerun()
else:
    st.sidebar.info("No documents uploaded yet.")
    filter_arg = None

st.sidebar.markdown("---")

# Clear chat capability
if st.sidebar.button("🧹 Clear Chat History", use_container_width=True):
    st.session_state.messages = []
    st.session_state.history = []
    st.rerun()

# ==============================================================================
# MAIN PANEL - Chat Window
# ==============================================================================
st.markdown("<div class='app-title'>🧠 Enterprise RAG Chatbot</div>", unsafe_allow_html=True)
st.markdown("<div class='app-subtitle'>Context-aware QA assistant utilizing state-of-the-art retrieval systems.</div>", unsafe_allow_html=True)

# Display historical messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        
        # Display sources and confidence score metadata if present
        if msg["role"] == "assistant" and "sources" in msg:
            sources = msg["sources"]
            confidence = msg["confidence"]
            
            # Metric indicator
            color = "#10b981" if confidence >= 75 else "#f59e0b" if confidence >= 45 else "#ef4444"
            st.markdown(f"<span style='color:{color}; font-weight:600;'>🎯 Retrieval Confidence: {confidence}%</span>", unsafe_allow_html=True)
            
            if sources:
                with st.expander("📚 Cited Source Materials"):
                    for idx, src in enumerate(sources):
                        st.markdown(f"<div class='source-card'>({idx+1}) <b>{src}</b></div>", unsafe_allow_html=True)

# Chat input
if user_query := st.chat_input("Enter your question here..."):
    # Render user query
    with st.chat_message("user"):
        st.markdown(user_query)
    
    st.session_state.messages.append({"role": "user", "content": user_query})
    
    # Assistant streaming panel
    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        sources_placeholder = st.empty()
        
        # Prepare network body
        payload = {
            "question": user_query,
            "chat_history": st.session_state.history,
            "filter_filename": filter_arg,
            "use_compression": use_compression,
            "use_hybrid": use_hybrid,
            "top_k": top_k,
            "stream": True
        }
        
        full_text = ""
        sources = []
        confidence = 80
        
        try:
            # Send streaming POST request
            resp = requests.post(
                f"{API_ROUTE}/chat",
                headers={"X-API-Key": SECRET_API_KEY},
                json=payload,
                stream=True
            )
            
            if resp.status_code == 200:
                for line in resp.iter_lines():
                    if line:
                        decoded = line.decode('utf-8')
                        if decoded.startswith("data: "):
                            data_json = json.loads(decoded[6:])
                            
                            if data_json["type"] == "token":
                                full_text += data_json["content"]
                                # Strip confidence marker text temporarily to prevent screen flicker
                                clean_display = re.sub(r'CONFI_SCORE:\s*\d*%', '', full_text, flags=re.IGNORECASE).strip()
                                response_placeholder.markdown(clean_display + " ▌")
                                
                            elif data_json["type"] == "metadata":
                                sources = data_json["sources"]
                                confidence = data_json["confidence"]
                                full_text = data_json["cleaned_text"]
                                response_placeholder.markdown(full_text)
                                
                            elif data_json["type"] == "error":
                                st.error(f"Backend processing failure: {data_json['content']}")
                
                # Render metadata indicators
                color = "#10b981" if confidence >= 75 else "#f59e0b" if confidence >= 45 else "#ef4444"
                with sources_placeholder.container():
                    st.markdown(f"<span style='color:{color}; font-weight:600;'>🎯 Retrieval Confidence: {confidence}%</span>", unsafe_allow_html=True)
                    if sources:
                        with st.expander("📚 Cited Source Materials"):
                            for idx, src in enumerate(sources):
                                st.markdown(f"<div class='source-card'>({idx+1}) <b>{src}</b></div>", unsafe_allow_html=True)
                
                # Append assistant reply to session state
                st.session_state.messages.append({
                    "role": "assistant", 
                    "content": full_text,
                    "sources": sources,
                    "confidence": confidence
                })
                
                # Append user query and assistant response to conversational rephrasing memory
                st.session_state.history.append({"role": "user", "content": user_query})
                st.session_state.history.append({"role": "assistant", "content": full_text})
                
            else:
                error_msg = f"Network returned error code: {resp.status_code}"
                try:
                    error_msg += f" - {resp.json().get('detail', '')}"
                except Exception:
                    pass
                st.error(error_msg)
                
        except Exception as e:
            st.error(f"HTTP request exception occurred: {e}")
