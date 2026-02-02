"""
Test Case Generator - Streamlit Web Interface
A user-friendly web UI for the RAG-based test case generator
"""

import streamlit as st
import sys
from pathlib import Path
import os

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from rag_pipeline import RAGPipeline, PromptBuilder

# Page configuration
st.set_page_config(
    page_title="Test Case Generator",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .stTextArea textarea {
        font-family: 'Consolas', 'Monaco', monospace;
    }
    .success-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
    }
    .context-box {
        padding: 0.5rem;
        border-radius: 0.3rem;
        background-color: #f8f9fa;
        border: 1px solid #dee2e6;
        margin-bottom: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def init_pipeline(pdf_dir: str, db_dir: str, model_size: str):
    """Initialize the RAG pipeline (cached)"""
    return RAGPipeline(
        pdf_directory=pdf_dir,
        db_directory=db_dir,
        embedding_model_size=model_size
    )


def main():
    st.title("🧪 Test Case Generator")
    st.markdown("*RAG-powered test case generation for GitHub Copilot*")
    
    # Sidebar configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        pdf_dir = st.text_input("PDF Directory", value="data/pdfs")
        db_dir = st.text_input("Database Directory", value="db")
        model_size = st.selectbox(
            "Embedding Model",
            options=["small", "medium", "large"],
            index=0,
            help="Larger models are more accurate but slower"
        )
        
        n_results = st.slider("Context Results", 1, 10, 5)
        
        prompt_style = st.selectbox(
            "Prompt Style",
            options=["copilot", "full", "minimal"],
            index=0,
            help="copilot: Optimized for VS Code Copilot Chat"
        )
        
        st.divider()
        
        # Initialize pipeline
        try:
            pipeline = init_pipeline(pdf_dir, db_dir, model_size)
            st.success("✅ Pipeline Ready")
        except Exception as e:
            st.error(f"❌ Pipeline Error: {e}")
            return
        
        # Statistics
        st.header("📊 Statistics")
        stats = pipeline.get_stats()
        vs_stats = stats["vector_store"]
        
        col1, col2 = st.columns(2)
        col1.metric("Chunks", vs_stats["total_chunks"])
        col2.metric("Sources", vs_stats["unique_sources"])
        
        if vs_stats["sources"]:
            with st.expander("View Sources"):
                for source, count in vs_stats["sources"].items():
                    st.text(f"• {Path(source).name}: {count}")
    
    # Main content - tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "🎯 Generate Test Cases",
        "📥 Manage Documents",
        "🔍 Search Knowledge Base",
        "📖 How to Use"
    ])
    
    # Tab 1: Generate Test Cases
    with tab1:
        st.header("Generate Test Cases")
        
        user_query = st.text_area(
            "Describe what you want to test:",
            placeholder="Example: Generate test cases for user login with email and password, including validation for invalid inputs and account lockout after 3 failed attempts.",
            height=100
        )
        
        col1, col2 = st.columns([1, 4])
        with col1:
            generate_btn = st.button("🚀 Generate Prompt", type="primary", use_container_width=True)
        
        if generate_btn and user_query:
            with st.spinner("Retrieving relevant context..."):
                # Retrieve context
                retrieval_result = pipeline.retrieve(user_query, n_results=n_results)
                
                if not retrieval_result.contexts:
                    st.warning("⚠️ No relevant context found. Please add PDF documents first.")
                else:
                    # Show retrieved contexts
                    with st.expander(f"📚 Retrieved Context ({retrieval_result.total_results} results)", expanded=False):
                        for i, ctx in enumerate(retrieval_result.contexts, 1):
                            source = Path(ctx['metadata'].get('source', 'unknown')).name
                            similarity = ctx.get('similarity', 0)
                            
                            st.markdown(f"**Context {i}** - *{source}* (relevance: {similarity:.1%})")
                            st.text(ctx['content'][:500] + "..." if len(ctx['content']) > 500 else ctx['content'])
                            st.divider()
                    
                    # Build prompt
                    if prompt_style == "copilot":
                        prompt = PromptBuilder.build_copilot_prompt(user_query, retrieval_result)
                    elif prompt_style == "minimal":
                        prompt = PromptBuilder.build_minimal_prompt(user_query, retrieval_result)
                    else:
                        prompt = PromptBuilder.build_prompt(user_query, retrieval_result)
                    
                    st.success("✅ Prompt generated! Copy and paste into VS Code Copilot Chat.")
                    
                    st.text_area(
                        "Generated Prompt (copy this to Copilot Chat):",
                        value=prompt,
                        height=400,
                        key="generated_prompt"
                    )
                    
                    # Copy button hint
                    st.info("💡 Click inside the text area, press Ctrl+A to select all, then Ctrl+C to copy.")
        
        elif generate_btn:
            st.warning("Please enter a description of what you want to test.")
    
    # Tab 2: Manage Documents
    with tab2:
        st.header("Manage Documents")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📤 Upload PDF")
            uploaded_file = st.file_uploader(
                "Choose a PDF file",
                type=["pdf"],
                help="Upload test documentation PDFs"
            )
            
            if uploaded_file:
                # Save uploaded file
                save_path = Path(pdf_dir) / uploaded_file.name
                save_path.parent.mkdir(parents=True, exist_ok=True)
                
                with open(save_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                
                st.success(f"✅ Saved: {uploaded_file.name}")
                
                if st.button("Index This Document"):
                    with st.spinner("Indexing..."):
                        result = pipeline.ingest_single_pdf(str(save_path))
                        if result["success"]:
                            st.success(f"✅ Indexed {result['chunks_added']} chunks from {result['pages']} pages")
                            st.cache_resource.clear()
                        else:
                            st.error(f"❌ Failed: {result.get('error')}")
        
        with col2:
            st.subheader("🔄 Reindex All Documents")
            st.write("Process all PDFs in the configured directory.")
            
            force_reindex = st.checkbox("Force reindex (clear existing data)")
            
            if st.button("Index All PDFs"):
                with st.spinner("Indexing documents..."):
                    stats = pipeline.ingest_pdfs(force_reindex=force_reindex)
                    
                    st.success("Indexing complete!")
                    
                    metrics = st.columns(4)
                    metrics[0].metric("PDFs Found", stats["total_pdfs"])
                    metrics[1].metric("New PDFs", stats["new_pdfs"])
                    metrics[2].metric("Skipped", stats["skipped_pdfs"])
                    metrics[3].metric("Chunks Added", stats["new_chunks"])
                    
                    st.cache_resource.clear()
    
    # Tab 3: Search Knowledge Base
    with tab3:
        st.header("Search Knowledge Base")
        
        search_query = st.text_input(
            "Search query:",
            placeholder="Enter keywords to search your test documentation..."
        )
        
        if st.button("🔍 Search") and search_query:
            with st.spinner("Searching..."):
                result = pipeline.retrieve(search_query, n_results=n_results)
                
                if not result.contexts:
                    st.info("No results found.")
                else:
                    st.write(f"**Found {result.total_results} results:**")
                    
                    for i, ctx in enumerate(result.contexts, 1):
                        source = Path(ctx['metadata'].get('source', 'unknown')).name
                        similarity = ctx.get('similarity', 0)
                        
                        with st.expander(f"Result {i} - {source} ({similarity:.1%} relevance)"):
                            st.write(ctx['content'])
    
    # Tab 4: How to Use
    with tab4:
        st.header("How to Use This Tool")
        
        st.markdown("""
        ### 🎯 Purpose
        This tool helps you generate comprehensive test cases by using RAG (Retrieval-Augmented Generation) 
        on your existing test documentation. It creates context-rich prompts that you can use with 
        GitHub Copilot in VS Code.
        
        ### 📋 Workflow
        
        1. **Add Your Test Documentation**
           - Upload PDF files containing your test cases, requirements, or specifications
           - The system will extract and index the content for retrieval
        
        2. **Describe What You Want to Test**
           - Enter a clear description of the functionality you need test cases for
           - Be specific about edge cases, validation rules, or scenarios you want covered
        
        3. **Generate the Prompt**
           - Click "Generate Prompt" to create a context-enriched prompt
           - The system retrieves relevant examples from your documentation
        
        4. **Use with GitHub Copilot**
           - Copy the generated prompt
           - Open VS Code with GitHub Copilot extension
           - Paste the prompt in Copilot Chat (Ctrl+Shift+I or use @workspace)
           - Copilot will generate test cases based on your context
        
        ### 💡 Tips
        
        - **Better PDFs = Better Results**: Use well-structured test documentation with clear formatting
        - **Be Specific**: More detailed queries get better results
        - **Iterate**: If the first prompt doesn't give ideal results, try adjusting your query
        - **Use Copilot Features**: Try `@workspace` to include project context
        
        ### 🔧 Prompt Styles
        
        - **copilot**: Optimized for VS Code Copilot Chat with `@workspace` support
        - **full**: Complete prompt with system instructions (for other LLMs)
        - **minimal**: Just context and query (for quick use)
        """)


if __name__ == "__main__":
    main()
