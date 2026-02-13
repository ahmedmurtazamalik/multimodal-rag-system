
# streamlit_app.py
# Sample Streamlit Web Interface for Multimodal RAG System

import streamlit as st
import os
from PIL import Image

# Import from your custom module
from rag_components import (
    Config, TextEmbedder, ImageEmbedder, 
    FAISSVectorDB, MultimodalRetriever, LLMIntegration
)

# Initialize components
@st.cache_resource
def initialize_system():
    """Initialize the RAG system"""
    # Load embedders
    text_embedder = TextEmbedder(Config.TEXT_EMBEDDING_MODEL)
    image_embedder = ImageEmbedder(Config.CLIP_MODEL_NAME)
    
    # Load vector databases
    text_vdb = FAISSVectorDB(Config.TEXT_EMBED_DIM)
    text_vdb.load(os.path.join(Config.VECTOR_DB_DIR, 'text_index.index'))
    
    image_vdb = FAISSVectorDB(Config.IMAGE_EMBED_DIM)
    image_vdb.load(os.path.join(Config.VECTOR_DB_DIR, 'image_index.index'))
    
    # Initialize retriever
    retriever = MultimodalRetriever(text_vdb, image_vdb, text_embedder, image_embedder)
    
    # Initialize LLM
    llm = LLMIntegration(model_name="gpt-4")
    
    return retriever, llm, text_vdb, image_vdb

retriever, llm, text_vdb, image_vdb = initialize_system()

# Page configuration
st.set_page_config(
    page_title="Multimodal RAG System",
    page_icon="🔍",
    layout="wide"
)

# Title and description
st.title("🔍 Multimodal RAG System")
st.markdown("Ask questions about your documents or upload an image to search")

# Sidebar for settings
with st.sidebar:
    st.header("⚙️ Settings")
    
    # Retrieval settings
    top_k = st.slider("Number of results", min_value=1, max_value=10, value=5)
    
    # Prompting strategy
    prompt_type = st.selectbox(
        "Prompting Strategy",
        ["zero-shot", "few-shot", "cot"]
    )
    
    # Search mode
    search_mode = st.radio(
        "Search Mode",
        ["Text Only", "Include Images", "Images Only"]
    )
    
    st.divider()
    
    # Statistics
    st.header("📊 System Stats")
    st.metric("Text Chunks", text_vdb.index.ntotal)
    st.metric("Image Chunks", image_vdb.index.ntotal)

# Main content area
tab1, tab2 = st.tabs(["💬 Text Query", "🖼️ Image Query"])

# Text query tab
with tab1:
    st.header("Ask a Question")
    
    # Query input
    query = st.text_input(
        "Enter your question:",
        placeholder="What are the key financial metrics?",
        key="text_query"
    )
    
    # Search button
    if st.button("Search", key="text_search"):
        if query:
            with st.spinner("Searching..."):
                # Retrieve results
                search_images = search_mode == "Include Images"
                results = retriever.retrieve_text_query(
                    query, 
                    k=top_k, 
                    search_images=search_images
                )
                
                # Display results
                st.subheader("📄 Retrieved Results")
                
                for i, result in enumerate(results, 1):
                    with st.expander(
                        f"Result {i}: {result['source']} (Page {result['page']}) - "
                        f"Score: {result['score']:.4f}"
                    ):
                        if result['type'] == 'text':
                            st.text_area(
                                "Content",
                                result['content'][:500],
                                height=150,
                                key=f"content_{i}"
                            )
                        elif result['type'] in ['image', 'page_image']:
                            col1, col2 = st.columns([1, 2])
                            with col1:
                                try:
                                    img = Image.open(result['content'])
                                    st.image(img, use_column_width=True)
                                except:
                                    st.write("Image preview unavailable")
                            with col2:
                                if result.get('ocr_text'):
                                    st.text_area(
                                        "OCR Text",
                                        result['ocr_text'][:300],
                                        height=150,
                                        key=f"ocr_{i}"
                                    )
                
                # Generate answer
                st.subheader("🤖 Generated Answer")
                with st.spinner("Generating answer..."):
                    answer_result = llm.answer_with_rag(
                        query, 
                        retriever, 
                        prompt_type=prompt_type,
                        k=top_k
                    )
                    
                    st.info(answer_result['answer'])
                    
                    # Show metadata
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Response Time", f"{answer_result['response_time']:.2f}s")
                    with col2:
                        st.metric("Prompt Type", prompt_type)
                    with col3:
                        st.metric("Chunks Used", len(results))
        else:
            st.warning("Please enter a question")

# Image query tab
with tab2:
    st.header("Search with an Image")
    
    # Image upload
    uploaded_file = st.file_uploader(
        "Upload an image",
        type=['png', 'jpg', 'jpeg'],
        key="image_upload"
    )
    
    if uploaded_file:
        # Display uploaded image
        col1, col2 = st.columns([1, 2])
        with col1:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_column_width=True)
        
        with col2:
            if st.button("Search Similar Images", key="image_search"):
                with st.spinner("Searching..."):
                    # Save temporary file
                    temp_path = "temp_query_image.jpg"
                    image.save(temp_path)
                    
                    # Search
                    results = retriever.retrieve_image_query(temp_path, k=top_k)
                    
                    # Display results
                    st.subheader("Similar Images")
                    
                    cols = st.columns(3)
                    for i, result in enumerate(results[:6]):
                        with cols[i % 3]:
                            try:
                                img = Image.open(result['content'])
                                st.image(img, use_column_width=True)
                                st.caption(
                                    f"{result['source']}\n"
                                    f"Page {result['page']}\n"
                                    f"Score: {result['score']:.4f}"
                                )
                            except:
                                st.write("Image unavailable")
                    
                    # Cleanup
                    if os.path.exists(temp_path):
                        os.remove(temp_path)

# Footer
st.divider()
st.markdown(
    "Built with Streamlit | Multimodal RAG System | "
    "Powered by Sentence-BERT and CLIP"
)
