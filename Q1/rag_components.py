# Standard library
import time
import pickle
from typing import List, Dict, Tuple

# Third-party / scientific
import numpy as np
import torch
from PIL import Image

# Transformers / models
from sentence_transformers import SentenceTransformer
from transformers import (
    CLIPModel,
    CLIPProcessor,
    AutoTokenizer,
    AutoModelForCausalLM,
)

# Vector DB
import faiss


class Config:
    """Configuration class for the RAG system"""
    
    # Paths
    DATA_DIR = "./data"
    OUTPUT_DIR = "./output"
    VECTOR_DB_DIR = "./vector_db"
    IMAGES_DIR = "./extracted_images"
    
    # Model names
    TEXT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
    
    # Embedding dimensions
    TEXT_EMBED_DIM = 384  # all-MiniLM-L6-v2
    IMAGE_EMBED_DIM = 512  # CLIP
    
    # Chunking parameters
    TEXT_CHUNK_SIZE = 500  # characters
    TEXT_CHUNK_OVERLAP = 100
    
    # Retrieval parameters
    TOP_K = 5
    
    # Evaluation parameters

class TextEmbedder:
    """Generate embeddings for text using Sentence-BERT"""
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        print(f"Loading text embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.embed_dim = self.model.get_sentence_embedding_dimension()
        print(f"✓ Text embedding model loaded (dimension: {self.embed_dim})")
    
    def embed_text(self, text: str) -> np.ndarray:
        """
        Generate embedding for a single text
        
        Args:
            text: Input text
            
        Returns:
            Embedding vector
        """
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding
    
    def embed_batch(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Generate embeddings for a batch of texts
        
        Args:
            texts: List of input texts
            batch_size: Batch size for encoding
            
        Returns:
            Array of embedding vectors
        """
        embeddings = self.model.encode(
            texts, 
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        return embeddings
    

class ImageEmbedder:
    """Generate embeddings for images using CLIP"""
    
    def __init__(self, model_name: str = "openai/clip-vit-base-patch32"):
        print(f"Loading image embedding model: {model_name}")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.embed_dim = self.model.config.projection_dim
        print(f"✓ Image embedding model loaded (dimension: {self.embed_dim}, device: {self.device})")
    
    def embed_image(self, image_path: str) -> np.ndarray:
        """
        Generate embedding for a single image
        
        Args:
            image_path: Path to image file
            
        Returns:
            Embedding vector
        """
        try:
            image = Image.open(image_path).convert('RGB')
            inputs = self.processor(images=image, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                image_features = self.model.get_image_features(**inputs)
                embedding = image_features.cpu().numpy().flatten()
            
            return embedding
        except Exception as e:
            print(f"✗ Error embedding image {image_path}: {e}")
            return np.zeros(self.embed_dim)
    
    def embed_text(self, text: str) -> np.ndarray:
        """
        Generate embedding for text using CLIP (for multimodal search)
        
        Args:
            text: Input text
            
        Returns:
            Embedding vector
        """
        inputs = self.processor(text=text, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            text_features = self.model.get_text_features(**inputs)
            embedding = text_features.cpu().numpy().flatten()
        
        return embedding
    

class FAISSVectorDB:
    """FAISS-based vector database for similarity search"""
    
    def __init__(self, embedding_dim: int):
        self.embedding_dim = embedding_dim
        self.index = faiss.IndexFlatL2(embedding_dim)
        self.metadata = []
        self.embeddings = []
    
    def add_vectors(self, embeddings: np.ndarray, metadata: List[Dict]):
        """
        Add vectors to the index
        
        Args:
            embeddings: Array of embedding vectors
            metadata: List of metadata dictionaries
        """
        if len(embeddings) != len(metadata):
            raise ValueError("Number of embeddings must match metadata")
        
        # Normalize embeddings for cosine similarity
        embeddings_normalized = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        
        self.index.add(embeddings_normalized.astype('float32'))
        self.metadata.extend(metadata)
        self.embeddings.extend(embeddings_normalized)
        
        print(f"✓ Added {len(embeddings)} vectors to index (total: {self.index.ntotal})")
    
    def search(self, query_embedding: np.ndarray, k: int = 5) -> Tuple[List[float], List[Dict]]:
        """
        Search for similar vectors
        
        Args:
            query_embedding: Query vector
            k: Number of results to return
            
        Returns:
            Tuple of (distances, metadata)
        """
        # Normalize query
        query_normalized = query_embedding / np.linalg.norm(query_embedding)
        query_normalized = query_normalized.reshape(1, -1).astype('float32')
        
        distances, indices = self.index.search(query_normalized, k)
        
        results_metadata = []
        for idx in indices[0]:
            if idx < len(self.metadata):
                results_metadata.append(self.metadata[idx])
        
        # Convert L2 distances to similarity scores (1 - normalized_distance)
        similarities = 1 - (distances[0] / 2)  # Convert L2 to cosine similarity
        
        return similarities.tolist(), results_metadata
    
    def save(self, filepath: str):
        """Save index and metadata to disk"""
        faiss.write_index(self.index, filepath)
        metadata_path = filepath.replace('.index', '_metadata.pkl')
        with open(metadata_path, 'wb') as f:
            pickle.dump({'metadata': self.metadata, 'embeddings': self.embeddings}, f)
        print(f"✓ Saved vector database to {filepath}")
    
    def load(self, filepath: str):
        """Load index and metadata from disk"""
        self.index = faiss.read_index(filepath)
        metadata_path = filepath.replace('.index', '_metadata.pkl')
        with open(metadata_path, 'rb') as f:
            data = pickle.load(f)
            self.metadata = data['metadata']
            self.embeddings = data['embeddings']
        print(f"✓ Loaded vector database from {filepath}")

class MultimodalRetriever:
    """Retrieval system for multimodal queries"""
    
    def __init__(self, text_vdb: FAISSVectorDB, image_vdb: FAISSVectorDB,
                 text_embedder: TextEmbedder, image_embedder: ImageEmbedder):
        self.text_vdb = text_vdb
        self.image_vdb = image_vdb
        self.text_embedder = text_embedder
        self.image_embedder = image_embedder
    
    def retrieve_text_query(self, query: str, k: int = 5, 
                           search_images: bool = True) -> List[Dict]:
        """
        Retrieve relevant chunks for a text query
        
        Args:
            query: Text query
            k: Number of results
            search_images: Whether to search image database
            
        Returns:
            List of retrieved chunks with scores
        """
        results = []
        
        # Search text database
        text_embedding = self.text_embedder.embed_text(query)
        text_scores, text_metadata = self.text_vdb.search(text_embedding, k)
        
        for score, metadata in zip(text_scores, text_metadata):
            result = metadata.copy()
            result['score'] = float(score)
            result['search_type'] = 'text'
            results.append(result)
        
        # Search image database using CLIP text encoder
        if search_images:
            image_text_embedding = self.image_embedder.embed_text(query)
            image_scores, image_metadata = self.image_vdb.search(image_text_embedding, k)
            
            for score, metadata in zip(image_scores, image_metadata):
                result = metadata.copy()
                result['score'] = float(score)
                result['search_type'] = 'image'
                results.append(result)
        
        # Sort by score
        results.sort(key=lambda x: x['score'], reverse=True)
        
        return results[:k * 2]  # Return top results from both
    
    def retrieve_image_query(self, image_path: str, k: int = 5) -> List[Dict]:
        """
        Retrieve relevant chunks for an image query
        
        Args:
            image_path: Path to query image
            k: Number of results
            
        Returns:
            List of retrieved chunks with scores
        """
        results = []
        
        # Generate image embedding
        image_embedding = self.image_embedder.embed_image(image_path)
        
        # Search image database
        image_scores, image_metadata = self.image_vdb.search(image_embedding, k)
        
        for score, metadata in zip(image_scores, image_metadata):
            result = metadata.copy()
            result['score'] = float(score)
            result['search_type'] = 'image'
            results.append(result)
        
        return results
    
    def format_results(self, results: List[Dict]) -> str:
        """
        Format retrieval results for display
        
        Args:
            results: List of retrieved chunks
            
        Returns:
            Formatted string
        """
        output = []
        output.append(f"Retrieved {len(results)} relevant chunks:\n")
        
        for i, result in enumerate(results, 1):
            output.append(f"\n--- Result {i} ---")
            output.append(f"Type: {result['type']}")
            output.append(f"Source: {result['source']}")
            output.append(f"Page: {result['page']}")
            output.append(f"Score: {result['score']:.4f}")
            
            if result['type'] == 'text':
                content_preview = result['content'][:200] + "..."
                output.append(f"Content: {content_preview}")
            elif result['type'] in ['image', 'page_image']:
                output.append(f"Image: {result['content']}")
                if 'ocr_text' in result and result['ocr_text']:
                    ocr_preview = result['ocr_text'][:150] + "..."
                    output.append(f"OCR Text: {ocr_preview}")
        
        return "\n".join(output)
    

# -------------------------
# Model ID
DEFAULT_MODEL_ID = "google/gemma-3-1b-it"
# -------------------------

class LLMIntegration:
    """
    Language Model integration using native Transformers AutoModelForCausalLM.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL_ID):
        self.model_name = model_name
        
        print(f"Loading tokenizer & model '{model_name}'...")

        # 1. Load Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        # 2. Load Model
        # CRITICAL FOR GTX 1060 3GB: We use torch.float16 to cut memory usage in half.
        # device_map="auto" will automatically put it on your GPU.
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, 
            torch_dtype=torch.float16,
            device_map="auto" 
        )

        print(f"✓ LLM Integration initialized.")
        print(f"  Device: {self.model.device}")
        print(f"  Dtype: {self.model.dtype}")

    def create_context_from_chunks(self, chunks: List[Dict]) -> str:
        """Combines retrieved chunks into a single context string."""
        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            source = chunk.get('source', 'unknown')
            page = chunk.get('page', '-')
            context_parts.append(f"\n--- Source {i} ({source}, Page {page}) ---")
            
            if chunk.get('type') == 'text':
                context_parts.append(chunk.get('content', '')[:800]) # Truncate long chunks
            elif chunk.get('type') in ['image', 'page_image']:
                if chunk.get('ocr_text'):
                    context_parts.append(f"[Image Text]: {chunk['ocr_text'][:500]}")
                else:
                    context_parts.append(f"[Image]: {chunk.get('content', '')}")
                    
        return "\n".join(context_parts)

    # --- Prompt Strategies (Returning Message Lists for Chat Template) ---

    def zero_shot_prompt(self, query: str, context: str) -> List[Dict]:
        return [
            {"role": "user", "content": f"""You are a helpful assistant. Answer the question based ONLY on the provided context.

Context:
{context}

Question: {query}"""}
        ]

    def few_shot_prompt(self, query: str, context: str) -> List[Dict]:
        return [
            {"role": "user", "content": f"""Answer the question based on the context.

Example 1:
Context: The Q3 revenue was $15M.
Question: What was Q3 revenue?
Answer: The revenue for Q3 was $15 million.

Context:
{context}

Question: {query}"""}
        ]

    def chain_of_thought_prompt(self, query: str, context: str) -> List[Dict]:
        return [
            {"role": "user", "content": f"""Answer the question using step-by-step reasoning based on the context.

Context:
{context}

Question: {query}

Please think step-by-step regarding the context provided, then give the answer."""}
        ]

    def generate_response(self, messages: List[Dict], max_new_tokens: int = 256) -> str:
        """
        Generates response using apply_chat_template and model.generate
        """
        # 1. Apply Chat Template & Tokenize
        inputs = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)

        # 2. Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs, 
                max_new_tokens=max_new_tokens,
                do_sample=True, # Add some variety
                temperature=0.1 # Keep it factual for RAG
            )

        # 3. Decode (Slicing off the input tokens to get only new text)
        # This is the specific logic from your request
        generated_text = self.tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
        
        return generated_text.strip()

    def answer_with_rag(self, query: str, retriever, prompt_type: str = "zero-shot", k: int = 3) -> Dict:
        start_time = time.time()

        # 1. Retrieve
        retrieved_chunks = retriever.retrieve_text_query(query, k=k)
        context = self.create_context_from_chunks(retrieved_chunks)

        # 2. select Prompt Strategy
        if prompt_type == "zero-shot":
            messages = self.zero_shot_prompt(query, context)
        elif prompt_type == "few-shot":
            messages = self.few_shot_prompt(query, context)
        elif prompt_type == "cot":
            messages = self.chain_of_thought_prompt(query, context)
        else:
            messages = self.zero_shot_prompt(query, context)

        # 3. Generate
        answer = self.generate_response(messages)
        response_time = time.time() - start_time

        return {
            'query': query,
            'answer': answer,
            'prompt_type': prompt_type,
            'retrieved_chunks': retrieved_chunks,
            'context': context,
            'full_prompt': str(messages), 
            'response_time': response_time
        }