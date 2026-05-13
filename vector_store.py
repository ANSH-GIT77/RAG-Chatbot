import os
import time
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone
from google import genai
from google.genai import types

# 1. Load API Keys
load_dotenv()

def ingest_data():
    # Load and Split PDF
    loader = PyPDFLoader("data/GLOF_Paper.pdf") 
    data = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    docs = text_splitter.split_documents(data)

    # Initialize Google and Pinecone Clients
    google_client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    index = pc.Index(os.getenv("PINECONE_INDEX_NAME"))

    print(f"Starting upload of {len(docs)} chunks to {os.getenv('PINECONE_INDEX_NAME')}...")

    # Process in small batches to stay under the 100 RPM quota
    batch_size = 50 
    for i in range(0, len(docs), batch_size):
        batch_docs = docs[i : i + batch_size]
        texts = [doc.page_content for doc in batch_docs]
        
        # 2. Get embeddings directly from Google SDK (Forces 768 dimensions)
        result = google_client.models.embed_content(
            model="gemini-embedding-2-preview",
            contents=texts,
            config=types.EmbedContentConfig(output_dimensionality=768)
        )
        
        # Prepare vectors for Pinecone
        vectors_to_upsert = []
        for j, emb in enumerate(result.embeddings):
            vectors_to_upsert.append({
                "id": f"chunk_{i + j}",
                "values": emb.values,
                "metadata": {"text": texts[j]}
            })

        # 3. Upsert to Pinecone
        index.upsert(vectors=vectors_to_upsert)
        
        print(f"Uploaded batch {i//batch_size + 1}...")
        
        # Wait to avoid 429 Quota limits
        if i + batch_size < len(docs):
            time.sleep(30) 
    
    print("\nSuccess! Your GLOF knowledge base is officially live.")

if __name__ == "__main__":
    ingest_data()