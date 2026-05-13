import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Load security keys from .env
load_dotenv()

def load_and_split_data():
    # 2. Point to your PDF file in the data folder
    loader = PyPDFLoader("data/knowledge_base.pdf")
    
    print("Loading document...")
    raw_documents = loader.load()
    
    # 3. Initialize the Text Splitter
    # chunk_size is the length of each piece
    # chunk_overlap ensures no context is lost at the edges
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=100
    )
    
    print("Splitting into chunks...")
    chunks = text_splitter.split_documents(raw_documents)
    
    print(f"Success! Created {len(chunks)} document chunks.")
    return chunks

if __name__ == "__main__":
    load_and_split_data()