import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain.chains import RetrievalQA

# 1. Load your secure API keys from .env
load_dotenv()

def start_chat():
    # 2. Initialize the 'Brain' (Gemini 1.5 Flash)
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash")
    
    # 3. Connect to your GLOF knowledge base in Pinecone
    embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
    vectorstore = PineconeVectorStore(
        index_name=os.getenv("PINECONE_INDEX_NAME"), 
        embedding=embeddings
    )
    
    # 4. Create the RAG Chain
    # This automatically searches the PDF for facts before answering
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever()
    )
    
    print("\n--- GLOF AI ASSISTANT READY ---")
    print("Type 'exit' to stop the chat.")
    
    while True:
        user_input = input("\nAsk a question about GLOFs: ")
        if user_input.lower() == 'exit':
            break
            
        # Get the answer from your PDF data
        response = qa_chain.invoke(user_input)
        print(f"\nAI (based on your PDF): {response['result']}")

if __name__ == "__main__":
    start_chat()