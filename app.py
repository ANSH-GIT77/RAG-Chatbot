import os
from click import prompt
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pinecone import Pinecone

# 1. Setup
load_dotenv()
google_client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index = pc.Index(os.getenv("PINECONE_INDEX_NAME"))

st.set_page_config(page_title="GLOF AI Assistant", layout="wide")

# 2. Sidebar for Project Info
with st.sidebar:
    st.title("Project Status")
    st.success("Knowledge Base: Connected")
    st.info("System: AI-Powered GLOF Early Warning & Monitoring")

st.title("🏔️ GLOF Early Warning Assistant")
st.markdown("Ask technical questions about detection, amphibious rovers, or NVIDIA Jetson integration.")

# 3. RAG Logic
def get_response(query):
    # Get Embeddings (768 dimensions)
    res = google_client.models.embed_content(
        model="gemini-embedding-2-preview",
        contents=query,
        config=types.EmbedContentConfig(output_dimensionality=768)
    )
    
    # Search Pinecone
    results = index.query(vector=res.embeddings[0].values, top_k=3, include_metadata=True)
    context = "\n\n".join([m['metadata']['text'] for m in results['matches']])
    
    # Generate Response
    prompt = f"Use this technical context to answer: {query}\n\nCONTEXT:\n{context}"
    # The current standard for the 2026 Free Tier
    answer = google_client.models.generate_content(
    model="gemini-3-flash-preview", 
    contents=prompt
)
    
    return answer.text, results['matches']

# 4. Chat UI
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("How does the system detect floods?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Analyzing GLOF data..."):
            response, sources = get_response(prompt)
            st.markdown(response)
            
            # Show sources in an expander for transparency
            with st.expander("View Source Context"):
                for s in sources:
                    st.write(f"**Score: {s['score']:.4f}**")
                    st.write(s['metadata']['text'])
                    st.divider()
                    
        st.session_state.messages.append({"role": "assistant", "content": response})