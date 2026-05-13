# AI-Powered GLOF Early Warning & Monitoring Assistant

### 🏔️ Project Overview

This project is an intelligent, context-aware chatbot designed to assist in the technical monitoring and disaster mitigation of **Glacial Lake Outburst Floods (GLOFs)**. Built using the **Retrieval-Augmented Generation (RAG)** architecture, the system allows users to query complex technical documents (NDMA Guidelines) and receive precise, grounded answers regarding flood parameters, monitoring sensors, and mitigation strategies.

---

### 🛠️ Tech Stack & Methodology

| Component | Technology | Description |
| --- | --- | --- |
| **LLM** | Gemini 3.1 Flash | High-speed, high-reasoning model for generating answers. |
| **Embeddings** | Gemini Embedding 2 | Used with Matryoshka Representation Learning (MRL). |
| **Vector Database** | Pinecone | Serverless index for high-speed similarity search. |
| **Framework** | LangChain | Orchestrates the data pipeline and retrieval logic. |
| **UI** | Streamlit | Provides a clean, interactive chat interface. |

**Methodology:**

1. **Data Ingestion:** Technical PDFs are loaded and split into 1,000-character chunks with a 100-character overlap.
2. **Embedding & Truncation:** Chunks are converted into vectors using `gemini-embedding-2-preview`. We explicitly enforced an **output dimensionality of 768** to optimize storage and match the Pinecone index.
3. **Retrieval:** When a user asks a question, the query is embedded and a similarity search is performed in Pinecone to retrieve the Top-3 most relevant context snippets.
4. **Augmentation:** The LLM generates a response strictly based on the retrieved snippets to prevent "AI hallucinations."

---

### 🚀 Installation & Setup

1. **Clone the Repository:**
```bash
git clone https://github.com/your-username/RAG_Chatbot_Project.git
cd RAG_Chatbot_Project

```


2. **Create a Virtual Environment:**
```bash
python -m venv venv
.\venv\Scripts\activate

```


3. **Install Dependencies:**
```bash
pip install -r requirements.txt
# Or manually:
pip install streamlit google-genai pinecone-client python-dotenv langchain-community pypdf langchain-text-splitters

```


4. **Environment Variables:**
Create a `.env` file in the root directory and add your keys:
```env
GOOGLE_API_KEY=your_google_api_key_here
PINECONE_API_KEY=your_pinecone_api_key_here
PINECONE_INDEX_NAME=glof-index

```



---

### 📈 Usage Instructions

1. **Index the Data:** Run the vector store script to process the PDF and upload vectors to Pinecone.
```bash
python vector_store.py

```


2. **Launch the Chatbot:**
Run the Streamlit application.
```bash
streamlit run app.py

```



---

### 🛡️ Security Note

This project utilizes a `.env` file for API key management. The `.env` file is excluded from version control via `.gitignore` to ensure that sensitive credentials for Google AI and Pinecone remain private and secure.

---

### 📊 Deliverables (For Output Report)

* **System Architecture:** PDF → Recursive Text Splitting → Google Embeddings (768D) → Pinecone DB → Gemini 3.1 Flash.
* **Performance:** The bot demonstrates high accuracy in retrieving specific numerical parameters (e.g., flow velocity $v > 1$ m/s) from the NDMA guidelines.

---
