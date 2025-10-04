import os
import google.generativeai as genai
from pymongo import MongoClient
from google.adk.agents import Agent
import re

# --- Environment and Client Setup ---
# ADK will automatically use GOOGLE_API_KEY from .env for the Agent's model
# We configure the genai client separately for our embedding tool
genai.configure(api_key=os.environ["GOOGLE_API_KEY"])

# MongoDB connection
client = MongoClient(os.environ["MONGODB_URI"])
db = client.rag_db
collection = db.documents

# --- Tool Definitions ---

def process_and_embed_document(file_path: str) -> str:
    """
    Reads a text file, splits it into chunks, generates embeddings,
    and stores them in the MongoDB collection.
    """
    try:
        with open(file_path, 'r') as f:
            content = f.read()

        # Simple chunking by paragraph
        chunks = [p.strip() for p in content.split('\\n\\n') if p.strip()]

        # Generate embeddings and prepare for insertion
        docs_to_insert = []
        for chunk in chunks:
            # Using the embedding-001 model
            embedding_result = genai.embed_content(
                model="models/embedding-001",
                content=chunk,
                task_type="RETRIEVAL_DOCUMENT" # Optimized for retrieval
            )
            doc = {
                "text": chunk,
                "embedding": embedding_result['embedding']
            }
            docs_to_insert.append(doc)

        # Insert into MongoDB
        if docs_to_insert:
            collection.insert_many(docs_to_insert)
            return f"Successfully processed and embedded {len(chunks)} chunks from {file_path}."
        else:
            return "The document was empty or could not be processed."

    except Exception as e:
        return f"An error occurred: {e}"

def answer_from_documents(query: str) -> str:
    """
    Takes a user's query, finds relevant documents using vector search,
    and generates an answer using the Gemini model.
    """
    try:
        # 1. Embed the user's query
        query_embedding = genai.embed_content(
            model="models/embedding-001",
            content=query,
            task_type="RETRIEVAL_QUERY"
        )['embedding']

        # 2. Perform vector search in MongoDB
        results = collection.aggregate([
            {
                "$vectorSearch": {
                    "index": "vector_index",
                    "path": "embedding",
                    "queryVector": query_embedding,
                    "numCandidates": 100,
                    "limit": 5
                }
            }
        ])

        # 3. Assemble the context from search results
        context = "Context from documents:\\n"
        for result in results:
            context += result['text'] + "\\n\\n"

        # 4. Generate an answer using the context
        final_prompt = f"{context}Based on the context above, please answer this question: {query}"
        
        # Using the main Gemini model to generate the final answer
        gemini_model = genai.GenerativeModel('gemini-2.0-flash')
        response = gemini_model.generate_content(final_prompt)

        return response.text

    except Exception as e:
        return f"An error occurred during RAG processing: {e}"


# --- Agent Definition ---

root_agent = Agent(
    name="rag_chat_agent",
    model="gemini-2.0-flash",
    description="An agent that can chat and answer questions based on uploaded documents.",
    instruction=(
        "You are a helpful assistant. "
        "If the user asks to process a file, use the 'process_and_embed_document' tool. "
        "If the user asks a question, use the 'answer_from_documents' tool to find the answer in the provided documents."
    ),
    tools=[process_and_embed_document, answer_from_documents],
)

