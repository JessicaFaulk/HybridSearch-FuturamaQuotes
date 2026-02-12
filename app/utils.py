# utils.py


from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.messages import HumanMessage
import json

import re

## picking some models here but looking to keep this cheap
embeddings_model = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001", 
    client_options={"api_version": "v1"},
    task_type="retrieval_document"
)

llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", max_retries = 2, timeout = 60)

def clean_quote_for_embedding(text):
    """
    Refines the text before it hits the embedding model.
    Removes character names if they are part of the string 'Bender: Hello' -> 'Hello'
    """
    # Remove "Character Name: " prefix if it exists
    text = re.sub(r'^[A-Za-z\s\.\']+\:\s*', '', text)
    # Convert to lowercase to reduce vector variance
    text = text.lower().strip()
    return text

# do the dew my friends
def get_embeddings(texts):
    """Batch convert texts to vectors."""
    return embeddings_model.embed_documents(texts, output_dimensionality=768)

async def get_topics_and_tones(quotes_batch):
    """Ask Gemini to categorize a batch of quotes at once to save time."""
    quote_texts = "\n".join([f"- {q}" for q in quotes_batch])
    prompt = f"""Analyze these quotes and return a JSON list of objects with 'topic' and 'tone'. 
    Topics should be one word (e.g. Love, Science, Crime, Money). 
    Tones should be Positive, Negative, or Neutral.
    
    Quotes:
    {quote_texts}
    """
    response = await llm.ainvoke([HumanMessage(content=prompt)])
    # Basic cleaning of the response to ensure valid JSON
    content = response.content.replace("```json", "").replace("```", "").strip()
    return json.loads(content)