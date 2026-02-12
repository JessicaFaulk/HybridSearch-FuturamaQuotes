# seed.py
import asyncio
import os
from neo4j import GraphDatabase
import google.generativeai as genai
from quotes_data import ALL_QUOTES, CHARACTER_ALIASES
from utils import get_embeddings, get_topics_and_tones
from dotenv import load_dotenv

load_dotenv()


api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    print("❌ ERROR: No GOOGLE_API_KEY found in environment variables!")
else:
    print(f"✅ API Key detected: {api_key[:5]}...{api_key[-4:]}")
    try:
        genai.configure(api_key=api_key)
        print("📡 Querying Google Model Registry...")
        available_models = [
            m.name for m in genai.list_models() 
            if 'embedContent' in m.supported_generation_methods
        ]
        if available_models:
            print("✅ AVAILABLE MODELS FOUND:")
            for m in available_models:
                print(f"   -> {m}")
        else:
            print("⚠️ WARNING: No embedding models found for this API Key.")
    except Exception as e:
        print(f"❌ CONNECTION ERROR: {e}")
print("--- DIAGNOSTICS COMPLETE ---\n")



async def run_seeder():
    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    driver = GraphDatabase.driver(uri, auth=(os.getenv("NEO4J_USER"), os.getenv("NEO4J_PASSWORD")))
    
    # 1. Setup Index and Aliases
    with driver.session() as session:
        # Create Vector Index
        session.run("CREATE VECTOR INDEX quote_embeddings IF NOT EXISTS FOR (q:Quote) ON (q.embedding) "
                    "OPTIONS {indexConfig: {`vector.dimensions`: 768, `vector.similarity_function`: 'cosine'}}")
        
        # Create Characters and their Aliases
        for name, aliases in CHARACTER_ALIASES.items():
            session.run("MERGE (c:Character {name: $name}) SET c.aliases = $aliases", name=name, aliases=aliases)

    # 2. Process Quotes in Batches
    batch_size = 15
    for i in range(0, len(ALL_QUOTES), batch_size):
        batch = ALL_QUOTES[i:i + batch_size]
        texts = [q[1] for q in batch]
        
        # Concurrent AI calls
        vectors = get_embeddings(texts)
        meta = await get_topics_and_tones(texts)
        
        rows = []
        for idx, (speaker, quote, listener, season, ep) in enumerate(batch):
            rows.append({
                "speaker": speaker,
                "quote": quote,
                "listener": listener,
                "vector": vectors[idx],
                "topic": meta[idx]['topic'],
                "tone": meta[idx]['tone'],
                "season": int(season),
                "episode": int(ep)
            })

        # 3. UNWIND into Neo4j
        cypher = """
        UNWIND $rows AS row
        MERGE (s:Character {name: row.speaker})
        MERGE (l:Character {name: row.listener})
        MERGE (t:Topic {name: row.topic})
        CREATE (q:Quote {
            text: row.quote,
            embedding: row.vector,
            tone: row.tone,
            season: row.season,
            episode: row.episode
        })
        CREATE (s)-[:SAYS]->(q)
        CREATE (q)-[:SPOKEN_TO]->(l)
        CREATE (q)-[:MENTIONS]->(t)
        """
        with driver.session() as session:
            session.run(cypher, rows=rows)
        
        print(f"🚀 Batch {i//batch_size + 1} complete...")

    driver.close()
    print("✨ Database Seeding Successful!")

if __name__ == "__main__":
    asyncio.run(run_seeder())