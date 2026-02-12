import os
from dotenv import load_dotenv
from langchain_community.graphs import Neo4jGraph
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.chains.graph_qa.cypher import GraphCypherQAChain
from langchain_core.prompts import PromptTemplate

load_dotenv()

# 1. Setup Connection
graph = Neo4jGraph(
    url=os.getenv("NEO4J_URI", "bolt://neo4j:7687"),
    username=os.getenv("NEO4J_USER"),
    password=os.getenv("NEO4J_PASSWORD")
)

llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0)

# 2. Import your template (Paste your futurama_template here)
from main import FUTURAMA_PROMPT # Or paste the template string directly

chain = GraphCypherQAChain.from_llm(
    llm, 
    graph=graph, 
    cypher_prompt=FUTURAMA_PROMPT,
    verbose=True, # We want to see the Cypher it generates!
    allow_dangerous_requests=True
)

# 3. Define the Test Battery
test_queries = [
    {
        "name": "Alias Test",
        "question": "What did 'The Lobster' say?",
        "goal": "Verify it maps 'The Lobster' to Dr. Zoidberg using aliases."
    },
    {
        "name": "Case Sensitivity & Regex Test",
        "question": "what did bender say in season 1?",
        "goal": "Verify lowercase 'bender' works and filters by integer season."
    },
    {
        "name": "Metadata Context Test",
        "question": "Find a quote from season 2 episode 12.",
        "goal": "Verify it can handle multiple integer filters at once."
    },
    {
        "name": "Target Character Test",
        "question": "What did Fry say to Leela?",
        "goal": "Verify it correctly identifies both c1 (speaker) and c2 (target)."
    },
    {
        "name": "Aggregation Test",
        "question": "Who has the most quotes in the database?",
        "goal": "Verify COUNT() and ORDER BY logic."
    }
]

def run_smoke_test():
    print("🚀 Starting Planet Express Smoke Test...\n")
    for i, test in enumerate(test_queries, 1):
        print(f"--- TEST {i}: {test['name']} ---")
        print(f"Question: {test['question']}")
        print(f"Expected Goal: {test['goal']}")
        
        try:
            response = chain.invoke({"query": test["question"]})
            print(f"FINAL RESULT: {response['result']}\n")
        except Exception as e:
            print(f"❌ FAILED: {str(e)}\n")

if __name__ == "__main__":
    run_smoke_test()