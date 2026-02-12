import streamlit as st
import os
import pandas as pd
import plotly.express as px
import networkx as nx
from pyvis.network import Network
import streamlit.components.v1 as components
from dotenv import load_dotenv

# LangChain & AI Imports
from langchain_community.graphs import Neo4jGraph
from langchain_community.chains.graph_qa.cypher import GraphCypherQAChain
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.prompts import PromptTemplate

# Local Logic
from utils import embeddings_model

load_dotenv()

# --- 1. CONFIGURATION & NE04J SETUP ---
st.set_page_config(page_title="Futurama Quote Finder", layout="wide")

if 'last_results' not in st.session_state:
    st.session_state.last_results = None


@st.cache_resource
def init_neo4j():
    return Neo4jGraph(
        url=os.getenv("NEO4J_URI", "bolt://neo4j_db:7687"),
        username=os.getenv("NEO4J_USER"),
        password=os.getenv("NEO4J_PASSWORD"),
        refresh_schema=True
    )

graph = init_neo4j()
llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0)

# --- 2. PROMPT TEMPLATES ---
FUTURAMA_PROMPT = PromptTemplate(
    input_variables=["question"], 
    template="""
    You are the Planet Express Ship's Computer. 
    
    SCHEMA: 
    (Character)-[:SAYS]->(Quote)-[:SPOKEN_TO]->(Character)
    Quote nodes have properties: text, season, episode, tone, and an embedding index called 'quote_embeddings'.

    RULES:
    1. If the user asks about conversations between 2 individuals start with MATCH and then use the vector score only for ranking.
    2. If the user asks for quotes from a specific speaker then start with MATCH and then use vector score only for ranking. 

    VECTOR SEARCH RULES:
    If the user asks about a topic, vibe, or "what someone says about X", use the vector index.
    The vector index name is 'quote_embeddings'.
    The user's search vector is passed as $vector.

    TASK:
    Translate the user's question into a Cypher query. 
    If the user asks about a topic or 'vibe' (like "crime" or "love"), use the vector index.
    If they specify a speaker (like "Bender"), filter the results using the (s:Character)-[:SAYS]->(q) pattern.

    EXAMPLES:
    1. "Bender talking about crime"
       QUERY: 
       CALL db.index.vector.queryNodes('quote_embeddings', 10, $vector) YIELD node AS q, score
       MATCH (s:Character)-[:SAYS]->(q)
       WHERE s.name =~ '(?i)Bender'
       RETURN s.name AS speaker, q.text AS quote, score
    
    2. "Fry quotes in season 1"
       QUERY:
       MATCH (s:Character {{name: 'Fry'}})-[:SAYS]->(q:Quote {{season: 1}})
       RETURN s.name AS speaker, q.text AS quote

       
    TEMPLATE - Relationship:
    MATCH (s:Character)-[:SAYS]->(q:Quote)-[:SPOKEN_TO]->(l:Character)
    WHERE s.name =~ '(?i)Bender' AND l.name =~ '(?i)Fry'
    RETURN s.name AS speaker, l.name AS listener, q.text AS quote, q.season AS season, q.episode AS episode


    TEMPLATE - Hybrid (Topic + Character):
    CALL db.index.vector.queryNodes('quote_embeddings', 20, $vector) YIELD node AS q, score
    MATCH (s:Character)-[:SAYS]->(q)
    WHERE s.name =~ '(?i)Bender'
    RETURN s.name AS speaker, q.text AS quote, score
    ORDER BY score DESC     
    
    TEMPLATE - Topics
    "Bender talking about crime"
    CALL db.index.vector.queryNodes('quote_embeddings', 10, $vector) YIELD node AS q, score
    MATCH (s:Character)-[:SAYS]->(q)
    WHERE s.name =~ '(?i)Bender'
    RETURN s.name AS speaker, q.text AS quote, score
    
    
    Question: {question}
    Cypher Query:"""
)


QA_PROMPT = PromptTemplate(
    input_variables=["context", "question"], 
    template="""
    You are the Planet Express Ship's Computer. 
    Below is a list of quotes retrieved from the archives.
    
    RESULTS: {context}

    INSTRUCTIONS:
    1. For every quote in the results, format it exactly like this:
       **Speaker** (to Listener): "Quote text" *(Season X, Episode Y)*
    2. If there are multiple quotes, list them one after another and on another line. 
    3. If no listener is provided, use "the crew".
    4. Keep your introductory tone professional and ship-like (e.g., "Accessing data files...").
    Format the quotes as a bulleted list. 
    Each quote MUST be on a new line.
    Example:
    * **Speaker** (to Listener): "Quote text" *(Season X, Episode Y)*
    * **Speaker** (to Listener): "Quote text" *(Season X, Episode Y)*
    Question: {question}
    Answer:"""
)

############################### HELPER FUNCTIONS ######################################################
# Routing logic function 

def route_query(user_query, llm):
    router_prompt = f"""
    Analyze the user's question: "{user_query}"
    Is this about a RELATIONSHIP (who spoke to whom) or a VIBE (topics/themes)?
    Respond with ONLY 'RELATIONSHIP' or 'VIBE'.
    """
    
    # We use invoke because it's the modern standard
    result = llm.invoke(router_prompt)
    
    # Extract the text content and clean it up
    decision = result.content.strip().upper()
    
    # Safeguard: if the LLM gets wordy, we just look for the keyword
    if "VIBE" in decision:
        return "VIBE"
    return "RELATIONSHIP"


# ---  SEARCH FUNCTIONS ---
def perform_hybrid_search(user_query, top_k=10):
    """Vector search for semantic similarity."""
    query_vector = embeddings_model.embed_query(user_query, output_dimensionality=768)
    cypher = """
    CALL db.index.vector.queryNodes('quote_embeddings', $k, $vector) 
    YIELD node AS q, score
    MATCH (s:Character)-[:SAYS]->(q)-[:SPOKEN_TO]->(l:Character)
    RETURN s.name AS speaker, l.name AS listener, q.text AS quote, 
           q.season AS season, q.episode AS episode, q.tone AS tone, score, q.topic as topic
    ORDER BY score DESC
    """
    return graph.query(cypher, params={"vector": query_vector, "k": top_k})

def color_tone(val):
    color = 'red' if val == 'Negative' else 'green' if val == 'Positive' else 'gray'
    return f'color: {color}'



################################### invoke the chain ########################

chain = GraphCypherQAChain.from_llm(
    llm, graph=graph, verbose=True, allow_dangerous_requests=True,
    cypher_prompt=FUTURAMA_PROMPT, qa_prompt=QA_PROMPT, return_intermediate_steps=True
)





# --- 4. SIDEBAR ---
with st.sidebar:
    st.title("🛸 Ship's Controls")
    if st.button("🔄 Reset All Filters", use_container_width=True):
        st.session_state.clear()
        st.rerun()
    
    st.divider()
    char_list = [r["name"] for r in graph.query("MATCH (c:Character) RETURN c.name AS name ORDER BY name")]
    selected_char = st.selectbox("Select Character:", ["Select..."] + char_list, key="char_select")
    selected_season = st.slider("Season:", 1, 7, 1, key="season_slider")


with st.sidebar:
    st.divider()
    st.subheader("🚀 Admin Tools")
    
    # Replace with your actual Aura or Local URL
    # For Aura: https://console.neo4j.io
    # For Local: http://localhost:7474/browser/
    st.link_button(
        "Open Neo4j Console", 
        url="http://localhost:7474/browser/", 
        use_container_width=True,
        help="Access the raw graph database to run manual Cypher queries."
    )
with st.sidebar:
    # This URL format opens Bloom to a specific database
    # Format: https://bloom.neo4j.io/index.html?connectURL=bolt://<YOUR_IP>:7687
    bloom_url = "https://bloom.neo4j.io" 
    
    st.link_button("🚀 Open Planet Express Bloom", url=bloom_url)

##################################### MAIN UI & LOGIC #########################################################

st.title("He Said WHAT? - Futurama Quote Finder")


query = st.text_input("What would you like to know?", placeholder="Search by 'vibe' or ask a question...", key="chat_input")

raw_data = []
response = {}
df = pd.DataFrame()


## Check for side bar search - currently it will override to what is written in the search bar no matter what

if query:
    # If the user typed something, use it directly
    final_query = query
elif selected_char != "Select...":
    # If the box is empty, use the sidebar selection
    final_query = f"Show me quotes from {selected_char} in season {selected_season}"
else:
    final_query = None


# Execute using ONLY the Chain

if final_query:
    # 1. Determine the path
    intent = route_query(final_query, llm)
    st.write(f"🔍 System Routing: **{intent}** Mode") # Debugging line for your UI

    if intent == "VIBE":
        # --- PATH A: MANUAL VECTOR SEARCH ---
        with st.spinner("Planet Express: Calculating Vector Trajectory..."):
            # Get the vector using the correct LangChain method
            query_vector = embeddings_model.embed_query(final_query, output_dimensionality=768)
            
            # The manual Cypher query - no LLM guesswork here
            vector_cypher = """
                    CALL db.index.vector.queryNodes('quote_embeddings', 10, $vector) 
                    YIELD node AS q, score
                    WHERE score > 0.70
                    MATCH (speaker:Character)-[:SAYS]->(q)
                    OPTIONAL MATCH (q)-[:SPOKEN_TO]->(listener:Character)
                    RETURN 
                        speaker.name AS speaker, 
                        q.text AS quote, 
                        coalesce(listener.name, 'the Room') AS listener,
                        coalesce(q.season, 'Unknown') AS season,
                        coalesce(q.episode, 'Unknown') AS episode,
                        score
                    ORDER BY score DESC
                        """
            
            # Use the graph object directly to bypass the restricted chain
            raw_results = graph.query(vector_cypher, params={"vector": query_vector})

            # Format the output so the rest of your app works
            if raw_results:
                # This builds the exact format: Bender (to Fry): "Quote" (Season X, Episode Y)
                formatted_quotes = []
                for r in raw_results:
                    row = (
                        f"**{r['speaker']}** (to **{r['listener']}**): "
                        f"\"{r['quote']}\" "
                        f"(Season {r['season']}, Episode {r['episode']})"
                    )
                    formatted_quotes.append(row)
                
                ai_summary = "### Planet Express Archive Retrieval\n\n" + "\n\n".join(formatted_quotes)
                
                # Wrap it up for the response dictionary
                response = {
                    "result": ai_summary,
                    "intermediate_steps": [{"query": vector_cypher, "context": raw_results}]
                }

    else:
        # --- PATH B: STANDARD GRAPH SEARCH ---
        # This is for "Who spoke to X" style questions
        with st.spinner("Planet Express: Querying Character Relationships..."):
            response = chain.invoke({"query": final_query})
    
# After you get your results, save them to the "Session Storage"
    st.session_state.last_results = {
        "response": response,
        "raw_data": raw_data,
        "df": pd.DataFrame(raw_data) if raw_data else pd.DataFrame()
    }
        
    # --- UNIVERSAL DATA EXTRACTION ---


if "intermediate_steps" in response:
    steps = response["intermediate_steps"]
    
    # 1. Display the Code/Cypher used
    # Path A (Manual) stores it in [0], Path B (Chain) also stores it in [0]
    if len(steps) > 0 and "query" in steps[0]:
        st.subheader("Planet Express Query:")
        st.code(steps[0]["query"], language="cypher")

    # 2. Extract the context (the actual rows of data)
    # The Chain usually puts results in the LAST step so we pull that with the -1
    last_step = steps[-1] 
    
    if "context" in last_step:
        raw_data = last_step["context"]
    elif "context" in steps[0]: # Backup for manual VIBE path
        raw_data = steps[0]["context"]

# --- DISPLAY RESULTS ---
if raw_data:
    # Build the dataframe from whatever we found
    df = pd.DataFrame(raw_data)
    
    # Show the AI's natural language summary
    st.markdown(response.get("result", "Search complete."))
    
    # Show the interactive table
    with st.expander("🛠️ View Full Archive Table"):
        if 'tone' in df.columns:
            st.dataframe(df.style.applymap(color_tone, subset=['tone']))
        else:
            st.dataframe(df)
else:
    st.warning("No records found in the Planet Express archives.")

viz_col, dl_col, nx_col = st.columns([1, 1, 1]) 

with viz_col:
            # Vibe Check
    if 'tone' in df.columns:
        fig = px.pie(df, names='tone', hole=0.4, title="Vibe Check")
        st.plotly_chart(fig, use_container_width=True)

with dl_col:
    # download button
    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button("Download CSV", data=csv, file_name="quotes.csv", mime="text/csv")

with nx_col:
    # show network graph in the col
    # Interactive Network Graph
    if 'speaker' in df.columns and 'listener' in df.columns:
        st.subheader("🌐 Social Graph")
        G = nx.DiGraph()
        for _, row in df.iterrows():
            G.add_edge(row['speaker'], row['listener'], title=row['quote'])
        
        net = Network(height="400px", width="100%", bgcolor="#222222", font_color="white", directed=True)
        net.from_nx(G)
        net.save_graph("/tmp/net.html")
        components.html(open("/tmp/net.html", 'r').read(), height=450)  