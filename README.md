# 🚀 Planet Express GraphRAG (v1.0.0)

**"Our crew is replaceable."**

Planet Express GraphRAG is a specialized search engine for the Futurama universe. It uses a **Graph-based Retrieval-Augmented Generation (GraphRAG)** architecture to answer questions by combining structured relationship data with high-dimensional vector "vibe" similarity searches.

**Why did you do this?**

Why did I do this? Well for one, I really like the show and it is infintiely quotable. For two, I really wanted to try to do something entertaining for myself after dealing with a world of boring AI slop. 

**How did it turn out?**

Does it work? Sure. 

Does it work well? That's up for debate. Let's call it an MVP. 

Do I ever plan to fix the bugs? No. I wasn't even paid to make this, I have better things to get distracted by. 

## Final Product

**Relational Search**

![Relationship Search](./screenshots/bender_fry.png)


**Semantic Search**

![Vibe Search](./screenshots/crew_crime.png)

## The Challenge

I like to give myself random constaints related to a project as I think that makes the overall project more interesting to solve. Limiting solutions can lead to more creative outcomes but it also mimics real-life scenarios more since business requirements often include restraints related to both time and cost. My goal was to minimize the cost of the project without adding a ton of extra time to do very tedious tasks. 

**Constraints**

1. Use as few tokens as possible including prompts
2. Utilize the simplest models as possible to ensure least cost
3. If given the choice between hard coding something and making the agent do it - choose hard code

## Selection Reasoning

I wanted a tool that could call quotes based on relationships (e.g. Fry told Bender) or based on the contents of the quote ( e.g. Give me all the quotes where Bender talks about crime). 

This creates two different kinds of questions:
1. Relationships
2. Vibe

To handle this, I chose to create two different paths for a question to be routed. To determine if a question is a relationship question of a vibe question, the query is sent to the LLM for categorization. This does add more calls to the LLM but there isn't much of a better choice without having to train and entire classification model from scratch with training data. It could be done but I think overall that was the correct choice. 

Once the type of question is determined the query is either sent to the Vibe or Relationship path which generate very different responses. 

As for why I chose Gemini? It was the simplest to implment and I already had the account made. I am not looking to do rocket science here, just learn something new. 


## Key Features

* **Dual-Path Routing:** 

    * **Relationship Path:** Uses LLM-generated Cypher to traverse the graph for factual connection questions (e.g., *"Who has Bender spoken to?"*).
    * **Vibe Path:** Uses Google’s `gemini-embedding-001` (optimized to 768 dimensions) to find dialogue based on semantic mood (e.g., *"Quotes about the crushing despair of delivery work"*).
* **Contextual Eavesdropping:** Unlike standard RAG, this system identifies the **Speaker**, the **Quote**, and the **Listener** via the `SPOKEN_TO` relationship.
* **Interactive Analytics:** Includes a color-coded data table and a custom CSV export tool for further analysis at Mars University. -- this has bugs and works about half the time. CSV Export is working though. 
* **Visual Exploration:** Direct integration with **Neo4j Bloom** for deep-link graph visualization. However, currently not working because I am tired of signing up for things. 


## Tech Stack

* **Frontend:** [Streamlit](https://streamlit.io/)
* **Database:** [Neo4j AuraDB](https://neo4j.com/cloud/aura/) (Graph + Vector)
* **LLM/Embeddings:** [Google Gemini 1.5 Flash](https://aistudio.google.com/)
* **Orchestration:** [LangChain](https://www.langchain.com/)

## ⚙️ Setup & Installation

### Containers
The whole thing is containerized using docker to make running it as simple as possible. 

### Neo4j Vector Index Requirement
The "Vibe" path requires a specific Vector Index to be present in your Neo4j instance. Run the following command in your Neo4j Browser/Console:

```cypher
CREATE VECTOR INDEX quote_embeddings IF NOT EXISTS
FOR (n:Quote) ON (n.embedding)
OPTIONS {indexConfig: {
 `vector.dimensions`: 768,
 `vector.similarity_function`: 'cosine'
}};
```

## Lessons Learned

* My god do I have notes on this whole process. I used gemini to help solve problems and this might count more as a vibe coded mess but I do take extensive notes on the whole process. Like learning about how to selectivly run certain services as opposed to the whole thing over and over again. Pro-tip: be sure to do that or else you are gonna burn through those tokens just dealing with simple interface changes. 

* I think this took a total of about 10 hours from the first thought that came to my mind. I think the documentation on how to functionally put these things together is just crap. Everything is disjointed and LangChain documentation looks like it was just written to hurt you. Who hurt you, LandChain? Who HURT you?

* Prompt templates are wide and varied. I think the field needs to cement itself on prompt templates and actually have real requirements. The more vauge I was the more awful things turned out.

## Known Issues

I ran as much testing as I could but already noted some errors that I had. 

1. Data duplication when I accidently re-ran the seed script without clear the database first. Oops.

2. Questions about seasons are still poorly handled. I don't know if I am motivated enough to handle that today. 

3. If there's anything in the prompt box, the app prioritizes that instead of what ever was run last. If you attempt to use the side bar search, you need to clear the prompt box first. 

