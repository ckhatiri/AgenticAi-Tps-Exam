## Auteure

Chahrazad Khatiri — Master IBDCC

# Evaluation finale - Agentic RAG (Informatique)

Systeme de Retrieval-Augmented Generation agentique developpe avec LangGraph
(sans recours a `create_agent`), couvrant les domaines fondamentaux de
l'informatique : programmation, algorithmique, systemes d'exploitation,
reseaux, bases de donnees, debogage et cybersecurite.

## Stack technique

- LLM : Ollama en local — modele `llama3.2:3b`
- Embeddings : HuggingFace `sentence-transformers/all-MiniLM-L6-v2`
- Vectorstore : Chroma (persistance dans `data/chroma_db/`)
- Orchestration : LangGraph via `StateGraph`

## Installation

```bash
uv sync --group dev
```

Verifiez qu'Ollama tourne et que le modele est bien telecharge :

```bash
ollama serve
ollama pull llama3.2:3b
```

## Corpus documentaire

4 documents PDF publics constituent la base de connaissances en informatique :

```bash
uv run python download_pdfs.py   # recupere les PDF dans data/informatique_docs/
uv run python ingest.py          # genere le vectorstore Chroma
```

## Lancement

```bash
uv run python main.py
```

Interface de chat interactive avec memoire de conversation (un `thread_id`
par session utilisateur).

## Architecture du graphe

```bash
uv run python generate_graph.py
```

Produit `graph.mmd` (et `graph.png` si une connexion internet est disponible).
Le graphe implemente le pattern Agentic RAG : retrieve -> grade ->
generate/rewrite :

- `agent` : le LLM decide s'il doit appeler `retrieve_documents` ou
  formuler directement une reponse.
- `tools` : execute les outils selectionnes par l'agent.
- `grade_documents` : evalue la pertinence des documents retrouves vis-a-vis
  de la question.
- `rewrite_query` : reformule la requete lorsque les documents ne sont pas
  exploitables (jusqu'a 2 tentatives), puis redirige vers `agent`.

La continuite conversationnelle repose sur un `InMemorySaver` (checkpointer)
indexe par `thread_id`.

## Outils disponibles

- `classify_technical_domain(query)` : detecte le domaine technique principal
  d'une question.
- `extract_technical_keywords(query)` : isole les termes techniques
  informatiques contenus dans une requete.
- `retrieve_documents(query)` : effectue une recherche semantique dans le
  corpus documentaire.

## Tests

```bash
uv run pytest -v
```

## Evaluation

```bash
uv run python -m evaluation.run_evaluation
```

Soumet 10 questions simples et 10 questions complexes au systeme, mesure les
temps de reponse et consigne les sources exploitees dans
`evaluation/results/results.csv`.
