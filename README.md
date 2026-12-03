# Retrieval-Augmented QA System

Ask a question about the University of Utah and inspect the passages behind the answer. In the browser or through the FastAPI endpoint, you can choose how the system finds evidence and how it answers. Each response includes the ranked passages with excerpts, scores, and source URLs.

## How a question gets answered

The retriever searches overlapping passages from university webpages and Wikipedia. For a question like “What was the University of Utah called when it was founded?”, you can run the same question with different settings and compare the evidence.

| Retrieval mode | How it finds passages |
| --- | --- |
| BM25 | Matches question tokens against an inverted index. Ranking accounts for term frequency, term rarity, and passage length. |
| Dense | Encodes the question and passages with `all-MiniLM-L6-v2` and ranks passages by the dot product of their normalized embeddings. This can surface relevant passages that use different wording. |
| Hybrid | Combines the BM25 and dense rankings using reciprocal rank fusion. Passages that rank highly in both lists get a boost. |

Pair any retriever with either answer mode.

- **Retriever–reader (`extract`)** uses DistilBERT to score answer spans in the retrieved passages and returns the highest-scoring span verbatim.
- **Retriever–generator (`generate`)** sends the question and retrieved passages to a locally running Qwen2.5-0.5B-Instruct model, prompting it to write a short answer from the evidence.

## Run locally

From the repository root, create a Python 3.10+ virtual environment.

```sh
python -m venv .venv
```

Activate it with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Then install the dependencies, collect the pages, build the passage index, and start the API.

```sh
python -m pip install -r requirements.txt
python -m app.ingest --max-pages 60 --delay 1.0
python -m app.build_index --chunk-size 100 --overlap 20
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000
```

The crawler starts from [data/seeds.txt](data/seeds.txt). The indexer splits each page into 100-word passages with a 20-word overlap and saves the passages and their embeddings under `data/`. These files persist between runs. The first run needs internet access to fetch the pages and download the selected models.

Open the [browser interface](http://127.0.0.1:8000) to ask a question, or try `POST /api/ask` in the [interactive API docs](http://127.0.0.1:8000/docs) with this request body.

```json
{
  "question": "What was the University of Utah called when it was founded?",
  "retrieval_mode": "bm25",
  "answer_mode": "extract",
  "top_k": 5
}
```

## Evaluation

Run `python test_rag.py` to check the core algorithms on small examples. To evaluate against the indexed pages, use the included [example questions](data/qa.example.json) or supply a JSON file with the same fields. Each question has a source URL and a list of accepted answers.

```sh
python -m app.evaluate --qa data/qa.example.json --retrieval-mode dense --top-k 5
python -m app.evaluate --qa data/qa.example.json --retrieval-mode dense --top-k 5 --answer-mode extract
python -m app.evaluate --qa data/qa.example.json --retrieval-mode dense --top-k 5 --answer-mode generate
```

The evaluator uses the first passage from the annotated URL containing an accepted answer as the reference passage. It reports mean reciprocal rank and recall at *k* for questions with a reference passage. Selecting an answer mode also reports exact match and token F1.

## Project background

I first implemented the core algorithms in [rag_core.py](rag_core.py) at the University of Utah. I extended that work into this end-to-end QA system and deployed it on AWS EC2.
