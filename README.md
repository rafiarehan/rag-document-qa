# RAG Document Q&A

A small command-line RAG app using Python, Gemini and Chroma.
Made during the Big Brains Generative AI Internship.

## Knowledge source
`knowledge.txt`: information about a fictional university.

## RAG workflow
1. The document is split into chunks (one paragraph each).
2. Each chunk is changed into an embedding and stored in Chroma.
3. The user's question is changed into an embedding.
4. The 3 most similar chunks are retrieved.
5. The chunks and question are sent to Gemini, which writes the answer.

If the answer is not in the chunks, the model is told to say it does not have the information.

## How to run
1. `pip install chromadb google-genai`
2. `python rag_app.py`
3. Paste your own Gemini API key when asked. Type `exit` to stop.
