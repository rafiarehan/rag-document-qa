import os
import time
from getpass import getpass
import chromadb
from google import genai

api_key = os.environ.get("GEMINI_API_KEY") or getpass("Paste your API key (hidden): ")
client = genai.Client(api_key=api_key)


def embed(text):
    result = client.models.embed_content(model="gemini-embedding-2", contents=text)
    return result.embeddings[0].values


# 1. Load the document and split it into chunks (one paragraph = one chunk)
with open("knowledge.txt", encoding="utf-8") as file:
    chunks = [p.strip() for p in file.read().split("\n\n") if p.strip()]

# 2. Store chunks and their embeddings in Chroma
database = chromadb.Client()
collection = database.get_or_create_collection("knowledge", metadata={"hnsw:space": "cosine"})
collection.upsert(
    ids=[f"chunk{i}" for i in range(len(chunks))],
    documents=chunks,
    embeddings=[embed(c) for c in chunks],
)
print("Chunks stored:", collection.count())


def ask(question):
    # 3. Retrieval
    result = collection.query(query_embeddings=[embed(question)], n_results=3)
    found = result["documents"][0]

    # 4. Augmentation
    context = "\n".join(found)
    prompt = f"Context:\n{context}\n\nQuestion: {question}"

    # 5. Generation
    response = client.interactions.create(
        model="gemini-3.5-flash",
        system_instruction=(
            "Answer only from the context, in simple words. If the answer is not "
            "in the context, say: I don't have this information."
        ),
        input=prompt,
    )
    print("\nQuestion:", question)
    print("Retrieved:", ", ".join(c.split(":")[0] for c in found))
    print("Answer:", response.output_text)


def safe_ask(question):
    for attempt in range(3):
        try:
            ask(question)
            return
        except Exception as error:
            print("Connection problem, trying again...", type(error).__name__)
            time.sleep(5)
    print("Could not get an answer. Check your internet and try again.")


for q in [
    "What is the minimum attendance I need?",
    "Is there money help for bright students?",
    "I live in another city. Where can I stay?",
    "What is the name of the university's vice chancellor?",  # not in the document
]:
    safe_ask(q)

while True:
    q = input("\nAsk a question (or type exit): ").strip()
    if q.lower() == "exit":
        break
    if q:
        safe_ask(q)