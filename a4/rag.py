# Names: Kevin George, Sofia Larsson, Thémis Halka

import sys
import re
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from langchain_huggingface import HuggingFacePipeline
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

## Step 1
tmp_data = pd.read_json("ori_pqal.json").T
# some labels have been defined as "maybe", only keep the yes/no answers
tmp_data = tmp_data[tmp_data.final_decision.isin(["yes", "no"])]

documents = pd.DataFrame({"abstract": tmp_data.apply(lambda row: (" ").join(row.CONTEXTS+[row.LONG_ANSWER]), axis=1),
             "year": tmp_data.YEAR})
questions = pd.DataFrame({"question": tmp_data.QUESTION,
             "year": tmp_data.YEAR,
             "gold_label": tmp_data.final_decision,
             "gold_context": tmp_data.LONG_ANSWER,
             "gold_document_id": documents.index})


print("Number of questions:", len(questions))
print("EXAMPLE QUESTION:", questions.iloc[0].question)
print("EXAMPLE DOCUMENT:", documents.iloc[0].abstract)

## Step 2 
model = HuggingFacePipeline.from_model_id(
    model_id="meta-llama/Llama-3.2-3B-Instruct",
    task="text-generation",
    model_kwargs={"torch_dtype": "auto"},
    pipeline_kwargs={"max_new_tokens": 256, "return_full_text": False},
    device=0,
)

test_prompt = "Can you explain to me what a mitochondria is?"
print("\n=== Step 2: LM sanity check ===")
print("PROMPT:", test_prompt)
print("OUTPUT:", model.invoke(test_prompt))


## Step 3.1: Embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-mpnet-base-v2",
    encode_kwargs={"normalize_embeddings": True},
)

query_embedding = embeddings.embed_query("This is a test document.")
print("\n=== Step 3.1 ===")
print("Embedding shape:", np.array(query_embedding).shape)  # (768,)


## Step 3.2: Chunking
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    add_start_index=True,
)


metadatas = [{"id": idx} for idx in documents.index]
texts = text_splitter.create_documents(texts=documents.abstract.tolist(), metadatas=metadatas)

print("\n=== Step 3.2 ===")
print("Number of chunks:", len(texts))
for t in texts[:3]:
    print(t.metadata, t.page_content, "\n")


## Step 3.3: Vector store
vector_store = Chroma(
    collection_name="documents",
    embedding_function=embeddings,
    collection_metadata={"hnsw:space": "cosine"},
)
vector_store.add_documents(texts) 

print("\n=== Step 3.3 ===")
results = vector_store.similarity_search_with_score(
    "What is programmed cell death?", k=3
)
for res, score in results:
    print(f"* [DIST={score:3f}] {res.page_content} [{res.metadata}]")

## Step 4 
## Option B: Build a RAG chain based on LangChain Open Tutorial

K = 4  # number of chunks to retrieve per question
retriever = vector_store.as_retriever(search_kwargs={"k": K})

def format_docs(docs):
    """Turn the retrieved Document objects into plain text for the prompt."""
    return "\n\n".join(d.page_content for d in docs)

template = """Answer the question based only on the following context.
Answer with only "Yes" or "No".

Context:
{context}

Question: {question}
Answer:"""

prompt = ChatPromptTemplate.from_template(template)
chain = (
    RunnablePassthrough.assign(context=lambda x: format_docs(x["context"]))
    | prompt
    | model
    | StrOutputParser()
)
runnable_parallel_object = RunnableParallel(context=retriever, question=RunnablePassthrough())
rag_chain = runnable_parallel_object.assign(answer=chain)

# Baseline: same LM and instruction, but no retrieved context
baseline_template = """Answer the question with only "Yes" or "No".

Question: {question}
Answer:"""
baseline_chain = ChatPromptTemplate.from_template(baseline_template) | model | StrOutputParser()

# Sanity check
idx = 0
q = questions.iloc[idx]
out = rag_chain.invoke(q.question)

print("\n=== Step 4: RAG sanity check ===")
print("PROMPT:\n" + prompt.format(context=format_docs(out["context"]), question=q.question))
print("RETRIEVED:", [d.metadata["id"] for d in out["context"]], "| GOLD:", q.gold_document_id)
print("ANSWER:", out["answer"], "| GOLD LABEL:", q.gold_label)

## Step 5: Evaluation
def parse_answer(text):
    """Return 'yes' or 'no' if the output starts with one of them, else None (invalid format)."""
    match = re.match(r"^\W*(yes|no)\b", text.strip().lower())
    return match.group(1) if match else None

N = len(questions)  # set to e.g. 20 for a quick test run first

rag_answers = []
baseline_answers = []
retrieval_hits = []
examples = []

for i in range(N):
    q = questions.iloc[i]

    out = rag_chain.invoke(q.question)
    rag_answers.append(parse_answer(out["answer"]))
    retrieved_ids = [d.metadata["id"] for d in out["context"]]
    retrieval_hits.append(q.gold_document_id in retrieved_ids)

    baseline_answers.append(parse_answer(baseline_chain.invoke({"question": q.question})))

    if i < 5:
        examples.append((q, out))
    if (i + 1) % 50 == 0:
        print(f"{i + 1}/{N} done", file=sys.stderr, flush=True)  # progress, kept out of output.txt

gold = questions.gold_label.iloc[:N].tolist()
    
def evaluate(name, preds):
    valid = [(p, g) for p, g in zip(preds, gold) if p is not None]
    print(f"\n=== {name} ===")
    print(f"Valid answers: {len(valid)}/{len(preds)} ({len(valid) / len(preds):.1%})")
    if valid:
        p, g = zip(*valid)
        print(f"Accuracy (valid answers only): {accuracy_score(g, p):.3f}")
        print(f"Macro F1 (valid answers only): {f1_score(g, p, average='macro', labels=['yes', 'no']):.3f}")


evaluate("RAG", rag_answers)
evaluate("Baseline (no context)", baseline_answers)

print(f"\n=== Retrieval ===")
print(f"Gold document in top-{K}: {sum(retrieval_hits)}/{N} ({np.mean(retrieval_hits):.1%})")

print("\n=== Example retrievals and answers ===")
for q, out in examples:
    print("QUESTION:", q.question)
    print("GOLD LABEL:", q.gold_label, "| GOLD DOC:", q.gold_document_id,
          "| RETRIEVED:", [d.metadata["id"] for d in out["context"]])
    print("CONTEXT:", out["context"][0].page_content[:300], "...")
    print("ANSWER:", out["answer"])
    print("-" * 80)