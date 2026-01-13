import chromadb
import pymupdf4llm
import tiktoken
from sentence_transformers import SentenceTransformer
from chromadb import Documents, EmbeddingFunction, Embeddings
import requests
import json

#full_text = pymupdf4llm.to_markdown("2025_3Q_conference_kor.pdf")

def split_text(full_text, chunk_size):
    encoder = tiktoken.encoding_for_model("gpt-5")
    total_encoding = encoder.encode(full_text)
    total_token_count = len(total_encoding)
    text_list = []
    for i in range(0, total_token_count, chunk_size):
        chunk = total_encoding[i: i+chunk_size]
        decoded = encoder.decode(chunk)
        text_list.append(decoded)

    return text_list


def rag(full_text: str, chunk_size: int):

    chunk_list = split_text(full_text, 1000)


    embedding_model = SentenceTransformer('jhgan/ko-sroberta-multitask')

    embeddings = embedding_model.encode(chunk_list)
    print(embeddings)


    chroma_client = chromadb.PersistentClient()



    class MyEmbeddingFunction(EmbeddingFunction):
        def __call__(self, input: Documents) -> Embeddings:
            return embedding_model.encode(input).tolist()


    collection_name = 'samsung_collection6'
    samsung_collection = chroma_client.create_collection(name=collection_name, embedding_function=MyEmbeddingFunction())

    # 문서마다 id 만들
    id_list = []
    for index in range(len(chunk_list)):
        id_list.append(f'{index}')

    samsung_collection.add(documents=chunk_list, ids=id_list)

    # query = '총 매출액이 얼마야?'
    # query = '총 매출액과 순이익은 얼마야?'
    query = '가장 두드러지는 성과는 뭐야?'

    retrieved_doc = samsung_collection.query(query_texts=query, n_results=3)

    refer = retrieved_doc['documents'][0]
    return refer




def llm_response(refer, query):
    url = "http://localhost:11434/api/generate"

    payload = {
        "model": "gemma3:1b",
        "prompt": f'''You are a business analysis expert in Korea.
                    Please find answers to users' questions in our *Context*. If not, please direct them to the company.
                    Please organize your answers so users can understand them.
            *Context*:
            {refer}
            *Question*: {query}

            Answer in Korean:''',
        "stream": False
    }

    headers = {
        "Content-Type": "application/json"
    }

    response = requests.post(url, headers=headers, data=json.dumps(payload))

    return response.json()["response"]