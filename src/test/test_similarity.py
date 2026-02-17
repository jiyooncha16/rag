import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

def cosine(a, b):
    # 안전하게 float 연산
    dot = sum(x*y for x, y in zip(a, b))
    na = sum(x*x for x in a) ** 0.5
    nb = sum(y*y for y in b) ** 0.5
    return dot / (na * nb)


load_dotenv()  # .env 로드
assert os.getenv("OPENAI_API_KEY"), "OPENAI_API_KEY가 .env에 없습니다."
emb = OpenAIEmbeddings(model="text-embedding-3-small")  # 가성비 좋음

v1 = emb.embed_query("hello world")
v2 = emb.embed_query("hello world")
v3 = emb.embed_query("goodbye universe")

print("dim:", len(v1))
print("sim(v1,v2) same text:", cosine(v1, v2))
print("sim(v1,v3) different :", cosine(v1, v3))
