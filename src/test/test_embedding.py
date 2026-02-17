import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

load_dotenv()  # .env 로드
assert os.getenv("OPENAI_API_KEY"), "OPENAI_API_KEY가 .env에 없습니다."

emb = OpenAIEmbeddings(model="text-embedding-3-small")  # 가성비 좋음
vec = emb.embed_query("hello world")

print("[TEST] embedding dim:", len(vec))
print("[TEST] first 5:", vec[:5])
