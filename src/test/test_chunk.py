"""
[하는 일]
1) data/pdf 폴더의 PDF를 페이지 단위로 로드한다
2) chunk_size/overlap 규칙으로 청킹한다
3) 청크 개수/길이 통계를 출력한다
4) 앞쪽 청크 몇 개를 실제로 출력해서 눈으로 확인한다

"""

import os
import glob
import shutil

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


load_dotenv()  # .env 로드
assert os.getenv("OPENAI_API_KEY"), "OPENAI_API_KEY가 .env에 없습니다."

def main():
    # ============================================================
    # 1) PDF 파일 경로 수집
    # ============================================================
    pdf_dir = os.path.join("data", "pdf")
    pdf_paths = sorted(glob.glob(os.path.join(pdf_dir, "*.pdf")))

    # 파일이 있을 경우
    if not pdf_paths:
        raise FileNotFoundError(f"No PDFs found in {pdf_dir}")

    # 파일이 있을 경우 5개까지 출력 후 ... 처리
    print(f"[INFO] Found PDFs: {len(pdf_paths)}")
    for p in pdf_paths[:5]:
        print(" -", p)
    if len(pdf_paths) > 5:
        print(" ...")

    # ============================================================
    # 2) PDF 로딩 (페이지 단위)
    # ============================================================
    docs = []
    for path in pdf_paths:
        loader = PyPDFLoader(path)
        docs.extend(loader.load())

    print(f"\n[INFO] Loaded page-documents: {len(docs)} (≈ total pages)")

    # ============================================================
    # 3) 청킹 설정
    # ============================================================
    # chunk_size / overlap은 "이 단계에서만" 조절해도 됨.
    # 나중에 임베딩/벡터DB는 그대로 붙이면 됨.
    chunk_size = 1200
    chunk_overlap = 200

    splitter = RecursiveCharacterTextSplitter( #랭체인 스플리터
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )

    chunks = splitter.split_documents(docs)
    print(f"[INFO] Total chunks: {len(chunks)}")
    print(f"[INFO] chunk_size={chunk_size}, overlap={chunk_overlap}")

    # ============================================================
    # 4) 길이 통계 (문자 기준)
    # ============================================================
    lengths = [len(c.page_content) for c in chunks]
    print("\n[STATS] Chunk length (characters)")
    print(f" - min: {min(lengths)}")
    print(f" - max: {max(lengths)}")
    print(f" - avg: {sum(lengths) // len(lengths)}")

    # ============================================================
    # 5) 청크 내용 미리보기 (눈으로 확인)
    # ============================================================
    print("\n[PREVIEW] First 3 chunks (with source/page)")
    for i in range(min(3, len(chunks))):
        c = chunks[i]
        src = os.path.basename(c.metadata.get("source", "unknown"))
        page = c.metadata.get("page")
        page_str = f"p.{page+1}" if isinstance(page, int) else "p.?"

        print("\n" + "=" * 80)
        print(f"CHUNK #{i+1} | {src} | {page_str} | chars={len(c.page_content)}")
        print("-" * 80)
        print(c.page_content[:1200])  # 너무 길면 잘라서 출력

if __name__ == "__main__": # 직접 실행일 때만
    main() # main 함수를 실행
