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

    # ============================================================
    # 6) 임베딩 연결 및 벡터DB 저장 (크로마)
    # ============================================================

    print("\n[CHROMA] Creating vector DB...")

    # DB 저장 위치
    # 메모리가 아닌 디스크에 저장해서 프로그램 껐다 켜도 재사용이 가능
    persist_dir = os.path.join("data", "chroma")
    if os.path.exists(persist_dir): # 이미 있으면 지워버림. 나중에 from_documents가 직접 만든다 (초기화 후 재생성)
        shutil.rmtree(persist_dir) # shutil : 폴더 단위 작업 가능한 파이썬 라이브러리

    # 벡터 디비 생성
    emb = OpenAIEmbeddings(model="text-embedding-3-small")
    db = Chroma.from_documents(
        documents=chunks, # 청킹 결과 전체
        embedding=emb, # 임베딩 모델 호출
        persist_directory=persist_dir, # 디렉토리 설정
        collection_name="regulations", # 디비 내 테이블 이름
    )

    print("[CHROMA] Saved to:", persist_dir)


    # =========================
    # 6.5) 검색 테스트 (similarity_search())
    # =========================
    # query = "radiated emission limits" # 질문
    # results = db.similarity_search(query, k=3) # 질문도 임베딩, 가장 가까운 K개 반환
    # print("\n[SEARCH TEST] query:", query)

    # for i, d in enumerate(results, 1): # 검색된 것들을 순회하면서
    #     src = os.path.basename(d.metadata.get("source", "unknown"))
    #     page = d.metadata.get("page")
    #     page_str = f"p.{page+1}" if isinstance(page, int) else "p.?"

    #     print("\n" + "-" * 80)
    #     print(f"#{i} | {src} | {page_str}")
    #     print(d.page_content[:400])




    # ============================================================
    # 7) RAG: Retriever(검색기) + LLM(답변 생성) 붙이기
    # ============================================================

    # retriever 생성 (검색 로직을 객체로 캡슐화)
    retriever = db.as_retriever(
        search_kwargs={"k": 5}  # 한 질문에 대해 상위 몇 개의 청크를 가져올지
    )

    # llm 준비 - 규제 QA이므로 보수적이어야 함 (temperature 낮게)
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.2
    )

    # 프롬프트에 넣을 컨텍스트 문자열
    # 소스/페이지를 함께 넣어두면 llm이 답변에 출처를 달기 쉬움(근거)
    def format_docs(docs):
        """
        docs: List[Document]
        return: str (LLM에게 제공할 context)
        """
        formatted = []
        for i, d in enumerate(docs, 1): # i는 번호(1부터), d는 doc
            # metadata에서 파일명(source)과 페이지(page)를 꺼냄
            src = os.path.basename(d.metadata.get("source", "unknown"))
            page = d.metadata.get("page")
            page_str = f"p.{page+1}" if isinstance(page, int) else "p.?"

            # 문서 덩어리마다 "출처 헤더"를 붙여서 구분
            formatted.append(
                f"[{i}] SOURCE: {src} | PAGE: {page_str}\n"
                f"{d.page_content}"
            )

        # 문서 덩어리 사이를 두 줄로 분리
        return "\n\n".join(formatted)
    
    # 소스를 코드가 직접 정리해서 출력
    def format_sources(docs):
        """
        검색된 docs에서 SOURCE/PAGE만 정확히 추출
        중복 제거 후 문자열로 반환
        """
        seen = set()
        lines = []

        for d in docs:
            src = os.path.basename(d.metadata.get("source", "unknown"))
            page = d.metadata.get("page")
            page_str = f"p.{page+1}" if isinstance(page, int) else "p.?"

            key = (src, page_str)
            if key not in seen:
                seen.add(key)
                lines.append(f"- {src} | {page_str}")

        return "\n".join(lines)

    # 근거가 어떤 내용인지 요약
    def summarize_source_one_liner(doc, llm):
        """
        doc: Document 1개
        llm: ChatOpenAI 인스턴스
        return: str (예: 'additional EIRP limits for certain bands')
        """
        src = os.path.basename(doc.metadata.get("source", "unknown"))
        page = doc.metadata.get("page")
        page_str = f"p.{page+1}" if isinstance(page, int) else "p.?"

        # LLM에게 주는 입력(컨텍스트)은 해당 청크 본문만
        # -> 한 줄 요약을 만들 때, 절대 상상하지 말라고 강하게 제한
        prompt = ChatPromptTemplate.from_messages([
            ("system",
            "Write exactly ONE line.\n"
            "Max 12 words.\n"
            "Use only terms found in the excerpt.\n"
            "Do NOT output keywords, lists, or extra lines.\n"),
            ("human", "Excerpt:\n{excerpt}")
        ])


        chain = prompt | llm | StrOutputParser()
        one_liner = chain.invoke({"excerpt": doc.page_content}).strip()

        # 최종 표시 문자열: "파일 | 페이지 — 한줄요약"
        return f"- {src} | {page_str} — {one_liner}"

    def format_sources_with_llm(docs, llm):
        """
        docs: retriever가 가져온 List[Document]
        llm: ChatOpenAI
        return: str  (Sources 목록 + 한 줄 설명)
        """
        seen = set()
        lines = []

        for d in docs:
            src = os.path.basename(d.metadata.get("source", "unknown"))
            page = d.metadata.get("page")
            page_str = f"p.{page+1}" if isinstance(page, int) else "p.?"

            key = (src, page_str)
            if key in seen:
                continue
            seen.add(key)

            # 각 출처별로 LLM 한 줄 설명 생성
            lines.append(summarize_source_one_liner(d, llm))

        return "\n".join(lines)

  
    # 프롬프트 구성
    # 근거 기반이 핵심이므로 문서에 없는 것은 모른다고 강하게 넣기
    # 여러개가 나오면 여러개를 포함해서 답변
    prompt = ChatPromptTemplate.from_messages([
        ("system",
        "You are a careful regulatory assistant.\n"

        # 1. Grounding (환각 방지)
        "Use ONLY the provided context.\n"
        "If the answer is not in the context, say you don't know.\n"

        # 2. Structure (출력 형식)
        "Organize the answer by regulation section when multiple sections appear.\n"
        "Use bullet points for multiple limits.\n"
        "Append citations like [1], [2] for each bullet.\n"

        # 3. Numeric fidelity (수치 정확성)
        "Copy numeric limits exactly as written; do not reinterpret symbols.\n"
        "If any symbol appears corrupted, keep it and note 'symbol unclear in extracted text'.\n"

        # 4. Uncertainty handling (불확실성 처리)
        "If the context is ambiguous or incomplete, explicitly state the uncertainty.\n"

        # 5. Completeness (수치 포함)
        "When numeric limits exist, include the key values in the answer.\n"
        )
        ,
        ("human",
        "Question:\n{question}\n\n"
        "Context:\n{context}\n")
    ])

    # ##### 실제 실행
    question = "What are the radiated emission limits and where are they defined?"

    # retriever로 관련 청크 검색
    docs = retriever.invoke(question) # invoke란? 입력을 넣고 결과를 받는 표준 실행 함수

    # 검색 결과를 LLM용 컨텍스트로 변환
    context = format_docs(docs)

    # prompt + llm 실행
    chain = prompt | llm | StrOutputParser() # 파이프 연산자 : 앞의 출력을 뒤의 입력으로 연결하는 체인. 비트 or 연산자 아님
    answer = chain.invoke({"question": question, "context": context})

    # 출력: 답변 + 어떤 청크를 가져왔는지 디버그
    print("\n" + "=" * 80)
    print("[RAG ANSWER]")
    print("=" * 80)
    print(answer)

    # 코드 기준으로 정확한 출처 + 내용 출력
    print("\nSources (LLM one-liner):")
    print(format_sources_with_llm(docs, llm))


    # 디버깅 : 실제로 어떤 청크가 검색됐는지 확인
    print("\n" + "=" * 80)
    print("[RETRIEVED CHUNKS DEBUG] (top-k)")
    print("=" * 80)
    for i, d in enumerate(docs, 1):
        src = os.path.basename(d.metadata.get("source", "unknown"))
        page = d.metadata.get("page")
        page_str = f"p.{page+1}" if isinstance(page, int) else "p.?"
        print(f"- #{i} {src} {page_str} | chars={len(d.page_content)}")



if __name__ == "__main__": # 직접 실행일 때만
    main() # main 함수를 실행
