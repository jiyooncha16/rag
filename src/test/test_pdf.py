import glob
from pypdf import PdfReader

pdfs = glob.glob("data/pdf/*.pdf") # glob : 파일 찾는 크롤러
if not pdfs:
    print("No PDFs in data/pdf/")
    raise SystemExit

path = pdfs[0]
reader = PdfReader(path)

print("FILE:", path)
print("PAGES:", len(reader.pages))

sample = ""
for i in range(min(3, len(reader.pages))): # 3페이지까지, 각 페이지의 extract_text()를 모아서 출력
    t = reader.pages[i].extract_text() or ""
    sample += t

print("CHARS_EXTRACTED(first 3 pages):", len(sample))
print("---- SAMPLE ----")
print(sample[:1000])
