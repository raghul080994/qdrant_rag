import os
import glob
import requests

API_URL = os.getenv("API_URL", "http://localhost:8000")

folder = os.environ.get("PDF_DIR", "./pdfs")
paths = glob.glob(os.path.join(folder, "*.pdf"))[:30]

files = [("files", (os.path.basename(p), open(p, "rb"), "application/pdf")) for p in paths]
r = requests.post(f"{API_URL}/upload", files=files)
print(r.status_code, r.text)