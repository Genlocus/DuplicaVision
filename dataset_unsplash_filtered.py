import os
import requests
import time
from tqdm import tqdm

ACCESS_KEY = "K-RO7qmT9ZmyiOQCAfkzl1Ve0sKXhI2mXEQdV0PsAJo"

OUTPUT_DIR = "unsplash"
os.makedirs(OUTPUT_DIR, exist_ok=True)

QUERIES = [
    "desk clutter",
    "kitchen counter objects",
    "workspace table messy",
    "office desk setup",
    "grocery shelf products",
    "store shelf items",
    "table objects top view"
]

PER_QUERY = 150  # safe for dev mode


def download_image(url, path):
    try:
        r = requests.get(url, timeout=10)
        if r.status_code == 200:
            with open(path, "wb") as f:
                f.write(r.content)
    except:
        pass


def fetch_query(query):

    print(f"\n🔍 Query: {query}")

    url = "https://api.unsplash.com/search/photos"

    page = 1
    count = 0

    while count < PER_QUERY:

        params = {
            "query": query,
            "per_page": 30,
            "page": page,
            "orientation": "landscape"
        }

        headers = {
            "Authorization": f"Client-ID {ACCESS_KEY}"
        }

        res = requests.get(url, headers=headers, params=params)

        # 🔥 RATE LIMIT HANDLING
        if res.status_code == 429:
            print("⏳ Rate limit hit → sleeping 60s")
            time.sleep(60)
            continue

        data = res.json()
        results = data.get("results", [])

        if not results:
            break

        for r in results:

            img_id = r["id"]
            img_url = r["urls"]["regular"]

            filename = os.path.join(OUTPUT_DIR, f"{img_id}.jpg")

            # ✅ skip duplicates
            if os.path.exists(filename):
                continue

            download_image(img_url, filename)

            count += 1

            if count >= PER_QUERY:
                break

        page += 1

        # ✅ SAFE DELAY (important)
        time.sleep(1.2)


def main():

    for q in QUERIES:
        fetch_query(q)


if __name__ == "__main__":
    main()