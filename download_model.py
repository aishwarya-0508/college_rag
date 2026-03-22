# ============================================================
# download_model.py  — downloads embedding model with retries
# Run once:  python download_model.py
# ============================================================

import os, sys, time

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
LOCAL_PATH = os.path.join(BASE_DIR, "models", "all-MiniLM-L6-v2")
os.makedirs(LOCAL_PATH, exist_ok=True)

print("=" * 55)
print("  College RAG — Embedding Model Downloader")
print("=" * 55)

# ── Option 1: Try HuggingFace with longer timeout ────────────
def try_huggingface():
    print("\n[1/3] Trying HuggingFace Hub with extended timeout...")
    import os
    os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"   # 2 minute timeout
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(
            repo_id   = "sentence-transformers/all-MiniLM-L6-v2",
            local_dir = LOCAL_PATH,
            ignore_patterns = ["*.msgpack", "*.h5", "flax_model*", "tf_model*"],
        )
        print(f"  Downloaded to: {LOCAL_PATH}")
        return True
    except Exception as e:
        print(f"  Failed: {e}")
        return False

# ── Option 2: Try HuggingFace mirror (hf-mirror.com) ─────────
def try_mirror():
    print("\n[2/3] Trying HuggingFace mirror (hf-mirror.com)...")
    import os
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(
            repo_id   = "sentence-transformers/all-MiniLM-L6-v2",
            local_dir = LOCAL_PATH,
            ignore_patterns = ["*.msgpack", "*.h5", "flax_model*", "tf_model*"],
        )
        print(f"  Downloaded to: {LOCAL_PATH}")
        return True
    except Exception as e:
        print(f"  Failed: {e}")
        return False

# ── Option 3: Direct file download via requests ───────────────
def try_direct_download():
    print("\n[3/3] Trying direct file download...")
    import requests, json

    base_url = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main"
    files = [
        "config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "vocab.txt",
        "special_tokens_map.json",
        "sentence_bert_config.json",
        "modules.json",
        "1_Pooling/config.json",
        "pytorch_model.bin",
    ]

    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0"})

    for fname in files:
        url      = f"{base_url}/{fname}"
        out_path = os.path.join(LOCAL_PATH, fname)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)

        if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            print(f"  Already exists: {fname}")
            continue

        print(f"  Downloading: {fname} ...", end="", flush=True)
        try:
            r = session.get(url, timeout=180, stream=True)
            r.raise_for_status()
            with open(out_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
            size = os.path.getsize(out_path)
            print(f" done ({size:,} bytes)")
        except Exception as e:
            print(f" FAILED: {e}")
            return False

    return True

# ── Check if already downloaded ───────────────────────────────
def is_downloaded():
    required = ["config.json", "tokenizer.json", "pytorch_model.bin"]
    return all(os.path.exists(os.path.join(LOCAL_PATH, f)) for f in required)

# ── Main ──────────────────────────────────────────────────────
if is_downloaded():
    print(f"\nModel already exists at: {LOCAL_PATH}")
    print("Nothing to download. You can run: python ingest.py")
    sys.exit(0)

success = try_huggingface() or try_mirror() or try_direct_download()

if success and is_downloaded():
    print("\n" + "=" * 55)
    print("  Model downloaded successfully!")
    print(f"  Location: {LOCAL_PATH}")
    print("\n  Next steps:")
    print("    1. python ingest.py")
    print("    2. streamlit run ui/app.py")
    print("=" * 55)
else:
    print("\n" + "=" * 55)
    print("  All download methods failed.")
    print("\n  MANUAL DOWNLOAD OPTION:")
    print("  1. On any PC with internet, run:")
    print("     pip install sentence-transformers")
    print("     python -c \"from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2').save('all-MiniLM-L6-v2')\"")
    print("  2. Copy the 'all-MiniLM-L6-v2' folder to:")
    print(f"     {LOCAL_PATH}")
    print("=" * 55)
    sys.exit(1)
