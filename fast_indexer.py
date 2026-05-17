import os
import pickle
import numpy as np
import requests
from concurrent.futures import ThreadPoolExecutor

OLLAMA_BASE_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
TARGET_DIR = "/home/liuliu/projects/vllm" # 请改为你实际的vllm路径
CACHE_FILE = os.path.join(os.path.abspath(TARGET_DIR), ".code_vector_cache_v2.pkl")
CONCURRENCY = 8  # 这里的并发数和 OLLAMA_NUM_PARALLEL 保持一致

# 初始化持久连接池，消灭TCP握手延迟
session = requests.Session()

def chunk_text(text, chunk_size=4000, overlap=500):
    if not text: return []
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        if end >= len(text): break
        start += (chunk_size - overlap)
    return chunks

def process_single_file(path):
    """单个文件的处理工人，会被多线程并发调用"""
    try:
        mtime = os.path.getmtime(path)
        with open(path, 'r', encoding='utf-8') as f:
            content = f.read()
            
        chunks = chunk_text(content, chunk_size=4000, overlap=500)
        chunk_data = []
        
        for i, chunk in enumerate(chunks):
            # 使用 session 替代 requests 直接请求，保持长连接
            resp = session.post(f"{OLLAMA_BASE_URL}/api/embed", json={
                "model": EMBED_MODEL, "input": chunk
            })
            if resp.status_code == 200:
                vec = resp.json()["embeddings"][0]
                chunk_data.append({"text": chunk, "vector": vec, "chunk_idx": i})
        
        if chunk_data:
            print(f"[并发成功] {path} ({len(chunk_data)} 块)", flush=True)
            return path, {'mtime': mtime, 'chunks': chunk_data}
    except Exception as e:
        print(f"[并发失败] {path}: {str(e)}", flush=True)
    return None

def run_pipeline():
    exclude_dirs = {'.git', 'venv', 'env', '.venv', '__pycache__', 'node_modules', '.opencode', 'build', 'dist', 'tests', 'docs'}
    file_paths = []
    for root, dirs, files in os.walk(TARGET_DIR):
        dirs[:] = [d for d in dirs if d not in exclude_dirs]
        for file in files:
            if file.endswith((".py", ".cpp", ".cu", ".h", ".cuh")):
                file_paths.append(os.path.join(root, file))

    # 加载现有缓存做增量跳过
    if os.path.exists(cache_file := CACHE_FILE):
        with open(cache_file, "rb") as f: cache = pickle.load(f)
    else: cache = {}

    # 过滤掉未修改的文件，不浪费显卡算力
    todo_paths = [p for p in file_paths if p not in cache or cache[p]['mtime'] != os.path.getmtime(p)]
    print(f"总计检测到 {len(file_paths)} 个异构文件，其中 {len(todo_paths)} 个文件需要增量计算...")

    # 开启线程池进行爆发式调度
    updated = False
    with ThreadPoolExecutor(max_workers=CONCURRENCY) as executor:
        results = executor.map(process_single_file, todo_paths)
        for res in results:
            if res:
                path, data = res
                cache[path] = data
                updated = True

    if updated:
        with open(CACHE_FILE, "wb") as f:
            pickle.dump(cache, f)
        print("======== 索引合并落盘成功！ ========")

if __name__ == "__main__":
    run_pipeline()