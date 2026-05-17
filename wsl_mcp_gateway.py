import os
import ast
import pickle
import numpy as np
import requests
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("WSL_Local_Gateway")

OLLAMA_BASE_URL = "http://localhost:11434"
LLM_MODEL = "qwen2.5-coder:3b-instruct"
# 【架构升级 1】切换至长上下文代码检索模型
EMBED_MODEL = "nomic-embed-text:latest" 

# ==========================================
# 核心组件 1：滑动窗口切块器
# ==========================================
def chunk_text(text, chunk_size=4000, overlap=500):
    """滑动窗口切块法：保证代码上下文(如函数结构)不被生硬截断"""
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        # 回退 overlap 长度，保证下一块与当前块有重叠
        start += (chunk_size - overlap)
    return chunks

# ==========================================
# 核心组件 2：多维分块缓存引擎
# ==========================================
def get_cached_embeddings(target_dir):
    """支持多 Chunk 映射与异构代码库的增量缓存函数"""
    # 强制隔离旧版缓存，生成 v2 版本
    cache_file = os.path.join(os.path.abspath(target_dir), ".code_vector_cache_v2.pkl")
    # 增加 vLLM 常见的构建和依赖目录黑名单
    exclude_dirs = {'.git', 'venv', 'env', '.venv', '__pycache__', 'node_modules', '.opencode', 'build', 'dist', 'tests', 'docs'}
    
    file_paths = []
    for root, dirs, files in os.walk(target_dir):
        dirs[:] = [d for d in dirs if d not in exclude_dirs]
        for file in files:
            # 【架构升级 2】支持 vLLM 的 C++ 和 CUDA 底层源码扫描
            if file.endswith((".py", ".cpp", ".cu", ".h", ".cuh")):
                file_paths.append(os.path.join(root, file))
                
    if os.path.exists(cache_file):
        with open(cache_file, "rb") as f:
            cache = pickle.load(f)
    else:
        cache = {}

    updated = False

    for path in file_paths:
        try:
            mtime = os.path.getmtime(path)
            # 命中缓存：文件时间戳未改变
            if path in cache and cache[path]['mtime'] == mtime:
                continue
                
            # 未命中或被修改：读取并切块
            with open(path, 'r', encoding='utf-8') as f:
                content = f.read()
                
            chunks = chunk_text(content, chunk_size=4000, overlap=500)
            chunk_data = []
            
            for i, chunk in enumerate(chunks):
                resp = requests.post(f"{OLLAMA_BASE_URL}/api/embed", json={
                    "model": EMBED_MODEL,
                    "input": chunk
                })
                
                if resp.status_code == 200:
                    vec = resp.json()["embeddings"][0]
                    chunk_data.append({"text": chunk, "vector": vec, "chunk_idx": i})
                else:
                    print(f"[DEBUG 警告] 向量化失败 [{path}] 块 {i}: {resp.text}", flush=True)
            
            if chunk_data:
                cache[path] = {'mtime': mtime, 'chunks': chunk_data}
                updated = True
                print(f"[DEBUG 成功] 异构文件 {path} 已切为 {len(chunk_data)} 块并构建索引。", flush=True)
                
        except Exception as e:
            print(f"[DEBUG 异常] 读取崩溃 [{path}]: {str(e)}", flush=True)
            continue

    if updated:
        with open(cache_file, "wb") as f:
            pickle.dump(cache, f)

    # 【架构升级 3】将树状缓存展平为 O(1) 的矩阵计算结构
    all_vecs = []
    all_meta = []
    for path, data in cache.items():
        for chunk in data['chunks']:
            all_vecs.append(chunk['vector'])
            all_meta.append({
                'path': path,
                'chunk_idx': chunk['chunk_idx'],
                'text': chunk['text']
            })

    return np.array(all_vecs), all_meta

# ==========================================
# 工具 1：本地模型摘要生成 (保持不变)
# ==========================================
@mcp.tool()
def analyze_local_code(file_path: str, focus_function: str = None) -> str:
    """调用 Qwen2.5-Coder-3B 分析指定文件或函数"""
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            source = f.read()
        
        target_code = source
        if focus_function:
            tree = ast.parse(source)
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == focus_function:
                    lines = source.splitlines()[node.lineno - 1 : node.end_lineno]
                    target_code = "\n".join(lines)
                    break

        prompt = f"""请简要分析以下代码的功能与潜在逻辑风险（200字以内）：\n\n```python\n{target_code}\n
```"""
        
        resp = requests.post(f"{OLLAMA_BASE_URL}/api/generate", json={
            "model": LLM_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {"num_ctx": 4096} 
        })
        return resp.json().get("response", "分析失败")
    except Exception as e:
        return f"文件读取或解析失败: {str(e)}"

# ==========================================
# 工具 2：大容量滑动窗口检索引擎
# ==========================================
@mcp.tool()
def search_local_codebase(query: str, target_dir: str) -> str:
    """
    【强制要求】target_dir 必须传入当前工作区的绝对路径！
    检索目标目录下的代码（支持巨型工程切块映射），返回最相关的代码块。
    """
    try:
        if not os.path.isabs(target_dir):
            return "检索失败：target_dir 必须是绝对路径。"
            
        if not os.path.exists(target_dir):
            return f"检索失败：目录 {target_dir} 不存在。"
            
        snippet_vecs, all_meta = get_cached_embeddings(target_dir)
        
        if len(all_meta) == 0:
            return f"检索完毕：在目录 {target_dir} 下未找到任何有效的源码块。"
            
        query_resp = requests.post(f"{OLLAMA_BASE_URL}/api/embed", json={
            "model": EMBED_MODEL,
            "input": query
        })
        if query_resp.status_code != 200:
            return f"查询词向量化失败: {query_resp.text}"
            
        query_vec = np.array(query_resp.json()["embeddings"][0])
        
        similarities = np.dot(snippet_vecs, query_vec) / (np.linalg.norm(snippet_vecs, axis=1) * np.linalg.norm(query_vec))
        
        # 提取 Top-5 的 Chunk
        top_k = min(5, len(all_meta))
        best_indices = np.argsort(similarities)[-top_k:][::-1]
        
        result = f"基于滑动窗口检索，在 '{target_dir}' 中找到与 '{query}' 最相关的 {top_k} 个代码块：\n\n"
        for idx in best_indices:
            meta = all_meta[idx]
            score = similarities[idx]
            
            # 【架构升级 4】不截断，直接将 4000 字符完整 Chunk 发给云端大模型
            result += f"--- 文件: {meta['path']} (块序号: {meta['chunk_idx']}, 匹配度: {score:.2f}) ---\n"
            result += f"```\n{meta['text']}\n```\n\n"
            
        return result
    except Exception as e:
        return f"本地检索失败: {str(e)}"

if __name__ == "__main__":
    mcp.run()