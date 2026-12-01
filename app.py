import json
import os
import re
import subprocess
import tarfile
import time
import urllib.request

import requests
import streamlit as st
from huggingface_hub import hf_hub_download

st.set_page_config(
    page_title="OjisanGPT - おじさん構文変換AI",
    page_icon="🥸",
    layout="centered",
)

HF_REPO = "caviAmerica/ojisangpt-qwen3-0.6b-gguf"
HF_FILE = "Qwen3-0.6B.Q4_K_M.gguf"
LLAMA_TAG = "b10224"
LLAMA_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/llama-{LLAMA_TAG}-bin-ubuntu-x64.tar.gz"
SERVER_URL = "http://127.0.0.1:8080"
SYSTEM_PROMPT = "あなたは現代日本語の文章を、元の意味をできるだけ保ったまま「おじさん構文」に変換するAIです。"

def find_llama_server(root_dir: str):
    for dirpath, _, filenames in os.walk(root_dir):
        if "llama-server" in filenames:
            return os.path.join(dirpath, "llama-server")
    return None

@st.cache_resource(show_spinner="AIエンジンと学習済みモデルをサーバーに準備しています（初回のみ30〜60秒ほどかかります）...")
def ensure_llama_server():
    try:
        r = requests.get(f"{SERVER_URL}/health", timeout=2)
        if r.status_code == 200:
            return None
    except Exception:
        pass

    work_dir = "/tmp/ojisangpt_runtime"
    os.makedirs(work_dir, exist_ok=True)
    bin_dir = os.path.join(work_dir, "llama_bin")
    os.makedirs(bin_dir, exist_ok=True)

    server_bin = find_llama_server(bin_dir)
    if not server_bin:
        tgz_path = os.path.join(work_dir, "llama.tar.gz")
        urllib.request.urlretrieve(LLAMA_URL, tgz_path)
        with tarfile.open(tgz_path, "r:gz") as tar:
            tar.extractall(bin_dir)
        os.remove(tgz_path)
        server_bin = find_llama_server(bin_dir)
        if not server_bin:
            raise RuntimeError("llama-server バイナリが見つかりませんでした。")
        os.chmod(server_bin, 0o755)

    model_path = hf_hub_download(repo_id=HF_REPO, filename=HF_FILE)

    env = os.environ.copy()
    bin_folder = os.path.dirname(server_bin)
    env["LD_LIBRARY_PATH"] = f"{bin_folder}:{env.get('LD_LIBRARY_PATH', '')}"

    log_path = os.path.join(work_dir, "server.log")
    log_file = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        [
            server_bin,
            "-m", model_path,
            "--host", "127.0.0.1",
            "--port", "8080",
            "-c", "512",
            "-t", "2",
        ],
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )

    for _ in range(60):
        if proc.poll() is not None:
            log_file.close()
            with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                logs = f.read()[-1500:]
            raise RuntimeError(f"AIサーバーの起動に失敗しました。ログ:\n{logs}")
        try:
            r = requests.get(f"{SERVER_URL}/health", timeout=2)
            if r.status_code == 200:
                return proc
        except Exception:
            pass
        time.sleep(1)

    raise RuntimeError("AIサーバーの起動がタイムアウトしました。")

def is_looping_tail(text: str) -> bool:
    if len(text) < 28:
        return False
    last24 = text[-24:]
    if len(set(last24)) <= 5:
        return True
    last40 = text[-40:]
    for length in range(2, 11):
        sub = last40[-length:]
        if last40.count(sub) >= 4:
            return True
    return False

def clean_output(text: str, loop_stopped: bool = False) -> str:
    if "</think>" in text:
        text = text.split("</think>")[-1]
    text = re.sub(r"<think>[\s\S]*$", "", text).strip()
    if loop_stopped and len(text) > 14:
        text = text[:-10].strip()
    return text

def set_sample(sample_text: str):
    st.session_state.input_text = sample_text

st.title("🥸 OjisanGPT")
st.caption("現代日本語をおじさん構文に変換するAI（クラウド動作・スマホ軽量版）")

proc = ensure_llama_server()
if proc is not None and proc.poll() is not None:
    ensure_llama_server.clear()
    proc = ensure_llama_server()

if "input_text" not in st.session_state:
    st.session_state.input_text = ""

st.markdown("**お試し例文（タップで入力）：**")
col1, col2 = st.columns(2)
with col1:
    st.button("📅 会議の連絡", on_click=set_sample, args=("お疲れ様です。明日の会議は15時からです。",), use_container_width=True)
    st.button("🚃 遅刻の連絡", on_click=set_sample, args=("すみません、電車が遅れて少し遅刻します。",), use_container_width=True)
with col2:
    st.button("🍽️ 食事のお誘い", on_click=set_sample, args=("今週末、よかったらご飯に行きませんか？",), use_container_width=True)
    st.button("🙏 お礼", on_click=set_sample, args=("今日は本当にありがとうございました。",), use_container_width=True)

user_text = st.text_area(
    "現代日本語を入力してください",
    key="input_text",
    height=110,
    placeholder="例：明日の朝、大事な会議があるので今日は早く寝ます。",
)

if st.button("🥸 おじさん構文に変換する！", type="primary", use_container_width=True):
    cleaned_input = user_text.strip()
    if not cleaned_input:
        st.warning("変換したい文章を入力してね！😃✋")
    else:
        prompt = (
            f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{cleaned_input}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        result_box = st.empty()
        result_box.info("おじさんが返信を考えています... 🤔")
        raw_text = ""
        loop_stopped = False

        try:
            with requests.post(
                f"{SERVER_URL}/completion",
                json={
                    "prompt": prompt,
                    "n_predict": 160,
                    "temperature": 0.4,
                    "top_p": 0.85,
                    "top_k": 20,
                    "repeat_penalty": 1.06,
                    "cache_prompt": False,
                    "stop": ["<|im_end|>", "<|endoftext|>"],
                    "stream": True,
                },
                stream=True,
                timeout=120,
            ) as resp:
                resp.raise_for_status()
                for raw_line in resp.iter_lines(decode_unicode=False):
                    if not raw_line:
                        continue
                    line = raw_line.decode("utf-8", errors="replace")
                    if not line.startswith("data: "):
                        continue
                    payload = line[6:].strip()
                    if payload == "[DONE]":
                        break
                    data = json.loads(payload)
                    delta = data.get("content", "")
                    if delta:
                        raw_text += delta
                        preview = clean_output(raw_text, False)
                        if preview:
                            result_box.info(preview + " ▌")
                        if is_looping_tail(preview):
                            loop_stopped = True
                            break
                    if data.get("stop"):
                        break
        except Exception as e:
            st.error(f"変換中にエラーが発生しました: {e}")

        final_out = clean_output(raw_text, loop_stopped)
        if final_out:
            result_box.success(final_out)
            st.caption("👇 右上のコピーボタンからそのままLINE等に貼れます")
            st.code(final_out, language=None)
        elif not raw_text:
            result_box.warning("うまく変換できませんでした。もう一度お試しください。")
