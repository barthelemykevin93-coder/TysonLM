
import json
import sys
from pathlib import Path
import psutil
from llama_cpp import Llama

def main():
    request = json.load(sys.stdin)
    root = Path(__file__).resolve().parents[1]
    models = list(root.rglob(
        "qwen2.5-3b-instruct-q4_k_m.gguf"
    ))

    if len(models) != 1:
        raise RuntimeError("Modele absent ou ambigu.")

    if psutil.virtual_memory().available < 3000 * 2**20:
        raise MemoryError("RAM disponible insuffisante.")

    llm = Llama(
        model_path=str(models[0]),
        n_ctx=1024,
        n_batch=32,
        n_ubatch=32,
        n_threads=4,
        n_threads_batch=4,
        n_gpu_layers=0,
        use_mmap=True,
        use_mlock=False,
        verbose=False
    )

    try:
        messages = request["messages"]

        def cost(items):
            text = "".join(
                "<|im_start|>" + m["role"] + "\n" +
                m["content"] + "<|im_end|>\n"
                for m in items
            ) + "<|im_start|>assistant\n"

            return len(llm.tokenize(
                text.encode("utf-8"),
                add_bos=False,
                special=True
            ))

        while len(messages) > 2 and cost(messages) > 600:
            del messages[1:3]

        if cost(messages) > 600:
            raise ValueError("Message trop long pour le contexte TITAN.")

        result = llm.create_chat_completion(
            messages=messages,
            max_tokens=384,
            temperature=0.5,
            seed=42
        )
        return {
            "answer": result["choices"][0]["message"]["content"],
            "usage": result.get("usage"), "messages": messages
        }
    finally:
        llm.close()

if __name__ == "__main__":
    try:
        print(json.dumps(main(), ensure_ascii=False))
    except Exception as exc:
        print(json.dumps({"error": str(exc)}))
        sys.exit(1)
