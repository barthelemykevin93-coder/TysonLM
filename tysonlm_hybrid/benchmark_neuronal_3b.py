import time
import psutil
from pathlib import Path
from llama_cpp import Llama

root = Path("tysonlm_hybrid")

llm = Llama(
    model_path=str(root / "models" / "qwen2.5-3b-instruct-q4_k_m.gguf"),
    n_ctx=2048,
    n_threads=4,
    n_threads_batch=4,
    n_batch=128,
    n_gpu_layers=0,
    use_mmap=True,
    chat_format="chatml",
    verbose=False
)

tests = [
    "Bonjour, qui es-tu ?",
    "Ecris une courte histoire de Spider-Man dans un New York enneige.",
    "Explique la difference entre le journal comptable, le grand livre et la balance comptable.",
    "Combien font 150 - 35 - 20 ?",
    "Pourquoi le ciel est-il bleu ?",
    "Invente un dialogue amusant entre deux amis.",
    "Traduis en anglais : Je suis heureux de te rencontrer.",
    "Ecris une fonction Python qui additionne deux nombres."
]

report = [
    "TYSONLM - BENCHMARK NEURONAL ISOLE",
    "Qwen2.5-3B Q4_K_M",
    "Sans historique ni memoire",
    "=" * 60
]

for i, prompt in enumerate(tests, 1):
    llm.reset()

    print(f"\nTEST {i}/{len(tests)} : {prompt}", flush=True)

    start = time.perf_counter()

    result = llm.create_chat_completion(
        messages=[
            {
                "role": "system",
                "content": "Tu es un assistant utile. Reponds en francais."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        max_tokens=256,
        temperature=0.5,
        top_p=0.9,
        repeat_penalty=1.1
    )

    elapsed = time.perf_counter() - start
    answer = result["choices"][0]["message"]["content"]
    count = result["usage"]["completion_tokens"]

    block = (
        f"\nTEST {i}\n"
        f"QUESTION : {prompt}\n"
        f"REPONSE : {answer}\n"
        f"Tokens : {count}\n"
        f"Temps : {elapsed:.2f} s\n"
        f"Vitesse : {count/max(elapsed, 0.001):.2f} t/s\n"
    )

    report.append(block)
    print(block, flush=True)

    (root / "benchmark_neuronal_3b.txt").write_text(
        "\n".join(report), encoding="utf-8"
    )

report.append(
    f"\nRAM disponible : "
    f"{psutil.virtual_memory().available/1024**3:.2f} Go"
)

(root / "benchmark_neuronal_3b.txt").write_text(
    "\n".join(report), encoding="utf-8"
)

print("\nBENCHMARK TERMINE")
