"""Push-to-talk latency on the recorded test phrases (voices folder, phrase_*.wav from Record-Samples.bat), fed as if the
key had just been released: recognition -> translator -> first sound of the voice.

    .venv\\Scripts\\python.exe scripts\\bench_ptt.py cpu            recognition and quickmt on the CPU (Parakeet Ultra)
    .venv\\Scripts\\python.exe scripts\\bench_ptt.py cuda           ... on the GPU (Parakeet v3 fp32)
    .venv\\Scripts\\python.exe scripts\\bench_ptt.py cpu --loaded   with 12 busy-loop processes on every CPU thread
    .venv\\Scripts\\python.exe scripts\\bench_ptt.py cpu --mt hymt3 Hy-MT3-1.8B instead of quickmt, in llama-server on the
                                                            CPU with the GPU hidden, as Start-VoiceTranslate.bat runs it
    ... --no-voice   recognition and translation only (when the GPU is busy; the voice part does not depend on them)

Prints medians and maxima; the recognized and translated texts go to
logs\\bench-ptt-<device>-<idle|loaded>[-hymt3].json.
The voice sample is VT_REF (default ref_<VT_SOURCE_LANG>)."""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))
import pipeline as p  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("device", choices=["cpu", "cuda"])
ap.add_argument("--loaded", action="store_true", help="load every CPU thread with a busy loop")
ap.add_argument("--tts", default="1.7B", choices=["0.6B", "1.7B"])
ap.add_argument("--mt", default="quickmt", choices=["quickmt", "hymt3"])
ap.add_argument("--no-voice", action="store_true", help="skip the voice: recognition and translation only")
a = ap.parse_args()

files = sorted(p.VOICES.glob("phrase_*.wav"))
if not files:
    sys.exit(f"No phrase_*.wav in {p.VOICES} — record them with Record-Samples.bat")
asr = p.ASR(provider=a.device, kind="ultra" if a.device == "cpu" else "parakeet")  # before torch starts CUDA
server = None
if a.mt == "hymt3":  # the launcher's llama-server: same arguments, -ngl 0 and no GPU visible
    import urllib.request
    port = int(p.env("VT_LLAMA_PORT", "8093"))
    server = subprocess.Popen([str(p.ROOT / "runtime" / "llama-server.exe"), "-m", str(p.MODELS / p.TRANSLATORS["hymt3"][0]),
                               "--host", "127.0.0.1", "--port", str(port), "-ngl", "0", "-c", "1024", "-fa", "on",
                               "-t", "6", "--jinja", "--no-webui"], env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1"),
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(120):
        try:
            if json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)).get("status") == "ok":
                break
        except Exception:
            time.sleep(0.5)
    else:
        server.kill()
        sys.exit("llama-server did not start")
mt = p.MT(a.device) if a.mt == "quickmt" else p.TRANSLATORS["hymt3"][1]()
tts = None
if not a.no_voice:
    tts = p.TTS(a.tts, p.VOICES / f"{p.env('VT_REF', f'ref_{p.SRC}')}.wav", "", xvec_only=True)
    tts.warmup()
audio0, sr0 = sf.read(files[0], dtype="float32")
asr(audio0, sr0), mt("OK")

busy = []
if a.loaded:
    busy = [subprocess.Popen([sys.executable, "-c", "while True: pass"]) for _ in range(os.cpu_count() or 12)]
    time.sleep(2)
rows, texts = [], []
try:
    for f in files:
        audio, sr = sf.read(f, dtype="float32")
        t0 = time.perf_counter()
        src = asr(audio, sr)
        t1 = time.perf_counter()
        dst = mt(src)
        t2 = time.perf_counter()
        first = None
        for _chunk, _sr in (tts.stream(dst) if tts else []):
            first = first or time.perf_counter()
        first = first or t2
        rows.append((len(audio) / sr, (t1 - t0) * 1000, (t2 - t1) * 1000, (first - t0) * 1000))
        texts.append({"file": f.stem, "src": src, "dst": dst})
finally:
    for b in busy:
        b.kill()
    if server:
        server.kill()

label = f"{a.device}-{'loaded' if a.loaded else 'idle'}" + ("" if a.mt == "quickmt" else f"-{a.mt}")
p.LOGS.mkdir(parents=True, exist_ok=True)
(p.LOGS / f"bench-ptt-{label}.json").write_text(json.dumps(texts, ensure_ascii=False, indent=1), encoding="utf-8")
med = lambda i: statistics.median(r[i] for r in rows)  # noqa: E731
top = lambda i: max(r[i] for r in rows)  # noqa: E731
print(f"{label}: {len(rows)} phrases {min(r[0] for r in rows):.1f}-{max(r[0] for r in rows):.1f} s | "
      f"recognition median {med(1):.0f} ms (max {top(1):.0f}) | {a.mt} median {med(2):.0f} ms (max {top(2):.0f}) | "
      + ("no voice" if a.no_voice else f"key release -> first sound median {med(3):.0f} ms (max {top(3):.0f})"))
