"""Generate one teaser candidate with Nano Banana Pro via OpenRouter, sending a style
reference image (Figure 2 of the paper) together with the text description.

The API key is read exactly as in E:/桌面/Draft/nano_banana/generate.py
(OPENROUTER_API_KEY, else the first line of ~/.config/openrouter/key); it is never printed.
Usage: python gen_ref.py PROMPT.txt REF.png OUT_DIR [--aspect 21:9] [--size 2K]
"""
import argparse, base64, json, pathlib, sys, time, urllib.error, urllib.request

sys.path.insert(0, "E:/桌面/Draft/nano_banana")
from generate import load_key, SYSTEM_PROMPT  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("desc"); ap.add_argument("ref"); ap.add_argument("out")
ap.add_argument("--model", default="google/gemini-3-pro-image")
ap.add_argument("--aspect", default="21:9"); ap.add_argument("--size", default="2K")
a = ap.parse_args()

desc = pathlib.Path(a.desc).read_text(encoding="utf-8").strip()
ref_b64 = base64.b64encode(pathlib.Path(a.ref).read_bytes()).decode()
text = ("The attached image is Figure 2 of the same paper. Match its visual language exactly: the same "
        "house icon shape and colours, the same grey range bars with round ends, the same green and red "
        "price dots, the same light grey plot background with thin white vertical grid lines, and the same "
        "thin dark outlines. Do not copy its layout or any of its text.\n\n"
        "Render an image based on the following detailed description: " + desc +
        "\n Note that do not include figure titles in the image. Diagram:")
payload = {
    "model": a.model,
    "messages": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + ref_b64}},
        ]},
    ],
    "modalities": ["image", "text"],
    "image_config": {"aspect_ratio": a.aspect, "image_size": a.size},
}
req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions",
                             data=json.dumps(payload).encode("utf-8"),
                             headers={"Authorization": "Bearer " + load_key(), "Content-Type": "application/json"})
t0 = time.time()
try:
    with urllib.request.urlopen(req, timeout=600) as r:
        data = json.load(r)
except urllib.error.HTTPError as e:
    sys.exit(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:600]}")
msg = (data.get("choices") or [{}])[0].get("message", {})
imgs = msg.get("images") or []
if not imgs:
    sys.exit("no image returned: " + str(msg.get("content"))[:400])
url = imgs[0]["image_url"]["url"]
out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
path = out / f"teaser_{time.strftime('%Y%m%d_%H%M%S')}.png"
path.write_bytes(base64.b64decode(url.split(",", 1)[1] if "," in url else url))
print(f"saved {path} ({time.time() - t0:.0f}s) cost={data.get('usage', {}).get('cost')}")
