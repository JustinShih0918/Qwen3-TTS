"""Normalize zh-TW markdown typography: full-width punctuation next to CJK, one space between CJK and Latin/digits.
Skips fenced code blocks, inline code, URLs/link targets. Usage: python zhfmt.py file.md [...]"""
import re, sys
CJK = r"㐀-鿿豈-﫿"
FW = "，。：；！？（）、"
PROT = re.compile(r"(`[^`]*`|\]\([^)]*\)|https?://\S+|<[^>]+>)")

IDENT = re.compile(r"^[\w.=\-+*/]*$")

def conv_parens(t):
    out = list(t); stack = []
    for i, ch in enumerate(t):
        if ch == "(": stack.append(i)
        elif ch == ")" and stack:
            j = stack.pop(); inner = t[j + 1:i]
            prev = t[j - 1] if j else ""
            nxt = t[i + 1:i + 2]
            if not inner or (re.match(r"[A-Za-z0-9_\x00]", prev) and IDENT.match(inner) and re.match(r"[A-Za-z_.\[(]", nxt)):
                continue                                   # looks like code: f(x), W(8)
            out[j], out[i] = "（", "）"
    return "".join(out)

def fix(seg):
    if not re.search(f"[{CJK}]", seg):
        return seg
    seg = conv_parens(seg)
    seg = re.sub(r"(?<!\d),|,(?!\d)", "，", seg)                 # keep 1,128
    seg = re.sub(r"(\d*\.\d+),(?=\d)", r"\1，", seg)              # 0.060,3 seed -> clause comma
    seg = re.sub(r"(?<=\d),(?=\d{1,2}(?!\d))", "，", seg)
    seg = re.sub(r"(?<=[^\s|])[ \t]+（", "（", seg)
    seg = seg.replace(";", "；")
    seg = re.sub(r"[ \t]*(?<!\d):(?!\d)|(?<=\d):(?!\d)|(?<!\d):(?=\d)", "：", seg)
    seg = re.sub(r"(?<=[=\w.])(\d):(\d\.\d)", r"\1：\2", seg)
    seg = re.sub(r"(?<=\*\*):", "：", seg)
    seg = re.sub(f"(?<=[{CJK}）])!", "！", seg)
    seg = re.sub(f"(?<=[{CJK}）])\\?", "？", seg)
    seg = re.sub(f"(?<=[{CJK}）])\\.(?=\\s|$)", "。", seg)
    seg = re.sub(r"[ \t]*([，。：；！？、）])", r"\1", seg)
    seg = re.sub(r"（[ \t]*", "（", seg)
    seg = re.sub(r"([，。：；！？、）])[ \t]+(?=[^\s|])", r"\1", seg)
    seg = re.sub(f"([{CJK}])(?=[A-Za-z0-9])", r"\1 ", seg)
    seg = re.sub(f"(?<=[A-Za-z0-9%])([{CJK}])", r" \1", seg)
    return seg

def line(l):
    if l.lstrip().startswith("|") and set(l.replace("|", "").strip()) <= set("-: "): return l
    parts = PROT.split(l)
    # protected tokens sit at odd indices
    outp = []
    for k, p in enumerate(parts):
        outp.append(p if k % 2 else p)
    # process non-protected segments, but keep context by masking protected ones with a neutral Latin placeholder
    masked, store = "", []
    for k, p in enumerate(parts):
        if k % 2: store.append(p); masked += "\x00"
        else: masked += p
    masked = fix(masked)
    it = iter(store)
    res = re.sub("\x00", lambda m: next(it), masked)
    return res

def main(path):
    src = open(path, encoding="utf-8").read().split("\n"); out = []; fence = False
    for l in src:
        if l.strip().startswith("```"): fence = not fence; out.append(l); continue
        out.append(l if fence else line(l))
    open(path, "w", encoding="utf-8").write("\n".join(out))

if __name__ == "__main__":
    for p in sys.argv[1:]: main(p)
