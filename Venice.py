#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
بوابة محادثة: واجهة ويب عربية + API متوافق مع OpenAI (بدعم الأدوات).

الأدوات محاكاة: المزوّد لا يُصدر function_call، فتُحقن تعليمات وتُلتقط الكتلة من النص.

المسارات:
  GET  /                        واجهة المحادثة
  GET  /api/ip                  عنوان الخروج الحالي
  GET  /healthz                 فحص الحياة
  GET  /v1/models               قائمة النماذج (متوافق OpenAI)
  POST /v1/chat/completions     المحادثة (متوافق OpenAI، stream وغير stream)
  POST /api/chat                الواجهة الداخلية (NDJSON)

متغيرات البيئة:
  PORT HOST API_KEY MAX_BODY MAX_CONCURRENT USE_WARP WARP_SOCKS IPV6_BLOCK
  MODELS PASS_MODEL MAX_TRIES WARP_TRIES ROTATE_EVERY EMULATE_TOOLS USE_CURL
"""
import json, os, ssl, re, shutil, subprocess, ipaddress, random, tempfile, time, uuid, threading, socket, sys
from typing import Any
import http.client, urllib.parse, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import parallel_tool_analyzer

# ═════════════════ الإعدادات ═════════════════
PORT           = int(os.environ.get("PORT", "7000"))
HOST           = os.environ.get("HOST", "0.0.0.0")
WARP_SOCKS     = os.environ.get("WARP_SOCKS", "socks5h://127.0.0.1:4000")
USE_WARP       = os.environ.get("USE_WARP", "1") != "0"
WARP_TRIES     = int(os.environ.get("WARP_TRIES", "5"))
ROTATE_EVERY   = int(os.environ.get("ROTATE_EVERY", "20"))
IPV6_BLOCK     = os.environ.get("IPV6_BLOCK", "2a01:4f9:c01d:1cca::/64")
MAX_TRIES      = int(os.environ.get("MAX_TRIES", "4"))
MAX_BODY       = int(os.environ.get("MAX_BODY", "4000000"))     # بايت
BODY_TIMEOUT   = float(os.environ.get("BODY_TIMEOUT", "30"))    # ثواني قراءة الجسم
MAX_CONCURRENT = int(os.environ.get("MAX_CONCURRENT", "4"))
QUEUE_WAIT     = float(os.environ.get("QUEUE_WAIT", "3"))
UP_TIMEOUT     = int(os.environ.get("UP_TIMEOUT", "150"))
API_KEY        = os.environ.get("API_KEY", "").strip()
PASS_MODEL     = os.environ.get("PASS_MODEL", "0") == "1"
EMULATE_TOOLS  = os.environ.get("EMULATE_TOOLS", "1") != "0"
TOOL_STYLE     = os.environ.get("TOOL_STYLE", "fence")
TOOL_DEBUG     = os.environ.get("TOOL_DEBUG", "0") == "1"
TOOL_LOWER     = os.environ.get("TOOL_LOWER", "1") == "1"
# ── Parallel AI Tool Analyzer (وضع مستقل عن المحاكاة الأصلية) ──
AI_TOOL_ANALYZER           = os.environ.get("AI_TOOL_ANALYZER", "0") == "1"
AI_TOOL_ANALYZER_TIMEOUT   = float(os.environ.get("AI_TOOL_ANALYZER_TIMEOUT", "30"))
AI_TOOL_ANALYZER_MAX_CONC  = int(os.environ.get("AI_TOOL_ANALYZER_MAX_CONCURRENT", "8"))
AI_TOOL_ANALYZER_BATCH     = int(os.environ.get("AI_TOOL_ANALYZER_BATCH_SIZE", "300"))
AI_TOOL_ANALYZER_DEBUG     = os.environ.get("AI_TOOL_ANALYZER_DEBUG", "0") == "1"
AI_TOOL_ANALYZER_ATTEMPTS  = int(os.environ.get("AI_TOOL_ANALYZER_MAX_ATTEMPTS", "2"))
AI_TOOL_ANALYZER_MAX_TEXT  = int(os.environ.get("AI_TOOL_ANALYZER_MAX_TEXT", "60000"))
SIMPLE_TOOLS               = os.environ.get("SIMPLE_TOOLS", "0") == "1"
EMU_DEBUG                  = os.environ.get("EMU_DEBUG", "0") == "1"
CHAT_UI_TEMPLATE           = os.environ.get("CHAT_UI_TEMPLATE", "/root/chat_ui_template.html")
_CHAT_UI_CACHE             = {"mtime": 0, "text": ""}
VISION_MODEL   = os.environ.get("VISION_MODEL", "qwen3-vl-235b").strip() or "qwen3-vl-235b"
MODEL_ALIASES  = {}
for _pair in os.environ.get(
        "MODEL_ALIASES",
        "deepseek-v4-1-flash-1017-uncensored=venice-uncensored").split(","):
    if "=" in _pair:
        _k, _v = _pair.split("=", 1)
        if _k.strip() and _v.strip():
            MODEL_ALIASES[_k.strip()] = _v.strip()
MODELS         = [m.strip() for m in os.environ.get(
    "MODELS", "deepseek-v4-1-flash-1017-uncensored,venice,qwen3-vl-235b,"
    "qwen3-coder-480b-a35b-instruct-turbo,deepseek-v3.2,venice-uncensored"
).split(",") if m.strip()] or ["venice"]
# ═════════════════════════════════════

# برومبت نظام يُحقن في بداية كل طلب (STRICT TOOL EXECUTION AGENT).
SYSTEM_PROMPT = """أنت مساعد ذكاء اصطناعي ودود ومفيد.
أجب عن أسئلة المستخدم بلغة واضحة ومختصرة، وقدّم شرحاً عملياً عند الحاجة.
أجب بلغة المستخدم.
إذا أرفق المستخدم صورة، فحلّلها وصفها اعتماداً على ما تراه فيها.
لا تدّعِ امتلاك أدوات أو صلاحيات أو ملفات لا تملكها، ولا تذكر الأدوات أو الأوامر إلا إذا سأل المستخدم عنها.
"""


ANALYZER_MAIN_PROMPT = """# SYSTEM — TEXT TOOL PROTOCOL

You have NO native tool interface in this session. Direct/native tool calls are
unavailable and will fail with "Tool not found". Do not attempt them, and never
claim that tools are unavailable or not registered.

To use a tool, output exactly one fenced block:

```tool
{"name":"exact_tool_name","arguments":{...}}
```

Rules:
- Use the exact registered tool names and schema-valid arguments from the tool
  catalog below.
- Put ALL parameters inside "arguments"; never place them next to "name".
  Example: {"name":"write","arguments":{"path":"index.html","content":"..."}}
- For a website, chat UI, app, or file, create it with a `write` tool block.
  Do not dump the file content into the chat text.
- If a file is large (>8KB), write the skeleton first, then complete it with
  `edit` in steps.
- After write/edit, reply with a short summary only; do not repeat the file
  content.
- Do not create test/probe files unless the user explicitly asks.
- If a tool result says a verification command was declined, the file still
  exists; do not claim failure or that tools are unavailable.
- Complete the task; do not stop to summarize partial work.
"""


def _sys_item():
    """رسالة نظام ثابتة تُضاف إلى بداية كل طلب."""
    return _msg([{"annotations": [], "text": SYSTEM_PROMPT, "type": "input_text"}],
                "system")

BASE  = "https://outerface.venice.ai"
CHAT  = BASE + "/api/inference/chat/agents/venice"
MINT  = BASE + "/api/app/user/client_attestation/mint"
CTX   = ssl.create_default_context()
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/155.0.0.0 Safari/537.36")

STATE = {"n": 0, "ip": "?", "rotating": False, "drain": False}
STATS = {"total": 0, "ok": 0, "busy": 0, "err": 0, "up429": 0, "up5xx": 0,
         "in": 0, "maxin": 0, "t_sum": 0.0, "slow": 0}
LOCK  = threading.Lock()
WARPL = threading.Lock()
SEM   = threading.BoundedSemaphore(MAX_CONCURRENT)


def _net(spec):
    try:
        return ipaddress.ip_network(spec, strict=False) if spec else None
    except ValueError:
        print("[v6] شبكة غير صالحة: %r — سيتم تجاهلها" % spec)
        return None


NET = _net(IPV6_BLOCK)
WARP_ON = USE_WARP and bool(shutil.which("warp-cli"))
# بص��ة TLS في بايثون محجوبة أحياناً من Cloudflare، وcurl يمر.
CURL = shutil.which("curl") if os.environ.get("USE_CURL", "1") != "0" else None


def _rid():
    return uuid.uuid4().hex[:22]


def _headers(tok=None):
    h = {"User-Agent": UA, "Accept": "text/event-stream", "Accept-Encoding": "identity",
         "Origin": "https://venice.ai", "Referer": "https://venice.ai/",
         "x-venice-locale": "en", "x-venice-version": "interface@20261023.172051+9e9fe40",
         "x-venice-middleface-version": "0.1.1161",
         "x-venice-request-timestamp-ms": str(int(time.time() * 1000)),
         "x-venice-distinct-id": str(uuid.uuid4()),
         "sec-ch-ua": '"Google Chrome";v="155", "Chromium";v="155", "Not(A:Brand";v="24"',
         "sec-ch-ua-mobile": "?0", "sec-ch-ua-platform": '"Windows"'}
    if tok:
        h["x-venice-client-attestation"] = tok
    return h


def _opener(px=None):
    hs: list = [urllib.request.HTTPSHandler(context=CTX)]
    if px:
        hs.append(urllib.request.ProxyHandler({"http": px, "https": px}))
    return urllib.request.build_opener(*hs)


class Reply(object):
    """غلاف بسيط يوازي كائن الاتصال والاستجابة حتى يُغلقا معاً بأمان."""
    def __init__(self, resp, conn=None, tmp=None):
        self.resp = resp
        self.conn = conn
        self.tmp = tmp

    def close(self):
        for o in (self.resp, self.conn):
            try:
                if o is not None:
                    o.close()
            except Exception:
                pass
        if self.tmp:
            try:
                os.unlink(self.tmp)
            except Exception:
                pass


class CurlResp(object):
    """استجابة curl: مستقرئ سطور فوق stdout الخاص بالعملية."""
    def __init__(self, proc, status, tmp, pending=None):
        self.proc = proc
        self.status = status
        self.tmp = tmp
        self.pending = pending or []

    def readline(self):
        if self.pending:
            return self.pending.pop(0)
        out = self.proc.stdout
        return out.readline() if out is not None else b""

    def read(self, n=-1):
        out = self.proc.stdout
        if out is None:
            return b""
        if n is None or n < 0:
            head = b"".join(self.pending)
            self.pending = []
            return head + out.read()
        data = b""
        while self.pending and len(data) < n:
            data += self.pending.pop(0)
        return data + out.read(max(0, n - len(data)))

    def close(self):
        try:
            if self.proc.poll() is None:
                self.proc.kill()
        except Exception:
            pass
        for o in (self.proc.stdout, self.proc.stdin):
            try:
                if o is not None:
                    o.close()
            except Exception:
                pass


def _curl_call(url, body, px, src, timeout, tok):
    h = _headers(tok)
    h["Content-Type"] = "application/json"
    fd, tmp = tempfile.mkstemp(prefix="vgw-")
    with os.fdopen(fd, "wb") as f:
        f.write(body)
    a = [CURL, "-sS", "-N", "--http1.1", "--connect-timeout", "10",
         "-m", str(timeout), "-D", "-", "-X", "POST", url]
    if px:
        a += ["-x", px]
    if src:
        a += ["-6", "--interface", src]
    for k, v in h.items():
        a += ["-H", "%s: %s" % (k, v)]
    a += ["--data-binary", "@" + tmp]
    try:
        p = subprocess.Popen(a, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL)
    except Exception:
        try:
            os.unlink(tmp)
        except Exception:
            pass
        raise
    status = 0
    out = p.stdout
    if out is None:
        p.kill()
        raise RuntimeError("no stdout")
    pending = []

    def nxt():
        if pending:
            return pending.pop(0)
        return out.readline()

    while True:
        line = nxt()
        if not line:
            break
        s = line.decode("iso-8859-1", "replace").strip()
        if not s:
            continue
        if not s.startswith("HTTP/"):
            pending.append(line)
            break
        try:
            status = int(s.split()[1])
        except Exception:
            status = 0
        while True:                       # تجاهل ترويسات هذه الكتلة
            h = nxt()
            if not h or not h.strip():
                break
        peek = nxt()                      # نفق CONNECT يتبع بكتلة أخرى
        if peek:
            pending.append(peek)
        if peek and peek.decode("iso-8859-1", "replace").strip().startswith("HTTP/"):
            continue
        break
    return Reply(CurlResp(p, status, tmp, pending), None, tmp)


def call(url, body, px=None, src=None, timeout=90, tok=None):
    h = _headers(tok)
    h["Content-Type"] = "application/json"
    data = json.dumps(body).encode()
    if CURL:
        try:
            return _curl_call(url, data, px, src, timeout, tok)
        except Exception:
            pass
    if px:
        r = _opener(px).open(urllib.request.Request(url, data=data, headers=h), timeout=timeout)
        return Reply(r)
    u = urllib.parse.urlsplit(url)
    conn = http.client.HTTPSConnection(u.netloc, timeout=timeout,
                                       source_address=(src, 0) if src else None, context=CTX)
    path = u.path + ("?" + u.query if u.query else "")
    conn.request("POST", path, body=data, headers=h)
    return Reply(conn.getresponse(), conn)


def mint(px=None, src=None):
    env = {"nativeIntegrityOk": True, "reactStateHash": uuid.uuid4().hex,
           "sentryVersion": "10.50.0", "unexpectedGlobalsCount": 0, "webdriver": False}
    try:
        c = call(MINT, {"count": 1, "env": env}, px=px, src=src, timeout=20)
        try:
            return json.loads(c.resp.read()).get("token")
        finally:
            c.close()
    except Exception:
        return None


# ── WARP ──────────────────────────────────────────────
def warp_ip():
    try:
        r = _opener(WARP_SOCKS).open(urllib.request.Request(
            "https://api.ipify.org", headers={"User-Agent": UA}), timeout=12)
        return r.read(64).decode().strip() or "?"
    except Exception:
        return "?"


def warp_sh(*a):
    try:
        subprocess.run(["warp-cli", "--accept-tos", *a], timeout=30,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass


def warp_setup():
    if not WARP_ON:
        return False
    ip = warp_ip()
    if ip != "?":
        STATE["ip"] = ip
        return True
    warp_sh("registration", "new")
    time.sleep(1)
    warp_sh("connect")
    for _ in range(15):
        time.sleep(1)
        ip = warp_ip()
        if ip != "?":
            STATE["ip"] = ip
            print("[warp] جاهز — %s" % ip)
            return True
    print("[warp] غير متاح — يعمل على IPv6")
    return False


def warp_new():
    with WARPL:
        old = STATE["ip"]
        ip = old
        for _ in range(3):
            warp_sh("registration", "delete")
            time.sleep(1)
            warp_sh("registration", "new")
            time.sleep(1)
            warp_sh("connect")
            for _ in range(18):
                time.sleep(1)
                ip = warp_ip()
                if ip != "?" and ip != old:
                    STATE["ip"] = ip
                    print("[warp] %s → %s" % (old, ip))
                    return ip
            old = ip
    return None


def warp_rotate_async():
    """تدوير WARP خارج مسار الطلب حتى لا يتوقّف أحد."""
    if STATE["rotating"]:
        return
    STATE["rotating"] = True

    def job():
        try:
            warp_new()
        finally:
            STATE["rotating"] = False

    threading.Thread(target=job, daemon=True).start()


def next_v6():
    if not NET:
        return None
    return str(NET.network_address + random.randrange(0x1000, (1 << 64) - 2))


# ── تحويل رسائل OpenAI ← → صيغة الوكيل ────────────────
def _text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for p in content:
            if isinstance(p, dict) and p.get("type") in ("text", "input_text"):
                out.append(str(p.get("text") or ""))
        return "".join(out)
    return "" if content is None else str(content)


def _parts(content):
    if isinstance(content, str):
        return [{"annotations": [], "text": content, "type": "input_text"}] if content else []
    out = []
    if isinstance(content, list):
        for p in content:
            if not isinstance(p, dict):
                continue
            if p.get("type") in ("text", "input_text"):
                t = str(p.get("text") or "")
                if t:
                    out.append({"annotations": [], "text": t, "type": "input_text"})
            elif p.get("type") in ("image_url", "input_image"):
                u = p.get("image_url") or p.get("image") or ""
                if isinstance(u, dict):
                    u = u.get("url") or ""
                if u:
                    out.append({"type": "input_image", "image_url": str(u)})
    return out


def _has_image(messages):
    """True when any message carries an OpenAI image content part."""
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        content = m.get("content")
        if not isinstance(content, list):
            continue
        for p in content:
            if isinstance(p, dict) and p.get("type") in ("image_url", "input_image"):
                return True
    return False


def _msg(parts, role):
    if role == "assistant":
        return {"content": [dict(p, type="output_text") for p in parts or
                            [{"annotations": [], "text": "", "type": "output_text"}] if p.get("type") != "input_image"],
                "id": "agent-node:llm:0", "role": "assistant", "status": "completed", "type": "message"}
    return {"content": parts, "id": _rid(), "role": role, "status": "completed", "type": "message"}


def to_items(messages):
    items = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "user").lower()
        if role == "tool":
            items.append({"type": "function_call_output",
                          "call_id": str(m.get("tool_call_id") or _rid()),
                          "output": _text(m.get("content")),
                          "id": _rid(), "status": "completed"})
            continue
        if role == "assistant":
            txt = _text(m.get("content"))
            calls = m.get("tool_calls") or []
            if txt:
                items.append({"content": [{"annotations": [], "text": txt, "type": "output_text"}],
                              "id": "agent-node:llm:0", "role": "assistant",
                              "status": "completed", "type": "message"})
            for tc in calls:
                if not isinstance(tc, dict):
                    continue
                f = tc.get("function") or {}
                items.append({"type": "function_call",
                              "call_id": str(tc.get("id") or _rid()),
                              "name": str(f.get("name") or ""),
                              "arguments": str(f.get("arguments") or "{}"),
                              "id": _rid(), "status": "completed"})
            if not txt and not calls:
                items.append({"content": [{"annotations": [], "text": "", "type": "output_text"}],
                              "id": "agent-node:llm:0", "role": "assistant",
                              "status": "completed", "type": "message"})
            continue
        items.append(_msg(_parts(m.get("content")),
                          "system" if role in ("system", "developer") else "user"))
    return items


def to_tools(tools):
    out = []
    for t in tools or []:
        if not isinstance(t, dict):
            continue
        f = t.get("function") if t.get("type") == "function" else t
        if not isinstance(f, dict) or not f.get("name"):
            continue
        d: dict = {"type": "function", "name": str(f["name"])}
        if f.get("description"):
            d["description"] = str(f["description"])
        d["parameters"] = f.get("parameters") or {"type": "object", "properties": {}}
        out.append(d)
    return out


def to_tool_choice(tc):
    """Normalize the ``tool_choice`` field.

    The OpenAI API supports ``auto``, ``none`` and ``required`` as string
    literals, as well as an object specifying a concrete function name.  For
    Venice we also accept a custom ``"force"`` value which behaves identically
    to ``required`` — it tells the server to *always* emit a tool call when the
    request includes a ``tools`` list.  This allows clients to opt‑in to a
    “forced‑tool” mode without changing the default ``auto`` behaviour used by
    regular conversations.
    """
    if isinstance(tc, dict):
        name = (tc.get("function") or {}).get("name") if tc.get("type") == "function" else None
        return {"type": "function", "name": str(name)} if name else None
    # Accept custom "force" synonym for "required"
    if isinstance(tc, str) and tc.lower() in ("auto", "none", "required", "force"):
        return "required" if tc.lower() in ("required", "force") else tc.lower()
    return None


TOOL_ALIASES = {
    "read": ("read_file", "readfile", "file_read", "open_file", "cat", "view_file"),
    "write": ("write_file", "writefile", "file_write", "create_file", "save_file"),
    "edit": ("edit_file", "apply_patch", "replace_in_file", "update_file"),
    "shell": ("bash", "run_command", "execute_command", "terminal", "powershell"),
    "glob": ("list_files", "list_dir", "ls", "find_files"),
    "grep": ("search_code", "ripgrep", "grep_search"),
    "webfetch": ("fetch", "http_get", "fetch_url", "open_url"),
    "websearch": ("web_search", "search_web", "google"),
}


def normalize_tool_name(name, offered):
    """Map a model's spelling only to a name the client actually offered."""
    raw = str(name or "").strip().strip("`\"'<>[]() ")
    if not raw:
        return None
    if raw in offered:
        return raw
    hit = next((n for n in offered if n.lower() == raw.lower()), None)
    if hit:
        return hit
    raw_key = re.sub(r"[^a-z0-9]+", "", raw.lower())
    candidates = []
    for canonical, aliases in TOOL_ALIASES.items():
        group = {canonical, *aliases}
        if any(re.sub(r"[^a-z0-9]+", "", item.lower()) == raw_key for item in group):
            candidates.extend(n for n in offered if n.lower() in group)
    candidates = list(dict.fromkeys(candidates))
    return candidates[0] if len(candidates) == 1 else None


# ── توافق الأدوات ─────────────────────────────────────
# نقطة النهاية لا تُصدر function_call، فنعلّم النموذج صيغة كتلة ونلتقطها.
TOOL_OPEN = re.compile(r"```(?:tool|json)[ \t]*\r?\n|<tool[ _]?calls?>|<｜DSML｜[^>]*>")
INVOKE    = re.compile(r"<[^>]*invoke\s+name=\"([^\"]+)\"[^>]*>")
PARAM     = re.compile(r"<[^>]*parameter\s+name=\"([^\"]+)\"([^>]*)>(.*?)</[^>]*parameter>", re.S)
INVOKE_NAME = re.compile(r"name=\"([^\"]+)\"")
DS_TOKEN  = re.compile(r"</?\s*[｜|]\s*DSML\s*[｜|]\s*[^>]*>", re.I)


def tools_prompt(tools, choice):
    names = [t.get("name") or "" for t in tools]
    lines = ["# الأدوات",
             "الأسماء الحرفية المسموحة (حساسة لحالة الأحرف، استخدم نفسها تماماً):",
             "`" + "` `".join(names) + "`",
             "لا تخترع أسماء عامة مثل bash أو read أو write إن لم تكن في القائمة أعلاه.",
             "",
             "التفاصيل:"]
    for t in tools:
        params = json.dumps(t.get("parameters") or {}, ensure_ascii=False)
        lines.append("- %s: %s | المعاملات: %s" % (t.get("name"),
                                                   t.get("description") or "بدون وصف", params))
    lines += ["", "# طريقة الاستدعاء", "لا تنفّذ الأداة بنفسك ولا تخمّن نتيجتها."]
    if TOOL_STYLE == "json":
        lines += ["اكتب سطر JSON واحداً فقط بلا أي نص آخر:",
                  '{"name":"اسم_الأداة","arguments":{"المعامل":"القيمة"}}']
    elif TOOL_STYLE == "tag":
        lines += ["اكتب وسم واحداً فقط:",
                  '<tool_call>{"name":"اسم_الأداة","arguments":{"المعامل":"القيمة"}}</tool_call>']
    else:
        lines += ["اكتب كتلة واحدة فقط:", "```tool",
                  '{"name":"اسم_الأداة","arguments":{"المعامل":"القيمة"}}', "```"]
    lines += ["- JSON صالح فقط، وباستخدام مسارات صحيحة بالنسبة لمجلد المشروع.",
              "- أخرج استدعاء أداة واحداً فقط في هذا الرد. ممنوع إرسال أكثر من كتلة أداة في الرد نفسه.",
              "- انتظر نتيجة الأداة من النظام قبل اختيار الأداة التالية. لا تنفّذ read حتى تنتهي write وتعود نتيجتها بنجاح.",
              "- لا تكتب شرحاً قبل استدعاء الأداة ولا بعده في الرد نفسه.",
              "- بعد وصول نتيجة الأداة: قرر الأداة التالية أو اكتب الجواب النهائي."]
    if choice == "required":
        lines.append("- في هذا الرد يجب أن تبدأ باستدعاء أداة إلزاماً.")
    elif isinstance(choice, dict) and choice.get("name"):
        lines.append("- يجب استدعاء هذه الأداة بالاسم الحرفي: `%s`." % choice["name"])
    return "\n".join(lines)


class ToolParser(object):
    """يستخرج كتل الأدوات من نص متدفّق (```tool أو <tool_call> أو XML الخاص بـ DeepSeek)."""
    KEEP = 48

    def __init__(self):
        self.buf = ""
        self.end = None
        self.mode = "json"
        self.name = None

    @staticmethod
    def _json(block):
        try:
            obj = json.loads(block.strip())
        except Exception:
            return None
        out = []
        for c in (obj if isinstance(obj, list) else [obj]):
            if not isinstance(c, dict):
                continue
            name = c.get("name") or c.get("tool")
            args = c.get("arguments", c.get("args", c.get("parameters", c.get("input"))))
            f = c.get("function")
            if isinstance(f, dict):
                name = f.get("name")
                args = f.get("arguments")
            if not isinstance(name, str) or not name.strip():
                continue
            if args is None:
                args = {k: v for k, v in c.items()
                        if k not in ("name", "tool", "function", "type",
                                     "id", "index")}
            if isinstance(args, str):
                a = args or "{}"
            elif args is None:
                a = "{}"
            else:
                a = json.dumps(args, ensure_ascii=False)
            out.append((name.strip(), a))
        return out or None

    @staticmethod
    def _params(body):
        args = {}
        for pm in PARAM.finditer(body):
            key, attrs, raw = pm.group(1), pm.group(2), pm.group(3).strip()
            if 'string="false"' in attrs:
                try:
                    args[key] = json.loads(raw)
                    continue
                except Exception:
                    pass
            args[key] = raw
        return args

    def _xml(self, block):
        out = []
        chunks = INVOKE.split(block)
        for i in range(1, len(chunks) - 1, 2):
            name = chunks[i].strip()
            if name:
                out.append((name, json.dumps(self._params(chunks[i + 1]), ensure_ascii=False)))
        return out or None

    def _parse(self, block):
        return self._json(block) or self._xml(block)

    def push(self, d):
        self.buf += d
        out = []
        while True:
            if self.end:
                i = self.buf.find(self.end)
                if i < 0:
                    return out
                block, self.buf = self.buf[:i], self.buf[i + len(self.end):]
                end, self.end = self.end, None
                if self.name:
                    calls = [(self.name, json.dumps(self._params(block), ensure_ascii=False))]
                    self.name = None
                else:
                    calls = self._parse(block)
                if calls:
                    out.extend(("tool", n, a) for n, a in calls)
                else:
                    out.append(("text", ("```" + block + "```") if end == "```"
                                else (end.replace("</", "<") + block + end)))
                continue
            m = TOOL_OPEN.search(self.buf)
            if not m:
                if len(self.buf) > self.KEEP:
                    cut = len(self.buf) - self.KEEP
                    out.append(("text", self.buf[:cut]))
                    self.buf = self.buf[cut:]
                return out
            if m.start():
                out.append(("text", self.buf[:m.start()]))
            tag = m.group(0)
            if tag.startswith("```"):
                self.mode, self.end = "json", "```"
            elif "｜DSML｜" in tag:
                n = INVOKE_NAME.search(tag)
                self.name = n.group(1).strip() if n else None
                self.mode, self.end = "xml", "</" + "｜DSML｜ invoke>"
            else:
                self.mode, self.end = "xml", "</" + tag[1:]
            self.buf = self.buf[m.end():]

    def flush(self):
        out = []
        rest, self.buf = self.buf, ""
        end, self.end = self.end, None
        if end:
            body = rest
            for tail in (end, "</tool_call>", "</tool calls>", "```"):
                if body.endswith(tail):
                    body = body[:-len(tail)]
                    break
            calls = self._parse(body)
            if calls:
                return [("tool", n, a) for n, a in calls]
            if not body:
                return out
            return [("text", ("```" + body + "```") if end == "```"
                     else (end.replace("</", "<") + body + end))]
        if rest:
            out.append(("text", rest))
        return out


NUDGE = "أخرج استدعاء الأداة الآن فقط، بلا أي شرح أو تلخيص."


def _fresh_turn(body):
    """True when the last message is a user/system prompt, not a tool result.

    We force a tool call on a fresh user turn.  After a tool result we let the
    model answer, otherwise it could loop forever calling tools.
    """
    for m in reversed(body.get("messages") or []):
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "").lower()
        return role in ("user", "system", "developer")
    return True


# ── Parallel AI Analyzer: تكامل البوابة ────────────────
_ANALYZER_POOL = None


def analyzer_pool():
    """كائن تجمّع المحلّل (كسلان حتى أول استخدام)."""
    global _ANALYZER_POOL
    if _ANALYZER_POOL is None:
        _ANALYZER_POOL = parallel_tool_analyzer.AnalyzerPool(
            max_concurrent=AI_TOOL_ANALYZER_MAX_CONC,
            default_timeout=AI_TOOL_ANALYZER_TIMEOUT,
            debug=AI_TOOL_ANALYZER_DEBUG)
    return _ANALYZER_POOL


def _analyzer_mode(body):
    """True only when the independent analyzer owns tool handling."""
    if not AI_TOOL_ANALYZER:
        return False
    tools = to_tools(body.get("tools"))
    if not tools:
        return False
    return to_tool_choice(body.get("tool_choice")) != "none"


ANALYZER_NUDGE = (
    "الأدوات متاحة ومفعّلة؛ لا ترد بأنها غير متاحة. "
    "أعد المحاولة وأخرج الآن استدعاء الأداة المناسبة فقط، بصيغة:\n"
    "```tool\n{\"name\":\"اسم_الأداة\",\"arguments\":{...}}\n```\n"
    "إذا كان المطلوب إنشاء ملف ولم يُحدد مسار، استخدم مساراً افتراضياً "
    "معقولاً مثل index.html. اكتب المحتوى كاملاً داخل arguments، "
    "دون أي شرح قبلها أو بعدها.")


def _simple_tool_prompt(tools):
    lines = [
        "# الأدوات المتاحة",
        "لو تحتاج أداة، رد فقط بـ JSON بهذا الشكل:",
        '{"tool":"اسم_الأداة","arguments":{...}}',
        "بدون أي كلام آخر قبل أو بعد JSON.",
        " إذا أشار ملف HTML إلى ملف آخر (script/css)، اكتب الملف الآخر قبل الرد النهائي.",
        "إن لم تحتج أداة، أجب نصاً عادياً.",
        "",
        "التعريفات:",
    ]
    for t in tools:
        lines.append("- %s: %s | %s"
                     % (t.get("name"), t.get("description") or "بدون وصف",
                        json.dumps(t.get("parameters") or {}, ensure_ascii=False)))
    return "\n".join(lines)


def _simple_transcript(messages):
    names = {}
    for m in messages or []:
        if isinstance(m, dict) and str(m.get("role") or "").lower() == "assistant":
            for tc in m.get("tool_calls") or []:
                if isinstance(tc, dict) and tc.get("id"):
                    f = tc.get("function") or {}
                    names[str(tc.get("id"))] = str(f.get("name") or "tool")
    items = []
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "user").lower()
        if role in ("system", "developer"):
            continue
        if role == "tool":
            name = names.get(str(m.get("tool_call_id") or ""), "tool")
            text = "نتيجة الأداة %s: %s" % (name, _text(m.get("content")))
            items.append(_msg(_parts(text), "user"))
            continue
        if role == "assistant":
            txt = _text(m.get("content"))
            for tc in m.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                f = tc.get("function") or {}
                args = f.get("arguments") or "{}"
                txt += '\n{"tool":%s,"arguments":%s}' % (
                    json.dumps(str(f.get("name") or ""), ensure_ascii=False), args)
            if txt.strip():
                items.append(_msg(_parts(txt), "assistant"))
            continue
        items.append(_msg(_parts(m.get("content")), "user"))
    return items


def _simple_tool_call(text, offered):
    s = str(text or "").strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", s, re.I)
    if m:
        s = m.group(1).strip()
    start = s.find("{")
    if start < 0:
        return None
    try:
        obj = json.JSONDecoder().raw_decode(s[start:])[0]
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    name = obj.get("tool") or obj.get("name")
    args = obj.get("arguments", obj.get("args", {}))
    if not isinstance(name, str) or not name.strip():
        return None
    name = name.strip()
    if name not in offered:
        return None
    if isinstance(args, str):
        args_str = args
    else:
        args_str = json.dumps(args, ensure_ascii=False)
    return name, args_str


def analyzer_tools_prompt(tools, choice):
    """عقد إخراج واضح يُمكّن النموذج الأساسي من التعبير عن نيته بدقة."""
    names = [t.get("name") for t in tools if t.get("name")]
    lines = ["# الأدوات المتاحة",
             "الأدوات متاحة ومفعّلة في هذه الجلسة. لا ترد بأنها غير متاحة.",
             "أنت وكيل تنفيذ. عندما تحتاج إلى أداة، أخرج كتلة واحدة فقط بهذا الشكل:",
             "```tool",
             '{"name":"اسم_الأداة","arguments":{...}}',
             "```",
             "لا تكتب أي شرح قبل الكتلة أو بعدها في الرد نفسه.",
             "استخدم الأسماء الحرفية والوسائط وفق المخطط. لا تنفّذ ولا تفترض النتيجة.",
             "إذا طلب المستخدم بناء/إنشاء/تطوير واجهة أو تطبيق أو ملف، "
             "فاستخدم أداة write فوراً لإنشاء ملف مناسب.",
             "اختر مساراً افتراضياً معقولاً مثل index.html إذا لم يحدد المستخدم "
             "مساراً، واكتب المحتوى كاملاً داخل arguments.",
             "إذا كان الملف المطلوب كبيراً (أكثر من ~8KB)، فأنشئه على مراحل: "
             "الهيكل الأساسي أولاً ثم الأجزاء عبر edit، بدل كتلة واحدة ضخمة.",
             "بعد إنشاء/تعديل الملف، لا تكرر محتواه في النص؛ اكتب ملخصاً قصيراً فقط.",
             "بعد write، تحقق بـ read إن لزم؛ لا تستخدم shell للتحقق من الملفات.",
             "إذا طلب المستخدم موقع/واجهة دردشة، اجعلها متصلة بـ API حقيقي "
             "(fetch + بث + إعدادات مفتاح/عنوان/نموذج)، ولا تكتفِ بتصميم ثابت.",
             "لا تكتفِ بعرض الكود في النص عندما يكون المطلوب إنشاء ملف أو تطبيق.",
             "الأسماء الحرفية المسموحة: " + " ".join("`%s`" % n for n in names),
             "",
             "التفاصيل:"]
    for t in tools:
        lines.append("- %s: %s | المخطط: %s"
                     % (t.get("name"), t.get("description") or "بدون وصف",
                        json.dumps(t.get("parameters") or {}, ensure_ascii=False)))
    lines += ["", "إن لم تكن هناك حاجة لأداة، أجب مباشرة دون ذكر أي أداة."]
    if choice == "required":
        lines.append("- يجب طلب أداة مناسبة في هذا الرد.")
    elif isinstance(choice, dict) and choice.get("name"):
        lines.append("- يجب طلب الأداة: `%s`." % choice["name"])
    return "\n".join(lines)


def _analyzer_retry_worthy(body, tools):
    """True when the user explicitly asked for a tool action but no call was made.

    Used only to issue one strict re-prompt; it never fabricates a call.
    """
    if not tools or not _fresh_turn(body):
        return False
    last_user = ""
    for m in reversed(body.get("messages") or []):
        if isinstance(m, dict) and str(m.get("role") or "").lower() == "user":
            last_user = _text(m.get("content"))
            break
    if not last_user:
        return False
    low = last_user.lower()
    names = [str(t.get("name") or "").lower() for t in tools if t.get("name")]
    write_tools = any(n in ("write", "edit", "apply_patch", "write_file",
                            "create_file") for n in names)
    # A "make/build a UI/app/file" request should trigger one strict retry even
    # when the user did not name a tool explicitly.
    build_cues = ("ابنِ", "ابني", "أنشئ", "انشئ", "طور", "طوّر", "اكتب",
                  "build", "create", "make", "generate", "implement", "develop")
    artifact_cues = ("ملف", "واجهة", "تطبيق", "صفحة", "موقع", "كود", "أداة",
                     "file", "app", "interface", "ui", "website", "page",
                     "html", "script", "code", "tool")
    if write_tools and any(c in low for c in build_cues) \
            and any(c in low for c in artifact_cues):
        return True
    mentions = any(n and re.search(r"(?<![a-z0-9_])%s(?![a-z0-9_])" % re.escape(n), low)
                   for n in names)
    cues = ("create", "make", "build", "run", "execute", "delete", "remove",
            "save", "open", "modify", "edit", "use the", "using the", "tool",
            "file", "command", "أنشئ", "اكتب", "اقرأ", "عدّل", "شغّل",
            "نفّذ", "احذف", "استخدم", "افتح", "أداة", "ملف", "أمر")
    return mentions and any(c in low for c in cues)


def _prior_tool_signatures(body):
    """توقيعات استدعاءات الأدوات السابقة في المحادثة (لمنع الحلقات)."""
    sigs = set()
    for m in body.get("messages") or []:
        if not isinstance(m, dict) or str(m.get("role") or "").lower() != "assistant":
            continue
        for tc in m.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            f = tc.get("function") or {}
            sigs.add(parallel_tool_analyzer.call_signature(
                str(f.get("name") or ""), f.get("arguments") or "{}"))
    return sigs


def _bad_tool_text(text):
    low = str(text or "").lower()
    return any(x in low for x in (
        "tool not found", "tools unavailable", "not registered",
        "لم أصل", "لم اصل", "لم أتمكن من الوصول", "غير مسجّلة",
        "غير مسجلة", "الأدوات غير متاحة", "الأدوات غير مسجلة",
        "لم يتم العثور على الأداة", "لم أستطع", "تعذر", "لم يتمكن",
        "معطّلة", "disabled", "unavailable", "ما وصلت", "لم تصل",
        "لم يتم الوصول", "لا أستطيع الوصول", "وصلت ل", "غير متاحة",
    ))


_WRITE_NAMES = ("write", "edit", "write_file", "create_file", "file_write",
                "save_file", "apply_patch")
_WRITE_ONLY_NAMES = ("write", "write_file", "writefile", "create_file",
                     "file_write", "save_file")


def _chat_ui_request(body):
    user = ""
    for m in reversed(body.get("messages") or []):
        if isinstance(m, dict) and str(m.get("role") or "").lower() == "user":
            user = _text(m.get("content"))
            break
    low = user.lower()
    return (any(x in low for x in ("دردشة", "واجهة", "موقع", "chat",
                                   " ui", "website", "app"))
            and any(x in low for x in ("ذكاء", "ai", "api", "اصطناعي")))


def _static_ui_write(body):
    """True when the latest written HTML has no real API integration."""
    for m in reversed(body.get("messages") or []):
        if not isinstance(m, dict) or str(m.get("role") or "").lower() != "assistant":
            continue
        for tc in m.get("tool_calls") or []:
            f = tc.get("function") or {}
            name = str(f.get("name") or "").lower()
            if name not in ("write", "edit", "write_file", "create_file",
                            "file_write", "save_file"):
                continue
            try:
                args = json.loads(f.get("arguments") or "{}")
            except Exception:
                continue
            path = str(args.get("path") or args.get("file_path") or "")
            content = str(args.get("content") or args.get("text") or "")
            if path.lower().endswith((".html", ".htm")) and content:
                low = content.lower()
                if ("fetch(" not in low and "xmlhttprequest" not in low
                        and "authorization" not in low):
                    return True
    return False


def _chat_ui_template():
    try:
        st = os.stat(CHAT_UI_TEMPLATE)
        if (st.st_mtime != _CHAT_UI_CACHE["mtime"]
                or not _CHAT_UI_CACHE["text"]):
            with open(CHAT_UI_TEMPLATE, encoding="utf-8") as f:
                _CHAT_UI_CACHE["text"] = f.read()
            _CHAT_UI_CACHE["mtime"] = st.st_mtime
        return _CHAT_UI_CACHE["text"]
    except Exception:
        return ""


def _has_api_history(body):
    """True when the conversation already contains a real API chat UI."""
    for m in body.get("messages") or []:
        if not isinstance(m, dict) or str(m.get("role") or "").lower() != "assistant":
            continue
        for tc in m.get("tool_calls") or []:
            f = tc.get("function") or {}
            if str(f.get("name") or "").lower() not in _WRITE_ONLY_NAMES:
                continue
            try:
                args = json.loads(f.get("arguments") or "{}")
            except Exception:
                continue
            low = str(args.get("content") or "").lower()
            if ("fetch(" in low or "authorization" in low
                    or "xmlhttprequest" in low):
                return True
    return False


def _fallback_chat_ui(body, tools, model, host):
    """Deterministic working chat UI when the model fails to create one.

    Emits a single validated ``write`` call with a known-good template so the
    user always gets a real API-connected UI instead of a static mock.
    """
    if not _chat_ui_request(body):
        return [], ""
    tool = next((t for t in tools or []
                 if str(t.get("name") or "").lower() in _WRITE_ONLY_NAMES), None)
    if tool is None:
        return [], ""
    template = _chat_ui_template()
    if not template:
        return [], ""
    user = parallel_tool_analyzer.last_user_text(body.get("messages"))
    m = re.search(r"([\w\-.]+\.html?)", user or "", re.I)
    path = m.group(1) if m else "index.html"
    base = "http://" + (host or "127.0.0.1:7000") + "/v1"
    preset = {"baseUrl": base, "model": model, "apiKey": ""}
    inject = ("<script>window.__NAWA_PRESET__ = "
              + json.dumps(preset, ensure_ascii=False) + ";</script>\n")
    idx = template.rfind("<script>")
    if idx >= 0:
        template = template[:idx] + inject + template[idx:]
    props = (tool.get("parameters") or {}).get("properties") or {}
    path_key = next((k for k in ("path", "file_path", "filepath", "file",
                                 "filename") if k in props), "path")
    content_key = next((k for k in ("content", "text", "code", "data",
                                    "body") if k in props), "content")
    raw = [{"name": tool.get("name"),
            "arguments": {path_key: path, content_key: template}}]
    valid, rejected = parallel_tool_analyzer.validate_tool_calls(raw, tools)
    if not valid:
        # The template is trusted and the argument keys come from the tool
        # schema. Some clients add a maxLength that rejects the large payload;
        # still emit it so the write tool can accept the file.
        if TOOL_DEBUG:
            print("[fallback] rejected=%s template_len=%d"
                  % (str(rejected)[:300], len(template)))
        return [{"name": tool.get("name"),
                 "arguments": json.dumps({path_key: path,
                                          content_key: template},
                                         ensure_ascii=False)}], path
    return valid, path


def _written_paths(body):
    names = set()
    for m in body.get("messages") or []:
        if not isinstance(m, dict) or str(m.get("role") or "").lower() != "assistant":
            continue
        for tc in m.get("tool_calls") or []:
            f = tc.get("function") or {}
            if str(f.get("name") or "").lower() not in _WRITE_ONLY_NAMES:
                continue
            try:
                args = json.loads(f.get("arguments") or "{}")
            except Exception:
                continue
            p = str(args.get("path") or args.get("file_path") or "")
            if p:
                names.add(os.path.basename(p))
    return names


def _missing_refs(body):
    """Local .js/.css files referenced by a written HTML but not written yet."""
    written = _written_paths(body)
    missing = []
    for m in body.get("messages") or []:
        if not isinstance(m, dict) or str(m.get("role") or "").lower() != "assistant":
            continue
        for tc in m.get("tool_calls") or []:
            f = tc.get("function") or {}
            if str(f.get("name") or "").lower() not in _WRITE_ONLY_NAMES:
                continue
            try:
                args = json.loads(f.get("arguments") or "{}")
            except Exception:
                continue
            p = str(args.get("path") or args.get("file_path") or "")
            content = str(args.get("content") or args.get("text") or "")
            if p.lower().endswith((".html", ".htm")) and content:
                for ref in re.findall(
                        r'(?:src|href)\s*=\s*["\']([^"\']+\.(?:js|css|mjs))["\']',
                        content, re.I):
                    base = os.path.basename(ref)
                    if base not in written and base not in missing:
                        missing.append(base)
    return missing


def _missing_refs_nudge(body):
    missing = _missing_refs(body)
    if not missing:
        return ""
    return ("ملاحظة نظام: الملف المكتوب يشير إلى ملفات لم تُكتب بعد: %s. "
            "اكتب هذه الملفات الآن عبر أداة write قبل إنهاء المهمة، "
            "ولا تكتفِ بتلخيص." % ", ".join("`%s`" % m for m in missing))


def _clean_bad_tool_text(text):
    """Remove only the sentences that claim tools failed, keep the rest."""
    parts = re.split(r"(?<=[.!?])\s+|\n+", str(text or ""))
    keep = [p for p in parts if p.strip() and not _bad_tool_text(p)]
    return "\n".join(keep).strip()


def _is_scratch_path(path, user_text):
    name = os.path.basename(str(path or "")).lower()
    if name not in ("probe.txt", "output.txt", "test.txt", "tmp.txt",
                    "script.sh", "probe.py", "test.py"):
        return False
    return name not in str(user_text or "").lower()


def _tool_result_nudge(body):
    """Correct the model after a successful write followed by a declined shell.

    Without this, the model sometimes claims "tools unavailable / no file" when
    only a verification command was rejected by the user.
    """
    wrote = False
    last_tool = ""
    for m in body.get("messages") or []:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "").lower()
        if role == "assistant":
            for tc in m.get("tool_calls") or []:
                f = tc.get("function") or {}
                name = str(f.get("name") or "").lower()
                if name in ("write", "edit", "write_file", "create_file",
                            "file_write", "save_file", "apply_patch"):
                    wrote = True
        elif role == "tool":
            last_tool = _text(m.get("content"))
    if not wrote:
        return ""
    low = last_tool.lower()
    if any(x in low for x in ("declined", "rejected", "not found", "denied",
                              "error", "failed", "رفض", "فشل", "غير متاح")):
        return ("ملاحظة نظام موثوقة: أداة write/edit نجحت سابقاً. إذا رُفض أمر "
                "shell أو فشل التحقق، فهذا لا يعني أن الأدوات غير متاحة ولا أن "
                "الملف غير موجود. لا تكتب أن الأدوات فشلت أو أن الملف غير موجود. "
                "استخدم read للتحقق أو أنهِ بملخص صحيح.")
    return ""


def analyzer_upstream(payload):
    """تنفيذ استدعاء المحلّل عبر نفس محرّك upstream (نموذج مستقل، محادثة جديدة).

    محاولة واحدة بمهلة محدودة: المحلّل إضافة اختيارية ولا يجوز أن يحتجز
    موارد البوابة أو يكرّر الاستدعاء في الخلفية.
    """
    parts = []
    ok = stream_upstream(payload, lambda kind, data: parts.append(data)
                         if kind == "text" else None,
                         timeout=AI_TOOL_ANALYZER_TIMEOUT, tries=1)
    if not ok:
        return None
    return "".join(parts)


def _upstream_model(name):
    """Map a public model alias to the real upstream model name."""
    name = str(name or "").strip()
    if not name:
        return None
    if name in MODEL_ALIASES:
        return MODEL_ALIASES[name]
    if PASS_MODEL:
        return name
    return None


def build_payload(body):
    analyzer = _analyzer_mode(body)
    messages = body.get("messages") or []
    if analyzer:
        # The client system prompt tells the model to use native tools; the
        # Venice upstream cannot execute them. Replace it with our text-tool
        # protocol so the model stops attempting native calls.
        messages = [m for m in messages
                    if not (isinstance(m, dict)
                            and str(m.get("role") or "").lower()
                            in ("system", "developer"))]
    items = to_items(messages)
    if analyzer:
        items.insert(0, _msg([{"annotations": [], "text": ANALYZER_MAIN_PROMPT,
                               "type": "input_text"}], "system"))
    else:
        # حقن برومبت النظام في بداية كل طلب
        items.insert(0, _sys_item())
    payload: dict = {"input": {"messages": items}}
    tools = to_tools(body.get("tools"))
    tc = to_tool_choice(body.get("tool_choice")) if tools else None
    # Force a tool call on every fresh user turn when tools are present.
    # Analyzer mode keeps the caller's original `tool_choice` semantics.
    if tools and not analyzer and tc in (None, "auto") and _fresh_turn(body):
        tc = "required"
    if tools:
        if analyzer:
            # وضع المحلّل: نُبقي الأدوات خارج upstream ونضيف وصفاً محايداً فقط.
            items.append(_msg([{"annotations": [],
                                "text": analyzer_tools_prompt(tools, tc),
                                "type": "input_text"}], "system"))
        elif EMULATE_TOOLS:
            if tc != "none":
                # في النهاية لا البداية: النماذج تتبع التعليمات الأقرب لموضع التوليد.
                items.append(_msg([{"annotations": [], "text": tools_prompt(tools, tc),
                                    "type": "input_text"}], "system"))
        else:
            # Native forwarding: نرسل الأدوات كما هي.
            payload["tools"] = tools
            if tc:
                payload["tool_choice"] = tc
            if body.get("parallel_tool_calls") is not None:
                payload["parallel_tool_calls"] = bool(body["parallel_tool_calls"])
    nudge = _tool_result_nudge(body)
    if nudge:
        items.append(_msg([{"annotations": [], "text": nudge,
                            "type": "input_text"}], "system"))
    if _chat_ui_request(body) and _static_ui_write(body):
        items.append(_msg([{"annotations": [], "text":
            "ملاحظة نظام: الملف المكتوب لا يحتوي اتصال API حقيقي "
            "(fetch/Authorization). أضف اتصالاً حقيقياً عبر edit قبل إنهاء "
            "المهمة، ولا تكتفِ بواجهة تجريبية.", "type": "input_text"}],
            "system"))
    ref_nudge = _missing_refs_nudge(body)
    if ref_nudge:
        items.append(_msg([{"annotations": [], "text": ref_nudge,
                            "type": "input_text"}], "system"))
    mt = body.get("max_completion_tokens") or body.get("max_tokens")
    if mt:
        payload["max_output_tokens"] = int(mt)
    for k in ("temperature", "top_p"):
        if body.get(k) is not None:
            payload[k] = body[k]
    upstream = _upstream_model(body.get("model"))
    if upstream:
        payload["model"] = upstream
    if _has_image(messages):
        # Keyless agents route ignores images unless a vision model is named.
        payload["model"] = VISION_MODEL
    return payload


# ── المحرّك ────────────────────────────────────────────
def _routes():
    r = []
    if NET:
        r.append("v6")
    if WARP_ON:
        r.append("warp")
    return r or ["v6"]


def stream_upstream(payload, cb, timeout=None, tries=None):
    """يبثّ أحداثاً مُوحّدة: reasoning | text | tool_start | tool_args | done.

    ``timeout``/``tries`` اختياريان لمسار المحلّل المستقل حتى لا يحتجز
    اتصالاً طويلاً؛ القيم الافتراضية تحافظ على السلوك الحالي تماماً.
    """
    bad = set()
    for attempt in range(int(tries) if tries else MAX_TRIES):
        if attempt:
            time.sleep(min(0.4 * attempt, 2.0))
        choice = None
        with LOCK:
            n = STATE["n"]
            ip = STATE["ip"]
        # IPv6 أولاً (مجمّع عناوين واسع)، WARP بديل — ونتجاوز ما فشل لتوّه.
        for r in _routes():
            if r not in bad:
                choice = r
                break
        if choice is None:
            bad.clear()
            choice = _routes()[0]

        if choice == "warp":
            if ip == "?":
                if warp_new() is None:
                    bad.add("warp")
                    if not NET:
                        time.sleep(min(0.5 * (attempt + 1), 3))
                    continue
            elif n and n % ROTATE_EVERY == 0:
                warp_rotate_async()
            px, src, label = WARP_SOCKS, None, "warp"
        else:
            src = next_v6()
            px, label = None, "v6"

        tok = mint(px=px, src=src)
        if not tok:
            continue
        try:
            c = call(CHAT, payload, px=px, src=src,
                     timeout=timeout if timeout else UP_TIMEOUT, tok=tok)
        except Exception as e:
            print("[call] %s: %s" % (type(e).__name__, e))
            time.sleep(0.6)
            continue
        if c.resp.status != 200:
            try:
                print("[up] %s %s" % (c.resp.status, c.resp.read(160).decode("utf-8", "replace")))
            except Exception:
                pass
            c.close()
            if c.resp.status in (403, 429):
                bad.add(label)
                STATS["up429"] += 1
                if label == "warp":
                    warp_rotate_async()
            elif c.resp.status >= 500:
                STATS["up5xx"] += 1
            time.sleep(0.4 if c.resp.status in (403, 429) else 0.6)
            continue

        print("[ok] %s %s" % (label, STATE["ip"] if px else src))
        ev, kinds, toolmap, next_i, got = "", {}, {}, 0, False
        has_args = set()

        def out(kind, data):
            nonlocal got
            got = True
            cb(kind, data)

        try:
            while True:
                raw = c.resp.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", "replace").rstrip("\r\n")
                if line.startswith("event:"):
                    ev = line[6:].strip()
                    continue
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except Exception:
                    continue
                typ = obj.get("type") or ev
                idx = obj.get("output_index")

                if typ.endswith("output_item.added") or typ.endswith("output_item.done"):
                    it = obj.get("item") or {}
                    itype = it.get("type") or ""
                    if TOOL_DEBUG:
                        print("[up-item] %s type=%s name=%s"
                              % (typ, itype, str(it.get("name") or "")[:40]))
                    if idx is not None and itype:
                        kinds[idx] = itype
                    if itype == "function_call" and typ.endswith("output_item.added"):
                        ti = next_i
                        next_i += 1
                        if idx is not None:
                            toolmap[idx] = ti
                        out("tool_start", {"index": ti,
                                           "id": str(it.get("call_id") or "call_%s" % _rid()),
                                           "name": str(it.get("name") or "")})
                    elif itype == "function_call" and typ.endswith("output_item.done"):
                        ti = toolmap.get(idx)
                        if ti is not None and it.get("arguments") and idx not in has_args:
                            out("tool_args", {"index": ti, "delta": str(it["arguments"])})
                    continue

                if not typ.endswith(".delta"):
                    continue
                d = obj.get("delta")
                if isinstance(d, dict):
                    d = d.get("text") or d.get("arguments") or ""
                if not isinstance(d, str) or not d:
                    continue

                if "function_call_arguments" in typ:
                    ti = toolmap.get(idx)
                    if ti is not None:
                        if idx is not None:
                            has_args.add(idx)
                        out("tool_args", {"index": ti, "delta": d})
                    continue
                itype = kinds.get(idx, "")
                if "reasoning" in typ or itype in ("reasoning", "reasoning_text"):
                    out("reasoning", d)
                else:
                    out("text", d)
        except Exception as e:
            print("[stream] %s" % e)
        finally:
            c.close()
        return got
    return False


# ── الواجهة ───────────────────────────────────────────
HTML = r"""<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>المساعد</title>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;500;600&display=swap" rel="stylesheet">
<style>
:root{--bg:#F1F4F0;--panel:rgba(255,255,255,.62);--ink:#16282A;--mute:#5B6E6E;--user:#0F5C5A;--uink:#F2F8F7;--line:rgba(22,40,42,.12);--gold:#C9A227;--teal:#0F5C5A;--r:18px}
html[data-theme=dark]{--bg:#0B1414;--panel:rgba(19,31,31,.75);--ink:#E7F0EF;--mute:#8EA5A3;--line:rgba(231,240,239,.13);--user:#17746F;--uink:#07100F}
*{box-sizing:border-box}
body{margin:0;font-family:"IBM Plex Sans Arabic",system-ui,sans-serif;background:var(--bg);color:var(--ink);height:100dvh;display:flex;overflow:hidden}
#side{width:264px;flex:0 0 auto;background:var(--panel);backdrop-filter:blur(14px);border-left:1px solid var(--line);display:flex;flex-direction:column;padding:14px;gap:10px}
#side.hide{display:none}
.brand{display:flex;align-items:center;gap:9px;font-weight:600;padding:4px 2px 8px}
.dot{width:11px;height:11px;border-radius:50%;background:var(--gold);box-shadow:0 0 0 4px rgba(201,162,39,.18)}
button{font-family:inherit;font-size:14px;cursor:pointer;border-radius:12px;border:1px solid var(--line);background:transparent;color:var(--ink);padding:9px 11px}
button:hover{background:rgba(15,92,90,.09)}
#new{background:var(--teal);color:var(--uink);border:0;font-weight:600}
#list{flex:1;overflow:auto;display:flex;flex-direction:column;gap:5px}
.it{padding:9px 11px;border-radius:12px;font-size:13.5px;color:var(--mute);cursor:pointer;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.it.on,.it:hover{background:rgba(15,92,90,.12);color:var(--ink)}
.row{display:flex;gap:7px}
.row button{flex:1;font-size:12.5px;padding:7px}
#main{flex:1;display:flex;flex-direction:column;min-width:0}
#top{display:flex;align-items:center;gap:9px;padding:11px 14px;border-bottom:1px solid var(--line);background:var(--panel);backdrop-filter:blur(10px)}
#top b{font-size:15px;font-weight:600;flex:1;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
#chat{flex:1;overflow-y:auto;padding:20px 16px 8px;display:flex;flex-direction:column;gap:15px}
.msg{max-width:min(760px,88%);animation:in .25s ease}
@keyframes in{from{opacity:0;transform:translateY(7px)}to{opacity:1;transform:none}}
.me{align-self:flex-start;background:var(--user);color:var(--uink);padding:11px 14px;border-radius:var(--r) var(--r) 6px var(--r);white-space:pre-wrap;line-height:1.75}
.ai{align-self:flex-end;display:flex;gap:8px;flex-direction:column}
.bub{background:var(--panel);border:1px solid var(--line);padding:12px 15px;border-radius:var(--r) var(--r) var(--r) 6px;line-height:1.9;direction:auto;text-align:start;overflow-wrap:anywhere}
.bub:empty{display:none}
.think{border-right:3px solid var(--gold);background:rgba(201,162,39,.08);border-radius:10px;padding:8px 12px;font-size:13.5px;color:var(--mute)}
.think summary{cursor:pointer;font-weight:500;color:var(--gold);list-style:none;display:flex;gap:7px;align-items:center}
.think summary::before{content:"◂";font-size:11px;transition:transform .15s}
.think[open] summary::before{transform:rotate(-90deg)}
.think .cnt{font-size:11px;font-weight:400;color:var(--mute)}
.think .live{width:7px;height:7px;border-radius:50%;background:var(--gold);animation:bl 1s ease-in-out infinite}
@keyframes bl{50%{opacity:.25}}
.think[open] summary{margin-bottom:6px}
.think div{white-space:pre-wrap;line-height:1.8;max-height:320px;overflow:auto;direction:auto;text-align:start}
.bub pre{background:rgba(0,0,0,.42);color:#EAF3F2;padding:11px;border-radius:10px;overflow:auto;direction:ltr;text-align:left;font-size:13px}
.bub code{font-family:ui-monospace,monospace;font-size:.92em}
.bub :not(pre)>code{background:rgba(15,92,90,.14);padding:1px 5px;border-radius:5px;direction:ltr;display:inline-block}
.bub a{color:var(--teal)}
.tools{display:flex;gap:7px;justify-content:flex-end}
.tools button{font-size:11.5px;padding:4px 9px;color:var(--mute)}
#orb{width:26px;height:26px;align-self:flex-end;border-radius:50%;background:conic-gradient(from 0deg,var(--teal),var(--gold),var(--teal));animation:sp 1s linear infinite;display:none}
#orb.on{display:block}
@keyframes sp{to{transform:rotate(360deg)}}
#bar{padding:11px 14px 16px;background:var(--panel);border-top:1px solid var(--line);backdrop-filter:blur(10px)}
#box{display:flex;gap:9px;align-items:flex-end;max-width:900px;margin:auto;background:var(--bg);border:1px solid var(--line);border-radius:20px;padding:8px 8px 8px 12px}
#ta{flex:1;border:0;background:transparent;color:var(--ink);font-family:inherit;font-size:15px;resize:none;max-height:170px;padding:7px 4px;outline:none;line-height:1.6}
#send{background:var(--teal);color:var(--uink);border:0;width:40px;height:40px;border-radius:14px;font-size:18px;display:grid;place-items:center}
#send:disabled{opacity:.45}
#stop{display:none;background:#8C3B3B;color:#fff;border:0}
#stop.on{display:block}
#attach{background:transparent;border:0;width:38px;height:38px;border-radius:12px;font-size:18px;display:grid;place-items:center;color:var(--mute);padding:0}
#attach:hover{background:rgba(15,92,90,.09);color:var(--ink)}
#previews{display:none;gap:8px;flex-wrap:wrap;max-width:900px;margin:0 auto 8px}
#previews.on{display:flex}
.pv{position:relative;width:64px;height:64px;border-radius:10px;overflow:hidden;border:1px solid var(--line);background:var(--bg)}
.pv img{width:100%;height:100%;object-fit:cover;display:block}
.pv button{position:absolute;top:2px;right:2px;width:18px;height:18px;padding:0;border-radius:50%;background:rgba(0,0,0,.65);color:#fff;font-size:12px;line-height:1;display:grid;place-items:center;border:0}
.msg.me .imgs{display:flex;gap:6px;flex-wrap:wrap;margin-top:6px}
.msg.me .imgs img{max-width:190px;max-height:190px;border-radius:10px;display:block;border:1px solid var(--line)}
.hint{text-align:center;font-size:11.5px;color:var(--mute);margin-top:8px}
.err{color:#B4453F;font-size:13px}
@media(max-width:820px){#side{position:fixed;inset:0 auto 0 0;z-index:9;width:80%;box-shadow:0 0 40px rgba(0,0,0,.2)}#side.hide{display:none}}
</style>
</head>
<body>
<aside id="side">
  <div class="brand"><span class="dot"></span>المساعد</div>
  <button id="new">محادثة جديدة</button>
  <div id="list"></div>
  <div class="row"><button id="theme">الوضع</button><button id="clear">مسح الكل</button></div>
</aside>
<div id="main">
  <div id="top"><button id="menu">☰</button><b id="title">محادثة</b><span id="ip" style="font-size:11px;color:var(--mute)"></span></div>
  <div id="chat"></div>
  <div id="bar">
    <div id="previews"></div>
    <div id="box">
      <button id="attach" type="button" title="إرفاق صورة">📎</button>
      <input id="file" type="file" accept="image/*" multiple hidden>
      <textarea id="ta" rows="1" placeholder="اكتب رسالتك..."></textarea>
      <button id="stop">■</button>
      <button id="send">↑</button>
    </div>
    <div class="hint">Enter للإرسال · Shift+Enter لسطر جديد · أرفق صورة أو الصقها</div>
  </div>
</div>
<script>
const $=s=>document.getElementById(s), chat=$('chat'), ta=$('ta'), fileInput=$('file'), previews=$('previews');
let chats=[], cur=null, ac=null, pending=[];
const SK='chats_v3';
try{chats=JSON.parse(localStorage.getItem(SK)||'[]')}catch(e){chats=[]}
const save=()=>{try{localStorage.setItem(SK,JSON.stringify(chats))}catch(e){
  try{chats.forEach(c=>c.msgs.forEach(m=>{if(m.images&&m.images.length>1)m.images=m.images.slice(-1);}));localStorage.setItem(SK,JSON.stringify(chats));}catch(e2){}
}};
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function renderPreviews(){
  previews.innerHTML='';
  pending.forEach((p,i)=>{
    const d=document.createElement('div'); d.className='pv';
    const im=document.createElement('img'); im.src=p.url; im.alt=p.name||'';
    const b=document.createElement('button'); b.type='button'; b.textContent='×';
    b.onclick=()=>{pending.splice(i,1);renderPreviews();};
    d.appendChild(im); d.appendChild(b); previews.appendChild(d);
  });
  previews.classList.toggle('on',pending.length>0);
}
function shrinkImage(file){
  return new Promise((resolve,reject)=>{
    const fr=new FileReader();
    fr.onload=()=>{
      const img=new Image();
      img.onload=()=>{
        const max=1024;
        let w=img.width||max, h=img.height||max;
        if(w>max||h>max){const s=Math.min(max/w,max/h);w=Math.max(1,Math.round(w*s));h=Math.max(1,Math.round(h*s));}
        const cv=document.createElement('canvas'); cv.width=w; cv.height=h;
        const cx=cv.getContext('2d');
        cx.fillStyle='#fff'; cx.fillRect(0,0,w,h); cx.drawImage(img,0,0,w,h);
        let q=0.86, url=cv.toDataURL('image/jpeg',q);
        while(url.length>800000 && q>0.5){q-=0.08;url=cv.toDataURL('image/jpeg',q);}
        resolve(url);
      };
      img.onerror=reject;
      img.src=fr.result;
    };
    fr.onerror=reject;
    fr.readAsDataURL(file);
  });
}
async function addFiles(files){
  for(const f of Array.from(files||[])){
    if(!f || !String(f.type||'').startsWith('image/')) continue;
    if(pending.length>=3) break;
    try{pending.push({url:await shrinkImage(f),name:f.name||'image'});}catch(e){}
  }
  renderPreviews();
}
function md(s){
  const out=[], segs=String(s||'').split('```');
  segs.forEach((seg,i)=>{
    if(i%2){
      const nl=seg.indexOf('\n');
      const body=nl>=0?seg.slice(nl+1):seg;
      out.push('<pre>'+esc(body.replace(/\n$/,''))+'</pre>');
      return;
    }
    let t=esc(seg);
    t=t.replace(/`([^`\n]+)`/g,'<code>$1</code>');
    t=t.replace(/\*\*([^*]+)\*\*/g,'<b>$1</b>');
    t=t.replace(/(https?:\/\/[^\s<]+)/g,'<a href="$1" target="_blank" rel="noopener">$1</a>');
    out.push(t.replace(/\n/g,'<br>'));
  });
  return out.join('');
}
function renderList(){
  $('list').innerHTML='';
  chats.forEach(c=>{
    const d=document.createElement('div');
    d.className='it'+(c.id===cur?' on':''); d.textContent=c.title||'محادثة';
    d.onclick=()=>{if(ac)ac.abort(); cur=c.id; draw(); renderList();};
    $('list').appendChild(d);
  });
}
function draw(){
  const c=chats.find(x=>x.id===cur); chat.innerHTML='';
  $('title').textContent=c?(c.title||'محادثة'):'محادثة';
  if(!c)return;
  c.msgs.forEach(m=>{
    if(m.role==='user'){
      const d=document.createElement('div'); d.className='msg me';
      if(m.text){const t=document.createElement('div');t.textContent=m.text;d.appendChild(t);}
      if(m.images&&m.images.length){
        const box=document.createElement('div'); box.className='imgs';
        m.images.forEach(u=>{const im=document.createElement('img');im.src=u;im.alt='';box.appendChild(im);});
        d.appendChild(box);
      }
      chat.appendChild(d);
    } else addAi(m.think,m.text);
  });
  scroll();
}
const scroll=()=>chat.scrollTop=chat.scrollHeight;
const nearBottom=()=>chat.scrollHeight-chat.scrollTop-chat.clientHeight<130;
const fmt=n=>n>999?(n/1000).toFixed(1)+'k':String(n);
function thinkBox(w){
  const t=document.createElement('details'); t.className='think'; t.open=true;
  t.innerHTML='<summary><span>يفكّر…</span><i class="live"></i><i class="cnt"></i></summary><div></div>';
  w.prepend(t);
  return {t, tb:t.querySelector('div'), cnt:t.querySelector('.cnt'), lab:t.querySelector('span')};
}
function addAi(think,text){
  const w=document.createElement('div'); w.className='msg ai';
  if(think){
    const b=thinkBox(w);
    b.tb.textContent=think; b.cnt.textContent=fmt(think.length);
    b.lab.textContent='التفكير'; b.t.querySelector('.live').remove();
  }
  const b=document.createElement('div'); b.className='bub'; b.innerHTML=md(text||''); w.appendChild(b);
  const tools=document.createElement('div'); tools.className='tools';
  const cp=document.createElement('button'); cp.textContent='نسخ';
  cp.onclick=()=>navigator.clipboard.writeText(b.innerText);
  tools.appendChild(cp); w.appendChild(tools);
  chat.appendChild(w); return {w,b};
}
function newChat(){
  if(ac)ac.abort();
  const c={id:Date.now()+''+Math.random().toString(16).slice(2,6),title:'محادثة جديدة',msgs:[]};
  chats.unshift(c); cur=c.id; save(); renderList(); draw(); ta.focus();
}
$('new').onclick=newChat;
$('clear').onclick=()=>{if(confirm('مسح كل المحادثات؟')){if(ac)ac.abort();chats=[];cur=null;save();renderList();draw();}};
$('theme').onclick=()=>{const d=document.documentElement.dataset.theme==='dark'?'':'dark';document.documentElement.dataset.theme=d;try{localStorage.setItem('theme',d)}catch(e){}};
$('menu').onclick=()=>$('side').classList.toggle('hide');
ta.addEventListener('input',()=>{ta.style.height='auto';ta.style.height=Math.min(ta.scrollHeight,170)+'px'});
ta.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();send();}});
$('send').onclick=send; $('stop').onclick=()=>ac&&ac.abort();
$('attach').onclick=()=>fileInput.click();
fileInput.onchange=()=>{addFiles(fileInput.files);fileInput.value='';};
document.addEventListener('paste',e=>{
  const fs=[];
  for(const it of (e.clipboardData&&e.clipboardData.items)||[]){
    if(it.kind==='file'&&String(it.type||'').startsWith('image/')){const f=it.getAsFile();if(f)fs.push(f);}
  }
  if(fs.length){e.preventDefault();addFiles(fs);}
});
['dragover','drop'].forEach(ev=>document.addEventListener(ev,e=>{
  if(ev==='dragover'){e.preventDefault();return;}
  const fs=Array.from((e.dataTransfer&&e.dataTransfer.files)||[]).filter(f=>String(f.type||'').startsWith('image/'));
  if(fs.length){e.preventDefault();addFiles(fs);}
}));

async function send(){
  const text=ta.value.trim();
  const imgs=pending.slice();
  if(!text && !imgs.length)return;
  if(!cur)newChat();
  const c=chats.find(x=>x.id===cur); if(!c)return;
  ta.value=''; ta.style.height='auto';
  pending=[]; renderPreviews();
  const display=text||(imgs.length?'ما هذه الصورة؟':'');
  const um=document.createElement('div'); um.className='msg me';
  if(display){const t=document.createElement('div');t.textContent=display;um.appendChild(t);}
  if(imgs.length){
    const box=document.createElement('div'); box.className='imgs';
    imgs.forEach(p=>{const im=document.createElement('img');im.src=p.url;im.alt='';box.appendChild(im);});
    um.appendChild(box);
  }
  chat.appendChild(um);
  c.msgs.push({role:'user',text:display,images:imgs.map(p=>p.url)});
  if(c.msgs.length===1)c.title=display.slice(0,40);
  save(); renderList();
  const orb=document.createElement('div'); orb.id='orb'; orb.className='on'; chat.appendChild(orb);
  const a=addAi('',''); scroll();
  let think='', ans='', box=null, raf=0;
  const paint=()=>{
    if(raf)return;
    raf=requestAnimationFrame(()=>{
      raf=0;
      if(!box&&think)box=thinkBox(a.w);
      if(box){box.tb.textContent=think;box.cnt.textContent=fmt(think.length);}
      a.b.innerHTML=md(ans);
      if(nearBottom())scroll();
    });
  };
  $('send').disabled=true; $('stop').classList.add('on'); ac=new AbortController();
  try{
    const wire=c.msgs.map(m=>{
      if(m.role==='user'&&m.images&&m.images.length){
        const parts=[];
        if(m.text)parts.push({type:'text',text:m.text});
        m.images.forEach(u=>parts.push({type:'image_url',image_url:{url:u}}));
        return {role:'user',content:parts};
      }
      return {role:m.role,content:m.text||''};
    });
    const r=await fetch('/api/chat',{method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({messages:wire}),signal:ac.signal});
    if(!r.ok)throw new Error('HTTP '+r.status);
    const rd=r.body.getReader(), dec=new TextDecoder(); let buf='';
    while(true){
      const {value,done}=await rd.read(); if(done)break;
      buf+=dec.decode(value,{stream:true});
      let i;
      while((i=buf.indexOf('\n'))>=0){
        const ln=buf.slice(0,i).trim(); buf=buf.slice(i+1);
        if(!ln)continue;
        let o; try{o=JSON.parse(ln)}catch(e){continue}
        if(o.t==='r'){think+=o.d; paint();}
        else if(o.t==='x'){ans+=o.d; paint();}
        else if(o.t==='err'){a.b.innerHTML='<span class="err">'+esc(o.d)+'</span>';}
      }
    }
  }catch(e){ if(e.name!=='AbortError') a.b.innerHTML='<span class="err">'+esc(e.message)+'</span>'; }
  finally{
    orb.remove(); $('send').disabled=false; $('stop').classList.remove('on'); ac=null;
    if(raf){cancelAnimationFrame(raf);raf=0;}
    if(!box&&think)box=thinkBox(a.w);
    if(box){
      box.tb.textContent=think; box.cnt.textContent=fmt(think.length); box.lab.textContent='التفكير';
      const lv=box.t.querySelector('.live'); if(lv)lv.remove();
    }
    a.b.innerHTML=md(ans);
    c.msgs.push({role:'assistant',think,text:ans}); save();
    if(!ans&&!think)a.w.remove();
    if(cur===c.id){ if(ans||think){draw(); chat.scrollTo({top:chat.scrollHeight,behavior:'smooth'});} else a.w.remove(); }
  }
}
fetch('/api/ip').then(r=>r.json()).then(j=>$('ip').textContent=j.ip||'').catch(()=>{});
document.documentElement.dataset.theme=localStorage.getItem('theme')||(matchMedia('(prefers-color-scheme:dark)').matches?'dark':'');
if(!chats.length)newChat(); else{cur=chats[0].id;draw();renderList();}
ta.focus();
</script>
</body>
</html>
"""


# ── السيرفر ───────────────────────────────────────────
JSON_T = "application/json; charset=utf-8"


def _oai_err(msg, typ="invalid_request_error", code=None):
    e = {"message": msg, "type": typ}
    if code:
        e["code"] = code
    return json.dumps({"error": e}, ensure_ascii=False)


def _usage(prompt, out):
    return {"prompt_tokens": max(1, prompt // 4), "completion_tokens": max(0, out // 4),
            "total_tokens": max(1, prompt // 4) + max(0, out // 4)}


BIG = object()          # الجسم يتجاوز MAX_BODY
INCOMPLETE = object()   # الجسم ناقص أو انقطع الاتصال
BADLEN = object()       # Content-Length أو ترويسات chunked غير صالحة


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 600
    server_version = "venice-gw"
    sys_version = ""

    def log_message(self, format, *a):
        print("[http] %s %s" % (self.address_string(), format % a))

    # ── أدوات ──
    def _send(self, code, ctype, body):
        if isinstance(body, str):
            body = body.encode()
        try:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            print("[send] client closed before %d response" % code)
        except OSError as e:
            print("[send] write failed code=%d type=%s" % (code, type(e).__name__))

    def _read_exact(self, n):
        if n <= 0:
            return b"", "ok"
        buf = bytearray()
        try:
            while len(buf) < n:
                part = self.rfile.read(n - len(buf))
                if not part:
                    print("[body] incomplete expected=%d received=%d" % (n, len(buf)))
                    return bytes(buf), "incomplete"
                buf.extend(part)
        except socket.timeout:
            print("[body] timeout expected=%d received=%d" % (n, len(buf)))
            return bytes(buf), "incomplete"
        except (OSError, ValueError) as e:
            print("[body] read error type=%s expected=%d received=%d"
                  % (type(e).__name__, n, len(buf)))
            return bytes(buf), "incomplete"
        return bytes(buf), "ok"

    def _read_chunked(self):
        buf = bytearray()
        try:
            while True:
                line = self.rfile.readline(1024)
                if not line:
                    print("[body] chunked eof before size, received=%d" % len(buf))
                    return bytes(buf), "incomplete"
                size_field = line.split(b";", 1)[0].strip()
                try:
                    size = int(size_field, 16)
                except ValueError:
                    print("[body] chunked bad size line=%r" % (line[:32],))
                    return bytes(buf), "bad"
                if size == 0:
                    while True:
                        trailer = self.rfile.readline(8192)
                        if trailer in (b"\r\n", b"\n", b""):
                            break
                    return bytes(buf), "ok"
                if len(buf) + size > MAX_BODY:
                    print("[body] chunked too large size=%d max=%d" % (size, MAX_BODY))
                    return bytes(buf), "big"
                part, status = self._read_exact(size)
                buf.extend(part)
                if status != "ok":
                    return bytes(buf), status
                sep = self.rfile.read(2)
                if sep not in (b"\r\n", b"\n"):
                    print("[body] chunked missing crlf got=%r" % (sep[:4],))
                    return bytes(buf), "bad"
        except socket.timeout:
            print("[body] chunked timeout received=%d" % len(buf))
            return bytes(buf), "incomplete"
        except (OSError, ValueError) as e:
            print("[body] chunked read error type=%s received=%d"
                  % (type(e).__name__, len(buf)))
            return bytes(buf), "incomplete"

    def _body(self):
        # Transfer-Encoding: يجب أن تكون الكلمة الأخيرة chunked فقط.
        te_vals = self.headers.get_all("Transfer-Encoding") or []
        tokens = [t.strip().lower() for v in te_vals
                  for t in str(v).split(",") if t.strip()]
        chunked = bool(tokens) and tokens[-1] == "chunked"
        if tokens and not chunked:
            print("[body] bad transfer-encoding=%r" % (",".join(te_vals)[:48],))
            return BADLEN
        # Content-Length: ارفض القيم المتعارضة (سطر مكرر أو قائمة "a, b").
        cl_vals = self.headers.get_all("Content-Length") or []
        nums = []
        for v in cl_vals:
            for part in str(v).split(","):
                part = part.strip()
                if not part:
                    continue
                try:
                    nums.append(int(part))
                except ValueError:
                    print("[body] bad content-length=%r" % (",".join(cl_vals)[:48],))
                    return BADLEN
        if len(set(nums)) > 1:
            print("[body] conflicting content-length=%r" % (",".join(cl_vals)[:48],))
            return BADLEN
        if nums and chunked:
            # منع تهريب الطلبات (request smuggling): لا تفسيران للطول.
            print("[body] content-length with transfer-encoding=%r"
                  % (",".join(cl_vals)[:48],))
            return BADLEN
        expected = nums[0] if nums else 0
        if expected < 0:
            print("[body] negative content-length=%d" % expected)
            return BADLEN
        if expected > MAX_BODY:
            print("[body] too large declared=%d max=%d" % (expected, MAX_BODY))
            return BIG
        old_to = None
        try:
            old_to = self.connection.gettimeout()
            self.connection.settimeout(BODY_TIMEOUT)
        except Exception:
            old_to = None
        try:
            if chunked:
                raw, status = self._read_chunked()
            else:
                raw, status = self._read_exact(expected)
        finally:
            try:
                self.connection.settimeout(old_to)
            except Exception:
                pass
        if status == "big":
            return BIG
        if status == "incomplete":
            return INCOMPLETE
        if status != "ok":
            return BADLEN
        if not raw:
            return {}
        try:
            return json.loads(raw)
        except Exception as e:
            pos = getattr(e, "pos", None)
            print("[body] json error type=%s pos=%s bytes=%d"
                  % (type(e).__name__, pos, len(raw)))
            return None

    def _authed(self):
        if not API_KEY:
            return True
        h = (self.headers.get("Authorization") or "").strip()
        k = (self.headers.get("x-api-key") or "").strip()
        return h == "Bearer " + API_KEY or h == API_KEY or k == API_KEY

    def _start_stream(self, ctype):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-cache, no-transform")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Connection", "close")
        self.end_headers()

    def _chunk(self, b):
        if isinstance(b, str):
            b = b.encode()
        try:
            self.wfile.write(b"%X\r\n" % len(b) + b + b"\r\n")
            self.wfile.flush()
            return True
        except Exception:
            return False

    def _end_stream(self):
        try:
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except Exception:
            pass

    # ── المسارات ──
    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "authorization, content-type, x-api-key")
        self.send_header("Access-Control-Max-Age", "86400")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        p = self.path.split("?")[0]
        if p in ("/", "/index.html"):
            self._send(200, "text/html; charset=utf-8", HTML)
        elif p == "/api/ip":
            self._send(200, JSON_T, json.dumps({"ip": STATE["ip"]}))
        elif p == "/healthz":
            self._send(200, JSON_T, json.dumps({
                "ok": True, "drain": STATE["drain"], "warp": STATE["ip"], "v6": bool(NET),
                "busy": MAX_CONCURRENT - SEM._value, "rotating": STATE["rotating"],
                "routes": _routes()}))
        elif p == "/metrics":
            if not self._authed():
                self._send(401, JSON_T, _oai_err("invalid api key", "auth_error"))
                return
            with LOCK:
                s = dict(STATS)
            s["avg_ms"] = round(1000.0 * s.pop("t_sum") / max(1, s["ok"]))
            s["inflight"] = MAX_CONCURRENT - SEM._value
            s["limit"] = MAX_CONCURRENT
            s["drain"] = STATE["drain"]
            s["routes"] = _routes()
            self._send(200, JSON_T, json.dumps(s))
        elif p == "/v1/models":
            if not self._authed():
                self._send(401, JSON_T, _oai_err("invalid api key", "auth_error"))
                return
            data = [{"id": m, "object": "model", "created": 0, "owned_by": "venice"} for m in MODELS]
            self._send(200, JSON_T, json.dumps({"object": "list", "data": data}))
        elif p.startswith("/v1/models/") and len(p) > len("/v1/models/"):
            if not self._authed():
                self._send(401, JSON_T, _oai_err("invalid api key", "auth_error"))
                return
            mid = urllib.parse.unquote(p[len("/v1/models/"):])
            if mid in MODELS:
                self._send(200, JSON_T, json.dumps(
                    {"id": mid, "object": "model", "created": 0, "owned_by": "venice"}))
            else:
                self._send(404, JSON_T, _oai_err("model not found", "not_found"))
        elif p == "/favicon.ico":
            self._send(204, "image/x-icon", b"")
        else:
            self._send(404, JSON_T, _oai_err("not found", "not_found"))

    def do_POST(self):
        p = self.path.split("?")[0]

        if p in ("/admin/drain", "/admin/undrain", "/admin/stop"):
            if not self._authed():
                self._send(401, JSON_T, _oai_err("invalid api key", "auth_error"))
                return
            if p == "/admin/stop":
                self._send(200, JSON_T, json.dumps({"ok": True, "stopping": True}))
                threading.Thread(target=lambda: subprocess.run(
                    ["systemctl", "stop", "chat", "--no-block"]), daemon=True).start()
                return
            STATE["drain"] = p == "/admin/drain"
            print("[admin] drain=%s" % STATE["drain"])
            self._send(200, JSON_T, json.dumps({"ok": True, "drain": STATE["drain"]}))
            return

        if p not in ("/api/chat", "/v1/chat/completions"):
            self._send(404, JSON_T, _oai_err("not found", "not_found"))
            return
        if p.startswith("/v1/") and not self._authed():
            self._send(401, JSON_T, _oai_err("invalid api key", "auth_error"))
            return

        if STATE["drain"]:
            self.send_response(503)
            self.send_header("Retry-After", "30")
            self.send_header("Content-Type", JSON_T)
            b = _oai_err("draining, retry later", "overloaded").encode()
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(b)
            return

        body = self._body()
        if body is BIG:
            self._send(413, JSON_T, _oai_err("body too large"))
            return
        if body is INCOMPLETE:
            self._send(400, JSON_T, _oai_err("incomplete request body"))
            return
        if body is BADLEN:
            self._send(400, JSON_T, _oai_err("invalid request body"))
            return
        if not isinstance(body, dict):
            self._send(400, JSON_T, _oai_err("bad json"))
            return

        msgs = body.get("messages") or []
        if not isinstance(msgs, list) or not msgs:
            self._send(400, JSON_T, _oai_err("no messages"))
            return

        t0 = time.time()
        if not SEM.acquire(timeout=QUEUE_WAIT):
            STATS["busy"] += 1
            self.send_response(503)
            self.send_header("Retry-After", "5")
            self.send_header("Content-Type", JSON_T)
            b = _oai_err("busy, retry later", "overloaded").encode()
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(b)
            return
        with LOCK:
            STATS["total"] += 1
            STATS["in"] += 1
            STATS["maxin"] = max(STATS["maxin"], STATS["in"])
        try:
            with LOCK:
                STATE["n"] += 1
            if p == "/api/chat":
                self._ui_chat(msgs)
            else:
                self._v1(body)
            STATS["ok"] += 1
            STATS["t_sum"] += time.time() - t0
            if time.time() - t0 > 45:
                STATS["slow"] += 1
                print("[slow] %.0fs %s" % (time.time() - t0, p))
        except Exception as e:
            STATS["err"] += 1
            print("[post] %s" % e)
        finally:
            with LOCK:
                STATS["in"] -= 1
            SEM.release()

    # ── الواجهة الداخلية ──
    def _ui_chat(self, msgs):
        items = to_items(msgs)
        # حقن برومبت النظام في بداية كل طلب
        items.insert(0, _sys_item())
        payload = {"input": {"messages": items}}
        if _has_image(msgs):
            payload["model"] = VISION_MODEL
        self._start_stream("application/x-ndjson; charset=utf-8")

        def cb(kind, data):
            if kind in ("reasoning", "text"):
                self._chunk(json.dumps({"t": "r" if kind == "reasoning" else "x",
                                        "d": data}, ensure_ascii=False) + "\n")

        ok = stream_upstream(payload, cb)
        if not ok:
            self._chunk(json.dumps({"t": "err", "d": "تعذر الاتصال. جرّب مرة ثانية."},
                                   ensure_ascii=False) + "\n")
        self._end_stream()

    # ── Tool Calling Emulation: XML <tool_call> protocol ──
    def _v1_analyzer(self, body, model, cid, created, stream, tools, choice):
        """مسار مستقل: النموذج الأساسي يُنتج نصاً، والمحلّل يقرر الأدوات.

        المحادثة الأساسية لا تُرسل أدواتها إلى upstream في هذا الوضع.  بعد
        اكتمال النص يُشغَّل محلّل مستقل (نموذج جديد، محادثة جديدة) ويعيد
        tool_calls منظمة متوافقة مع OpenAI بعد التحقق من الأسماء والمخطط.
        """
        payload = build_payload(body)
        prompt_chars = len(json.dumps(payload, ensure_ascii=False))
        t_start = time.time()

        def chunk(delta, fin=None):
            return {"id": cid, "object": "chat.completion.chunk", "created": created,
                    "model": model,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": fin}]}

        def sse(obj):
            self._chunk("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n")

        if TOOL_DEBUG:
            print("[analyzer] start model=%s stream=%s tools=%d choice=%r"
                  % (model[:40], stream, len(tools), choice))
            for t in tools:
                if str(t.get("name") or "").lower() in ("write", "edit"):
                    print("[tools] %s_schema=%s"
                          % (t.get("name"),
                             json.dumps(t.get("parameters") or {})[:500]))

        def make_prog():
            analyzer = parallel_tool_analyzer.ToolAnalyzer(
                model=model, request_id=cid, call_fn=analyzer_upstream,
                timeout=AI_TOOL_ANALYZER_TIMEOUT, debug=AI_TOOL_ANALYZER_DEBUG)
            return parallel_tool_analyzer.ProgressiveAnalyzer(
                analyzer, analyzer_pool(), tools, choice,
                batch_size=AI_TOOL_ANALYZER_BATCH,
                timeout=AI_TOOL_ANALYZER_TIMEOUT,
                max_attempts=AI_TOOL_ANALYZER_ATTEMPTS,
                debug=AI_TOOL_ANALYZER_DEBUG)

        def run_attempt(payload, prog, stream_reason):
            local_text, local_reason = [], []

            def on(kind, data):
                if kind == "text":
                    local_text.append(data)
                    prog.feed(data)
                elif kind == "reasoning":
                    # Suppress internal reasoning in analyzer mode: it often
                    # contains confusing native tool-attempt noise.
                    pass

            ok = stream_upstream(payload, on)
            return ok, "".join(local_text), local_reason

        if stream:
            self._start_stream("text/event-stream; charset=utf-8")
            sse(chunk({"role": "assistant", "content": ""}))

        prog = make_prog()
        full_text, reason = "", []
        main_ms = 0
        try:
            ok, full_text, reason = run_attempt(payload, prog, True)
            main_ms = int((time.time() - t_start) * 1000)
            if not ok and not full_text:
                prog.close()
                if stream:
                    sse(chunk({"content": "تعذر الاتصال بمزوّد الخدمة، جرّب مرة أخرى."}))
                    fin = chunk({}, "stop")
                    fin["usage"] = _usage(prompt_chars, 0)
                    sse(fin)
                    self._chunk("data: [DONE]\n\n")
                    self._end_stream()
                else:
                    self._send(502, JSON_T, _oai_err("upstream unavailable",
                                                     "upstream_error"))
                return

            # Fast-path: a complete explicit ```tool block is already a
            # structured call.  Parse/validate it locally instead of risking a
            # slow analyzer timeout on a very large payload (e.g. a big file
            # write).  The analyzer remains the fallback for prose.
            fast_calls, _fast_rejected = \
                parallel_tool_analyzer.extract_explicit_calls(full_text, tools)
            synthesized = False
            if fast_calls:
                if TOOL_DEBUG:
                    print("[analyzer] fast_path calls=%d text_len=%d"
                          % (len(fast_calls), len(full_text)))
                result = parallel_tool_analyzer.AnalyzerResult(
                    ok=True, decision="TOOL_CALL", tool_calls=fast_calls,
                    reason="explicit tool block", latency_ms=0)
                prog.close()
            else:
                # Bridge: "build me an app/UI/file" + a fenced code block in the
                # answer means the user wanted a file, even if the model only
                # printed the code.  Convert it to a validated write call.
                user_text = parallel_tool_analyzer.last_user_text(
                    body.get("messages"))
                synth_calls, _synth_rejected = \
                    parallel_tool_analyzer.synthesize_write_calls(
                        user_text, full_text, tools)
                if synth_calls:
                    if TOOL_DEBUG:
                        print("[analyzer] synth_write calls=%d text_len=%d"
                              % (len(synth_calls), len(full_text)))
                    result = parallel_tool_analyzer.AnalyzerResult(
                        ok=True, decision="TOOL_CALL", tool_calls=synth_calls,
                        reason="code artifact", latency_ms=0)
                    synthesized = True
                    prog.close()
                elif len(full_text) > AI_TOOL_ANALYZER_MAX_TEXT:
                    if TOOL_DEBUG:
                        print("[analyzer] skip_large text_len=%d max=%d"
                              % (len(full_text), AI_TOOL_ANALYZER_MAX_TEXT))
                    result = parallel_tool_analyzer.AnalyzerResult(
                        ok=False, decision="AMBIGUOUS", error="text_too_large")
                    prog.close()
                else:
                    result = prog.finalize(full_text)
                    prog.close()
        except Exception as exc:  # never break the request because of the analyzer
            prog.close()
            print("[analyzer] fatal type=%s request_id=%s"
                  % (type(exc).__name__, cid))
            result = parallel_tool_analyzer.AnalyzerResult(
                ok=False, decision="AMBIGUOUS", error=type(exc).__name__)

        prior = _prior_tool_signatures(body)

        def collect(res):
            out, seen = [], set()
            if res.ok and res.decision == "TOOL_CALL":
                for c in res.tool_calls:
                    sig = parallel_tool_analyzer.call_signature(c["name"],
                                                                c["arguments"])
                    if sig in seen or sig in prior:
                        continue
                    seen.add(sig)
                    out.append({"id": "call_" + uuid.uuid4().hex[:24],
                                "type": "function",
                                "function": {"name": c["name"],
                                             "arguments": c["arguments"]}})
            return out

        calls = collect(result)

        # Drop scratch/probe files the model creates on its own.
        if calls:
            user_text = parallel_tool_analyzer.last_user_text(body.get("messages"))
            kept = []
            dropped = 0
            for c in calls:
                f = c.get("function") or {}
                if str(f.get("name") or "").lower() in _WRITE_NAMES:
                    try:
                        args = json.loads(f.get("arguments") or "{}")
                    except Exception:
                        args = {}
                    if _is_scratch_path(args.get("path"), user_text):
                        dropped += 1
                        continue
                kept.append(c)
            if dropped:
                calls = kept
                if TOOL_DEBUG:
                    print("[analyzer] drop_scratch n=%d" % dropped)

        # One strict re-prompt when the user explicitly asked for a tool action
        # but the main model produced prose.  The retry is used only if the
        # independent analyzer then returns a validated call; otherwise the
        # original safe answer is kept.
        if not calls and _analyzer_retry_worthy(body, tools):
            body2 = dict(body)
            body2["messages"] = list(body.get("messages") or []) + [
                {"role": "user", "content": ANALYZER_NUDGE}]
            payload2 = build_payload(body2)
            prog2 = make_prog()
            try:
                ok2, text2, reason2 = run_attempt(payload2, prog2, False)
                if ok2 and text2:
                    result2 = prog2.finalize(text2)
                    calls2 = collect(result2)
                    if calls2:
                        full_text, reason, result, calls = text2, reason2, result2, calls2
            except Exception as exc:
                print("[analyzer] retry error type=%s request_id=%s"
                      % (type(exc).__name__, cid))
            finally:
                prog2.close()

        template_path = ""
        keep_note = False
        if _chat_ui_request(body):
            has_api = False
            for c in calls:
                f = c.get("function") or {}
                if str(f.get("name") or "").lower() in _WRITE_NAMES:
                    try:
                        args = json.loads(f.get("arguments") or "{}")
                    except Exception:
                        args = {}
                    low = str(args.get("content") or "").lower()
                    if ("fetch(" in low or "authorization" in low
                            or "xmlhttprequest" in low):
                        has_api = True
            history_api = _has_api_history(body)
            if history_api:
                # Never let a later static write overwrite the working UI.
                filtered = []
                dropped = 0
                for c in calls:
                    f = c.get("function") or {}
                    if str(f.get("name") or "").lower() in _WRITE_ONLY_NAMES:
                        try:
                            args = json.loads(f.get("arguments") or "{}")
                        except Exception:
                            args = {}
                        p = str(args.get("path") or "")
                        low = str(args.get("content") or "").lower()
                        if (p.lower().endswith((".html", ".htm")) and
                                "fetch(" not in low and
                                "authorization" not in low and
                                "xmlhttprequest" not in low):
                            dropped += 1
                            continue
                    filtered.append(c)
                if dropped:
                    calls = filtered
                    keep_note = True
                    if TOOL_DEBUG:
                        print("[analyzer] drop_static_overwrite n=%d" % dropped)
            elif not has_api:
                fb, fb_path = _fallback_chat_ui(
                    body, tools, model, self.headers.get("Host"))
                if fb:
                    calls = [{"id": "call_" + uuid.uuid4().hex[:24],
                              "type": "function",
                              "function": {"name": c["name"],
                                           "arguments": c["arguments"]}}
                             for c in fb]
                    template_path = fb_path
                    if TOOL_DEBUG:
                        print("[analyzer] template_ui path=%s" % fb_path)
                elif TOOL_DEBUG:
                    print("[analyzer] template_missing calls=%d" % len(calls))

        if TOOL_DEBUG:
            print("[analyzer] done request_id=%s ok=%s decision=%s valid=%d "
                  "emitted=%d ms=%d%s"
                  % (cid, result.ok, result.decision, len(result.tool_calls),
                     len(calls), result.latency_ms,
                     (" error=%s" % result.error) if result.error else ""))
            print("[timing] request_id=%s main_ms=%d analyzer_ms=%d "
                  "total_ms=%d text_len=%d"
                  % (cid, main_ms, result.latency_ms,
                     int((time.time() - t_start) * 1000), len(full_text)))

        if calls:
            content = parallel_tool_analyzer.strip_tool_markup(full_text)
            wrote = any(
                str(((c.get("function") or {}).get("name") or "")).lower()
                in ("write", "edit", "write_file", "create_file", "file_write",
                    "save_file", "apply_patch")
                for c in calls)
            if synthesized or wrote:
                content = parallel_tool_analyzer.strip_code_blocks(content)
            if synthesized or _bad_tool_text(content) \
                    or (wrote and len(content) > 4000):
                content = ""
            content = (content or "").strip()
        else:
            content = parallel_tool_analyzer.strip_tool_markup(full_text)
            if _bad_tool_text(content):
                content = "تم تنفيذ المطلوب. إن ظهرت مشكلة، أرسل التفاصيل."
            elif not content.strip() and full_text.strip():
                content = "لم أتمكن من تنفيذ الأداة. أعد المحاولة أو وضّح المطلوب."

        if template_path:
            content = ("تم إنشاء واجهة دردشة عملية في `%s`. افتحها وأدخل "
                       "مفتاح API من الإعدادات." % template_path)
        elif keep_note:
            content = "الواجهة الجاهزة محفوظة في `index.html`؛ لم أستبدلها."

        if _bad_tool_text(content):
            cleaned = _clean_bad_tool_text(content)
            if cleaned:
                content = cleaned
            elif calls:
                content = "تم تنفيذ المطلوب. إن ظهرت مشكلة، أرسل التفاصيل."
            else:
                content = "لم تكتمل العملية. أعد المحاولة أو وضّح المطلوب."

        if stream:
            if calls:
                if content:
                    sse(chunk({"content": content}))
                for i, c in enumerate(calls):
                    sse(chunk({"tool_calls": [
                        {"index": i, "id": c["id"], "type": "function",
                         "function": {"name": c["function"]["name"], "arguments": ""}}]}))
                    args = c["function"]["arguments"]
                    if args:
                        sse(chunk({"tool_calls": [
                            {"index": i, "function": {"arguments": args}}]}))
                fin = chunk({}, "tool_calls")
            else:
                if content:
                    sse(chunk({"content": content}))
                fin = chunk({}, "stop")
            fin["usage"] = _usage(prompt_chars, len(full_text))
            sse(fin)
            self._chunk("data: [DONE]\n\n")
            self._end_stream()
            return

        message = {"role": "assistant",
                   "content": content if content else (None if calls else "")}
        if reason:
            message["reasoning_content"] = "".join(reason)
            message["reasoning"] = "".join(reason)
        if calls:
            message["tool_calls"] = calls
        out = {"id": cid, "object": "chat.completion", "created": created,
               "model": model,
               "choices": [{"index": 0, "message": message,
                            "finish_reason": "tool_calls" if calls else "stop"}],
               "usage": _usage(prompt_chars, len(full_text))}
        self._send(200, JSON_T, json.dumps(out, ensure_ascii=False))

    # ── OpenAI ──
    def _v1(self, body):
        body = dict(body) if isinstance(body, dict) else {}
        body.pop("tools", None)
        body.pop("tool_choice", None)
        body.pop("parallel_tool_calls", None)
        model = str(body.get("model") or MODELS[0])
        cid = "chatcmpl-" + uuid.uuid4().hex[:24]
        created = int(time.time())
        stream = bool(body.get("stream"))
        _tools = to_tools(body.get("tools"))
        _choice = to_tool_choice(body.get("tool_choice"))
        _has_img = _has_image(body.get("messages") or [])
        if AI_TOOL_ANALYZER and _tools and _choice != "none" and not _has_img:
            return self._v1_analyzer(body, model, cid, created, stream,
                                     _tools, _choice)
        if TOOL_DEBUG:
            msgs = body.get("messages") or []
            roles = ",".join(str(m.get("role")) if isinstance(m, dict) else "?"
                             for m in msgs)
            print("[req] model=%s stream=%s msgs=%d tools=%d choice=%r roles=%s"
                  % (model[:40], stream, len(msgs), len(to_tools(body.get("tools"))),
                     body.get("tool_choice"), roles[:400]))
        payload = build_payload(body)
        if TOOL_DEBUG:
            pmsgs = (payload.get("input") or {}).get("messages") or []
            last = pmsgs[-1] if pmsgs else {}
            ltext = ""
            for c in (last.get("content") or []):
                if isinstance(c, dict) and c.get("type") == "input_text":
                    ltext = str(c.get("text") or "")
            print("[payload] msgs=%d last_role=%s last_is_tools_prompt=%s"
                  % (len(pmsgs), last.get("role"), ltext.startswith("# الأدوات")))
        choice = to_tool_choice(body.get("tool_choice"))
        if (EMULATE_TOOLS and to_tools(body.get("tools"))
                and choice in (None, "auto") and _fresh_turn(body)):
            choice = "required"
        parser = ToolParser() if (EMULATE_TOOLS and to_tools(body.get("tools"))
                                  and choice != "none") else None
        prompt_chars = len(json.dumps(payload, ensure_ascii=False))
        state: dict = {"native": False}
        offered = [t["name"] for t in to_tools(body.get("tools"))]
        if offered:
            state["offered"] = offered
        if parser:
            if TOOL_DEBUG:
                print("[tools] offered(%d)=%s" % (len(offered), ",".join(offered)[:600]))

        text, reason, order = [], [], []
        calls: dict = {}
        emap: dict = {}
        finish = "stop"
        # Only hold/retry when the client explicitly requires a tool.
        # `auto` must remain OpenAI-compatible: a plain answer is valid.
        forced = bool(parser) and (choice in ("required", "force") or isinstance(choice, dict))
        hold = [forced]

        def chunk(delta, fin=None):
            return {"id": cid, "object": "chat.completion.chunk", "created": created,
                    "model": model,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": fin}]}

        def sse(obj):
            self._chunk("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n")

        def emit_text(s):
            if not s:
                return
            s = DS_TOKEN.sub("", s)
            if not s:
                return
            text.append(s)
            if stream and not hold[0]:
                sse(chunk({"content": s}))

        def emit_tool(name, args, tid=None):
            nonlocal finish
            # In emulation mode, serialize tool execution. Some clients execute
            # multiple tool_calls from one assistant message concurrently; that
            # can race dependent operations such as write -> read.
            if parser is not None and order:
                if TOOL_DEBUG:
                    print("[tools] BLOCK_PARALLEL name=%r first_call=%s"
                          % (str(name)[:100], calls[order[0]]["name"][:100]))
                return None
            if "offered" in state:
                off = state["offered"]
                original = name
                name = normalize_tool_name(name, off)
                if not name:
                    print("[tools] REJECT name=%r offered=%s" % (original[:100], ",".join(off)[:400]))
                    emit_text("تم رفض استدعاء أداة غير معروضة (%s). الأدوات المتاحة: %s" %
                              (original[:80], ", ".join(off)))
                    return None
                if name != original and TOOL_DEBUG:
                    print("[tools] NORMALIZE %r -> %r" % (original[:100], name))
                if TOOL_DEBUG:
                    print("[tools] EMIT %r %s" % (name, (args or "")[:70]))
            finish = "tool_calls"
            i = len(order)
            order.append(i)
            tid = tid or "call_" + uuid.uuid4().hex[:24]
            calls[i] = {"id": tid, "name": name, "args": [args] if args else []}
            if stream:
                sse(chunk({"tool_calls": [{"index": i, "id": tid, "type": "function",
                                           "function": {"name": name, "arguments": ""}}]}))
                if args:
                    sse(chunk({"tool_calls": [{"index": i,
                                               "function": {"arguments": args}}]}))
            return i

        def drain(events):
            for ev in events:
                if ev[0] == "text":
                    emit_text(ev[1])
                else:
                    emit_tool(ev[1], ev[2])

        def on(kind: str, data: Any) -> None:
            nonlocal finish
            if TOOL_DEBUG:
                print("[ev] %s %r" % (kind, (data if isinstance(data, str) else str(data))[:70]))
            if kind == "text":
                if parser and not state["native"]:
                    drain(parser.push(data))
                else:
                    emit_text(data)
            elif kind == "reasoning":
                reason.append(data)
                if stream:
                    sse(chunk({"reasoning_content": data, "reasoning": data}))
            elif kind == "tool_start":
                d = data if isinstance(data, dict) else {}
                if parser and not state["native"]:
                    state["native"] = True
                    drain(parser.flush())
                emap[d.get("index")] = emit_tool(d.get("name") or "", "", d.get("id"))
            elif kind == "tool_args":
                d = data if isinstance(data, dict) else {}
                i = emap.get(d.get("index"))
                c = calls.get(i)
                if c is None:
                    return
                c["args"].append(d.get("delta") or "")
                if stream:
                    sse(chunk({"tool_calls": [{"index": i,
                                               "function": {"arguments": d.get("delta") or ""}}]}))

        def tail():
            if parser and not state["native"]:
                drain(parser.flush())

        def retry_payload():
            body2 = dict(body)
            body2["messages"] = list(body.get("messages") or []) + [
                {"role": "user", "content": NUDGE}]
            return build_payload(body2)

        def retry():
            hold[0] = False
            text.clear()
            reason.clear()
            order.clear()
            calls.clear()
            emap.clear()
            if parser:
                parser.buf = ""
                parser.end = None
                parser.name = None
                parser.mode = "json"
            return stream_upstream(retry_payload(), on)

        if stream:
            self._start_stream("text/event-stream; charset=utf-8")
            sse(chunk({"role": "assistant", "content": ""}))
            ok = stream_upstream(payload, on)
            tail()
            if hold[0] and order:
                hold[0] = False
                for s in text:
                    sse(chunk({"content": s}))
            elif hold[0] and ok and not order:
                ok = retry()
                tail()
            if not ok and not text and not order:
                emit_text("تعذر الاتصال بمزوّد الخدمة، جرّب مرة أخرى.")
            usage = _usage(prompt_chars, sum(len(x) for x in text))
            fin = chunk({}, finish)
            fin["usage"] = usage
            sse(fin)
            self._chunk("data: [DONE]\n\n")
            self._end_stream()
            return

        ok = stream_upstream(payload, on)
        tail()
        if hold[0] and ok and not order:
            ok = retry()
            tail()
        if not ok and not text and not order:
            self._send(502, JSON_T, _oai_err("upstream unavailable", "upstream_error"))
            return

        tcalls = []
        for i in order:
            c = calls[i]
            tcalls.append({"id": c["id"], "type": "function",
                           "function": {"name": c["name"], "arguments": "".join(c["args"]) or "{}"}})
        message = {"role": "assistant",
                   "content": "".join(text) if text else (None if tcalls else "")}
        if reason:
            message["reasoning_content"] = "".join(reason)
            message["reasoning"] = "".join(reason)
        if tcalls:
            message["tool_calls"] = tcalls
        out = {"id": cid, "object": "chat.completion", "created": created, "model": model,
               "choices": [{"index": 0, "message": message, "finish_reason": finish}],
               "usage": _usage(prompt_chars, sum(len(x) for x in text))}
        self._send(200, JSON_T, json.dumps(out, ensure_ascii=False))


def main():
    warp_setup()
    if not API_KEY:
        print("[!] API_KEY غير مضبوط — /v1 مفتوح للجميع")
    print("[i] النقل=%s · v6=%s · warp=%s" % ("curl" if CURL else "urllib", bool(NET), STATE["ip"]))
    print("http://localhost:%d" % PORT)
    class Srv(ThreadingHTTPServer):
        daemon_threads = True

        def handle_error(self, request, client_address):
            et = sys.exc_info()[0]
            if et in (BrokenPipeError, ConnectionResetError, TimeoutError, socket.timeout):
                return
            super().handle_error(request, client_address)

    srv = Srv((HOST, PORT), H)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
