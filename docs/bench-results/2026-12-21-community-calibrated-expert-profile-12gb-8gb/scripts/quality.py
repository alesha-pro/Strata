"""Engine-neutral quality check: code tasks run against unit tests, plus reasoning/fact questions with known answers.
Thinking off, temperature 0. Usage: python3 -I quality.py <port> <label>"""
import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

PORT, LABEL = int(sys.argv[1]), sys.argv[2]

CODE_TASKS = [
    ("lru", "Write a Python class LRUCache(capacity) with get(key) returning -1 if missing and put(key, value). "
            "O(1) operations.",
     "c=LRUCache(2);c.put(1,1);c.put(2,2);assert c.get(1)==1;c.put(3,3);assert c.get(2)==-1;c.put(4,4);"
     "assert c.get(1)==-1;assert c.get(3)==3;assert c.get(4)==4"),
    ("intervals", "Write a Python function merge(intervals) that merges overlapping [start, end] intervals and "
                  "returns them sorted.",
     "assert merge([[1,3],[2,6],[8,10],[15,18]])==[[1,6],[8,10],[15,18]];assert merge([[1,4],[4,5]])==[[1,5]];"
     "assert merge([])==[];assert merge([[5,7],[1,2]])==[[1,2],[5,7]]"),
    ("roman", "Write a Python function to_roman(n) converting an integer 1..3999 to a Roman numeral string.",
     "assert to_roman(1994)=='MCMXCIV';assert to_roman(3999)=='MMMCMXCIX';assert to_roman(4)=='IV';"
     "assert to_roman(58)=='LVIII'"),
    ("dijkstra", "Write a Python function shortest(graph, src) where graph is a dict node -> list of (neighbor, "
                 "weight); return a dict of shortest distances from src to every reachable node (Dijkstra).",
     "g={'a':[('b',1),('c',4)],'b':[('c',2),('d',5)],'c':[('d',1)],'d':[]};"
     "assert shortest(g,'a')=={'a':0,'b':1,'c':3,'d':4};assert shortest({'x':[]},'x')=={'x':0}"),
    ("parens", "Write a Python function gen_parens(n) returning a sorted list of all valid combinations of n "
               "pairs of parentheses.",
     "assert gen_parens(3)==['((()))','(()())','(())()','()(())','()()()'];assert gen_parens(1)==['()'];"
     "assert len(gen_parens(5))==42"),
]
QA_TASKS = [
    ("A shop sells pens at 3 for $4. How many dollars do 27 pens cost? Answer with just the number.", r"\b36\b"),
    ("A train leaves at 09:40 and arrives at 13:15. How many minutes is the trip? Answer with just the number.",
     r"\b215\b"),
    ("What is 17 * 23 + 144 / 12? Answer with just the number.", r"\b403\b"),
    ("If all bloops are razzies and no razzies are lazzies, can a bloop be a lazzie? Answer yes or no first.",
     r"^\W*no\b"),
    ("What is the chemical symbol for tungsten? Answer with just the symbol.", r"\bW\b"),
    ("Who wrote the novel 'One Hundred Years of Solitude'? Answer with just the name.", r"M[aá]rquez"),
    ("What is the capital of Australia? Answer with just the city.", r"Canberra"),
    ("How many prime numbers are there below 30? Answer with just the number.", r"\b10\b"),
    ("I have 3 apples, eat one, then buy two dozen more and give away half of all I have. How many apples do I "
     "have? Answer with just the number.", r"\b13\b"),
    ("In what year did the Berlin Wall fall? Answer with just the year.", r"\b1989\b"),
]


def ask(prompt, max_tokens):
    body = {"model": "x", "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0, "stream": False, "reasoning_effort": "off",
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as resp:
        msg = json.load(resp)["choices"][0]["message"]
    return (msg.get("content") or "").strip()


def run_code(answer, test):
    blocks = re.findall(r"```(?:python)?\n(.*?)```", answer, re.S)
    code = "\n\n".join(blocks) if blocks else answer
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code + "\n\n" + test + "\n")
    try:
        res = subprocess.run([sys.executable, "-I", f.name], capture_output=True, text=True, timeout=20)
    except subprocess.TimeoutExpired:
        return False, "timeout"
    return res.returncode == 0, res.stderr.strip().splitlines()[-1:] if res.returncode else ""


def main():
    start, code_ok, qa_ok = time.time(), 0, 0
    for name, prompt, test in CODE_TASKS:
        ok, err = run_code(ask(prompt + " Reply with only the code in one python block.", 900), test)
        code_ok += ok
        print(f"[{LABEL}] code {name}: {'PASS' if ok else 'FAIL ' + str(err)}")
    for prompt, pattern in QA_TASKS:
        ans = ask(prompt, 60)
        ok = re.search(pattern, ans, re.I) is not None
        qa_ok += ok
        print(f"[{LABEL}] qa {'PASS' if ok else 'FAIL'}: {prompt[:45]}... -> {ans[:60]!r}")
    print(f"[{LABEL}] SCORE code {code_ok}/{len(CODE_TASKS)}, qa {qa_ok}/{len(QA_TASKS)} ({time.time() - start:.0f} s)")


if __name__ == "__main__":
    main()
