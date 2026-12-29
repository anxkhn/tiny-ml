import csv
import hashlib
import io
import tarfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlretrieve

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"
CACHE = DATA / "code_security"
GUARD = DATA / "prompt_guard"
LANGS = ["python", "c", "rust", "javascript", "sql", "html", "bash", "go"]
SOURCES = [
    ("django/django", "5.1", "py"),
    ("git/git", "v2.46.0", "c"),
    ("rust-lang/rust-clippy", "rust-1.81.0", "rs"),
    ("jquery/jquery", "3.7.1", "js html"),
    ("postgres/postgres", "REL_16_4", "sql c"),
    ("jsdom/jsdom", "v24.1.0", "html js"),
    ("golang/go", "go1.23.0", "go"),
    ("twbs/bootstrap", "v4.6.2", "html js"),
    ("Bash-it/bash-it", "v3.0.0", "bash sh"),
    ("bats-core/bats-core", "v1.11.0", "bash sh"),
    ("BurntSushi/ripgrep", "14.1.0", "rs"),
]


def fetch(path, url):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        tmp = path.with_suffix(".part")
        urlretrieve(url, tmp)
        tmp.replace(path)
    return path


def archive(source):
    repo, tag, _ = source
    return fetch(
        CACHE / (repo.split("/")[1] + "-" + tag + ".tgz"),
        f"https://codeload.github.com/{repo}/tar.gz/refs/tags/{tag}",
    )


def bucket(key):
    return int(hashlib.sha256(key.encode()).hexdigest(), 16) % 5


def code(test=False):
    seen, rows = set(), []
    extensions = dict(
        zip(
            ["py", "c", "rs", "js", "sql", "html", "bash", "sh", "go"],
            LANGS[:-1] + ["bash", "go"],
        )
    )
    for source in SOURCES:
        with tarfile.open(archive(source)) as tar:
            for member in tar:
                ext = member.name.split(".")[-1]
                if (
                    ext not in source[2].split()
                    or not member.isfile()
                    or not 600 <= member.size <= 500000
                ):
                    continue
                text = tar.extractfile(member).read(4096).decode(errors="ignore")
                if max(map(len, text.splitlines()), default=0) > 800 or "\0" in text:
                    continue
                key = "".join(text.split())
                if key in seen:
                    continue
                seen.add(key)
                if (bucket(member.name) == 0) == test:
                    rows.append((text, extensions[ext], member.name))
    return rows


def urls(test=False):
    import tldextract

    extract = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)
    path = fetch(
        CACHE / "urls.zip",
        "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip",
    )
    rows, seen = [], set()
    with zipfile.ZipFile(path) as z:
        reader = csv.reader(
            io.TextIOWrapper(z.open(z.namelist()[0]), encoding="utf-8-sig")
        )
        assert next(reader)[1] == "URL"
        for row in reader:
            raw = row[1].strip()
            try:
                u = urlsplit(raw)
                host = (u.hostname or "").rstrip(".").encode("idna").decode().lower()
                port = u.port
            except ValueError:
                continue
            if not host or u.scheme not in ("http", "https"):
                continue
            if port == (443 if u.scheme == "https" else 80):
                port = None
            key = (u.scheme, host, port, u.path or "/", u.query)
            if key in seen:
                continue
            seen.add(key)
            domain = extract(host).top_domain_under_public_suffix or ".".join(
                host.split(".")[-2:]
            )
            if (bucket(domain) == 0) == test:
                rows.append((raw, 1 - int(row[-1]), domain))
    return rows


def prompts(test=False):
    import pyarrow.parquet as pq

    seen = set()
    for split in ["train", "test"][: 1 + test]:
        url = "https://huggingface.co/datasets/xTRam1/safe-guard-prompt-injection/resolve/a3a877d608f37b7d20d9945671902df895ecdb46/data/"
        path = fetch(
            GUARD / (split + ".parquet"), url + split + "-00000-of-00001.parquet"
        )
        rows = []
        for r in pq.read_table(path).to_pylist():
            key = " ".join(r["text"].casefold().split())
            if key and key not in seen:
                rows.append((r["text"], r["label"], key))
                seen.add(key)
    return rows


if __name__ == "__main__":
    with ThreadPoolExecutor(5) as pool:
        for result in pool.map(archive, SOURCES):
            print(result)
