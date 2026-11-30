"""Fetch UniqueShip 'Split - 12 Classes, 5 Hours Each' (Zenodo 24511980, CC BY 4.0). Public data only, no key.
Resumable (HTTP Range), md5 checked against the Zenodo files API, sha256 recorded. stdlib only (python 3.9 ok)."""
import hashlib, json, os, sys, urllib.request
REC = "24511980"
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA, exist_ok=True)
meta = json.load(urllib.request.urlopen(f"https://zenodo.org/api/records/{REC}", timeout=60))
out = {"record": REC, "version": meta["metadata"].get("version"), "license": meta["metadata"]["license"]["id"], "files": []}
for f in meta["files"]:
    key, size = f["key"], f["size"]
    want_md5 = f["checksum"].split(":")[1]
    path = os.path.join(DATA, key)
    have = os.path.getsize(path) if os.path.exists(path) else 0
    while have < size:
        req = urllib.request.Request(f["links"]["self"], headers={"Range": f"bytes={have}-"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(path, "ab") as w:
                while True:
                    b = r.read(1 << 20)
                    if not b: break
                    w.write(b); have += len(b)
        except Exception as e:
            print("retry", key, have, e, flush=True)
            have = os.path.getsize(path)
    md5, sha = hashlib.md5(), hashlib.sha256()
    with open(path, "rb") as r:
        for b in iter(lambda: r.read(1 << 22), b""):
            md5.update(b); sha.update(b)
    ok = md5.hexdigest() == want_md5
    out["files"].append({"key": key, "size": size, "md5": want_md5, "md5_ok": ok, "sha256": sha.hexdigest()})
    print(key, size, "md5_ok" if ok else "MD5_MISMATCH", sha.hexdigest(), flush=True)
    if not ok: sys.exit(2)
json.dump(out, open(os.path.join(os.path.dirname(DATA), "out", "fetch_manifest.json"), "w"), indent=1)
print("DONE")
