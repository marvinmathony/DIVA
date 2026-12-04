"""Download the public raw data into data/raw/ and verify every file against the md5 checksum of the copy the paper was computed from.

Usage: python data/download.py
"""
import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diva.paths import RAW

__all__ = ["DEZFOULI_ZIP", "OSF", "MD5", "md5", "download"]

DEZFOULI_ZIP = "https://journals.plos.org/ploscompbiol/article/file?type=supplementary&id=10.1371/journal.pcbi.1006903.s031"
OSF = {"final2armedBanditSession1.csv":      "379pj", "final2armedBanditSession2.csv":      "ax6cn",   # Witte, Thalmann & Schulz, osf.io/ra7su
       "finalRestlessSession1.csv":          "827jp", "finalRestlessSession2.csv":          "hbwcv",
       "finalHorizonSession1.csv":           "raszt", "finalHorizonSession2.csv":           "ys4tm",
       "finalQuestionnaireDataSession1.csv": "wb9sn", "finalQuestionnaireDataSession2.csv": "pw7jt",
       "wm-performance.csv":                 "pkdnm"}
MD5 = {"for_plos.csv":                       "46f4c512c8cebf9ac46a70cf99b59987",
       "final2armedBanditSession1.csv":      "e94016d09ccb0d844c02b67b04673d76", "final2armedBanditSession2.csv":      "4890c883a1178e1203da4d3bb676489a",
       "finalRestlessSession1.csv":          "c6ba373d1a4f1ecd8db6fa1b6de8576d", "finalRestlessSession2.csv":          "b6f6d306e2ae4a86578d9f0992ec6546",
       "finalHorizonSession1.csv":           "71664827c90eee37f07906ed708d8067", "finalHorizonSession2.csv":           "ebbb668575fcdecac20fa6786799e00a",
       "finalQuestionnaireDataSession1.csv": "3733b4969f930d2482be84a4d2ce654b", "finalQuestionnaireDataSession2.csv": "bab84fd0cee13dcadea3a034cca7a279",
       "wm-performance.csv":                 "89cb545093a7c9f3f89ba6d97fbde562",
       "CFA_compound_questionnaire_factors_s1.csv": "20ea736b168515b2fa2c368ef5ad5a18"}   # provided by the original authors, not on OSF; see data/README.md

def md5(path): return hashlib.md5(Path(path).read_bytes()).hexdigest()
def _get(url): return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "diva-download"}), timeout=300).read()

def download(out=RAW):
    """Fetch missing files into `out` and return {file name: True if its md5 matches}."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    if not (out / "for_plos.csv").exists(): (out / "for_plos.csv").write_bytes(zipfile.ZipFile(io.BytesIO(_get(DEZFOULI_ZIP))).read("for_plos.csv"))
    for name, guid in OSF.items():
        if not (out / name).exists(): (out / name).write_bytes(_get(f"https://osf.io/download/{guid}/"))
    return {name: (out / name).exists() and md5(out / name) == h for name, h in MD5.items()}

if __name__ == "__main__":
    ok = download()
    for name, good in ok.items(): print(f"{'ok     ' if good else 'MISSING' if not (RAW / name).exists() else 'BAD MD5'}  {name}")
    sys.exit(0 if all(v for k, v in ok.items() if k in OSF or k == "for_plos.csv") else 1)
