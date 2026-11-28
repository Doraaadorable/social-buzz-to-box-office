"""Stream the Reddit-Movie-large (v1) CSVs and build two tidy tables.

turns.parquet     one row per unique Reddit post/comment (turn)
mentions.parquet  one row per (turn, movie) mention, with the sentence(s)
                  around the mention for films in our target set
"""
import csv, json, re, sys, ast
import pandas as pd

csv.field_size_limit(sys.maxsize)
RAW = "data/raw"
OUT = "data/processed"
TT = re.compile(r"tt\d{7,8}")
SENT_SPLIT = re.compile(r"(?<=[.!?\n])\s+")

target = set(pd.read_csv(f"{OUT}/target_films.csv").imdb_id)


def fix(s):
    """Undo the latin-1/utf-8 mojibake found in the dump (e.g. 'â\x80\x99')."""
    try:
        return s.encode("latin-1").decode("utf-8")
    except Exception:
        return s


def parse_text(cell):
    try:
        v = ast.literal_eval(cell)
        return v[1] if isinstance(v, list) and len(v) > 1 else str(v)
    except Exception:
        return cell


seen = set()
turns, mentions = [], []
for split in ["train", "valid", "test"]:
    with open(f"{RAW}/reddit_{split}.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            tid = row["turn_id"]
            if tid in seen:
                continue
            seen.add(tid)
            text = fix(parse_text(row["processed"]))
            ids = TT.findall(text)
            ts = int(float(row["utc_time"]))
            up = float(row["upvotes"]) if row["upvotes"] else None
            root = row["conv_id"].split("_")[0] + "_" + row["conv_id"].split("_")[1]
            turns.append((tid, root, row["user_id"], ts, up, row["is_seeker"] == "True", len(set(ids)), len(text)))
            if not ids:
                continue
            sents = SENT_SPLIT.split(text)
            for mid in set(ids):
                ctx = None
                if mid in target:
                    hit = [s for s in sents if mid in s]
                    # neutralise every movie id so the sentiment scorer only sees opinion words
                    ctx = " ".join(hit)[:600]
                    ctx = TT.sub("MOVIE", ctx).strip()
                mentions.append((tid, root, row["user_id"], ts, up, row["is_seeker"] == "True", mid, ctx))
    print(split, "turns so far:", len(turns), "mentions:", len(mentions), flush=True)

tdf = pd.DataFrame(turns, columns=["turn_id", "thread_id", "user_id", "utc", "upvotes", "is_seeker", "n_movies", "n_chars"])
mdf = pd.DataFrame(mentions, columns=["turn_id", "thread_id", "user_id", "utc", "upvotes", "is_seeker", "imdb_id", "context"])
for d in (tdf, mdf):
    d["date"] = pd.to_datetime(d.utc, unit="s")
tdf.to_parquet(f"{OUT}/reddit_turns.parquet", index=False)
mdf.to_parquet(f"{OUT}/reddit_mentions.parquet", index=False)
print(tdf.shape, mdf.shape, tdf.date.min(), tdf.date.max())
