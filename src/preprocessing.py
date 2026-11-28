"""
Shared Arabic text preprocessing and unified dataset preparation
for ArSarcasm-v2 (Arabic Sarcasm Detection).
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# rakm sabet aashan el ta'sema tetl3 nafs el haga kol mara, w link el dataset
SEED = 42
BASE_URL = (
    "https://raw.githubusercontent.com/"
    "iabufarha/ArSarcasm-v2/main/ArSarcasm-v2/"
)

# Regex patterns: qawa3ed benstkhdemha aashan nel'ot el tashkeel, links, mentions, w el emojis
DIACRITICS = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670]") # el tashkeel
TATWEEL = re.compile(r"\u0640")                                # el sharta ely betmat el kalam (ـــ)
URL = re.compile(r"https?://\S+|www\.\S+")                     # ay link
MENTION = re.compile(r"@\w+")                                  # ay mention (@user)
HASHTAG = re.compile(r"#(\w+)")                                # ay hashtag (#kelma)
REPEAT = re.compile(r"(.)\1{2,}")                              # el horof el metkrra (حلوووو -> حلوو)
NON_AR = re.compile(r"[^\u0600-\u06FF\s]")                     # ay haga mesh araby
EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF]")     # el emojis


# function betwahd shakl el horof el araby w teshel el tashkeel aashan el model mayetlkhbtsh
def normalize_ar(text: str) -> str:
    """Normalize common Arabic orthographic variations and remove diacritics."""
    text = DIACRITICS.sub("", text)
    text = TATWEEL.sub("", text)
    text = re.sub("[إأآا]", "ا", text)
    text = re.sub("ى", "ي", text)
    text = re.sub("ة", "ه", text)
    text = re.sub("ؤ", "و", text)
    text = re.sub("ئ", "ي", text)
    # bet-hawel el arkam el araby (٠١٢) le english (012)
    text = text.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
    return text


# function betnadaf el tweet bas betseb el emojis fi el akher aashan mohma gedan fi el sarcasm
def clean_tweet(text: str) -> str:
    """Clean Arabic tweet while preserving emojis as sarcasm cues."""
    text = str(text).strip().strip('"')
    text = URL.sub(" URL ", text)
    text = MENTION.sub(" USER ", text)
    text = HASHTAG.sub(lambda m: " " + m.group(1).replace("_", " ") + " ", text)
    text = text.replace("RT", " ")
    text = normalize_ar(text)
    text = REPEAT.sub(r"\1\1", text)
    # ben-tl3 el emojis aala ganb abl ma nemsah ay haga mesh araby, w baaden nerg3ha fi el akher
    emojis = " ".join(EMOJI.findall(text))
    text = NON_AR.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return (text + " " + emojis).strip()


# function bettal3 features edafeya men shakl el ketaba (3alamat ta3gob, estefham, emojis, tool el tweet)
def extra_features(raw: pd.Series) -> np.ndarray:
    """Extract log-scaled stylistic cues (punctuation, emojis, elongation, length)."""
    raw = raw.fillna("").astype(str)
    f = pd.DataFrame({
        "n_excl": raw.str.count("!"),
        "n_ques": raw.str.count(r"\?|؟"),
        "n_dots": raw.str.count(r"\.{2,}|…"),
        "n_emoji": raw.apply(lambda s: len(EMOJI.findall(s))),
        "n_hash": raw.str.count("#"),
        "n_ment": raw.str.count("@"),
        "has_url": raw.str.contains("http", regex=False).astype(int),
        "n_words": raw.str.split().str.len(),
        "elong": raw.apply(lambda s: len(REPEAT.findall(s))),
    })
    # log1p aashan ne'alel el far' lw fi tweet feha 20 3alamet ta3gob masalan
    return np.log1p(f.values.astype(float))


# el function el ra'eseya: bethamel el data, tenadafha, te'semha train/val, w yet3mlha save
def prepare_datasets(root_dir: Path = Path(".")) -> None:
    """Download raw data, clean tweets, create unified stratified splits, and save."""
    # ben-gahez foldrat el data/raw w data/processed lw mesh mawgoda
    raw_dir = root_dir / "data" / "raw"
    proc_dir = root_dir / "data" / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    train_raw_path = raw_dir / "training_data.csv"
    test_raw_path = raw_dir / "testing_data.csv"

    # ben-nezl el data el kham men GitHub w nesayefha fi data/raw
    print("Downloading ArSarcasm-v2 datasets...")
    train = pd.read_csv(BASE_URL + "training_data.csv")
    test = pd.read_csv(BASE_URL + "testing_data.csv")
    train.to_csv(train_raw_path, index=False)
    test.to_csv(test_raw_path, index=False)

    # ben-hawel el sarcasm men True/False le 1/0
    for df in (train, test):
        df["label"] = df["sarcasm"].astype(int)

    # ben-shel el tweets el fadya aw el metkrra men el train bas (el test mabenlmesosh)
    train = train.dropna(subset=["tweet"]).drop_duplicates(subset="tweet").reset_index(drop=True)
    train["clean"] = train["tweet"].apply(clean_tweet)
    train = train[train["clean"].str.len() > 0].reset_index(drop=True)

    # ben-nadaf el test tweet
    test["clean"] = test["tweet"].apply(clean_tweet)

    # ben-a'sem el train le 85% training w 15% validation b nafs nesbet el sarcasm (stratify)
    tr, val = train_test_split(
        train, test_size=0.15, stratify=train["label"], random_state=SEED
    )

    # ben-sayef el data el gahza fi data/processed aashan kol el models teshtghal aaleha
    tr.to_csv(proc_dir / "train_split.csv", index=False)
    val.to_csv(proc_dir / "val_split.csv", index=False)
    test.to_csv(proc_dir / "test_clean.csv", index=False)

    print(f"Saved splits -> Train: {len(tr)} | Val: {len(val)} | Test: {len(test)}")
    print(f"Sarcasm ratio -> Train: {tr['label'].mean():.3f} | Val: {val['label'].mean():.3f} | Test: {test['label'].mean():.3f}")


# lw raneit el file da directly hayshghal prepare_datasets()
if __name__ == "__main__":
    prepare_datasets()