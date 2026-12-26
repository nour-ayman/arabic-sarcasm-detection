"""
Phase 2 - Role 1: improved Arabic tweet cleaning for MARBERTv2.
Each version is a separate function so they can be compared fairly.
"""
import re
import unicodedata

from src.preprocessing import DIACRITICS, EMOJI, TATWEEL, clean_tweet

# el link byo'af awel ma yewsal le harf araby, aashan el kalam ely laze' fi el link mayd3sh
URL_V2 = re.compile(r"(?:https?|www\.)[^\s\u0600-\u06FF]*")
# el username fi twitter english bas, fa benwa2af abl el araby
MENTION_V2 = re.compile(r"@[A-Za-z0-9_]+")
# kelmet RT lewahdaha bas, mesh el RT ely gowa kelma zay SMART
RETWEET = re.compile(r"(?<![A-Za-z])RT(?![A-Za-z])")
# rumooz makhfeya w lon el bashra fi el emojis, malhash lazma
INVISIBLE = re.compile("[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufe0f\U0001F3FB-\U0001F3FF]")
# el tekrar ma3ada el arkam, aashan 1000 matb2ash 100
REPEAT_V2 = re.compile(r"([^\d\s])\1{2,}")
# ay haga mesh araby aw english aw rakam aw 3alama mohema aw emoji
UNWANTED = re.compile("[^\u0600-\u06FFA-Za-z0-9\\s!.,:()%\U0001F300-\U0001FAFF\u2600-\u27BF]")
NOT_LETTERS = re.compile(r"[^\u0621-\u064A\s]")


# function betwahd ashkal el horof (أ إ آ -> ا) zay phase 1
def normalize_letters(text: str) -> str:
    text = re.sub("[إأآ]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه")
    return text.replace("ؤ", "و").replace("ئ", "ي")


# function el tandeef el asaseya, w normalize bet2ol hanwahd el horof wala la
def _clean(text: str, normalize: bool) -> str:
    # NFKC bethawel el horof el araby el ghareba (ﺍﻟﻨﻮﻡ) le horof 3adeya (النوم)
    text = unicodedata.normalize("NFKC", str(text)).strip().strip('"')
    text = INVISIBLE.sub("", text)
    text = URL_V2.sub(" URL ", text)
    text = MENTION_V2.sub(" USER ", text)
    text = RETWEET.sub(" ", text)
    # benshel el # w el _ w benseb el kalam nafso
    text = text.replace("#", " ").replace("_", " ")
    text = TATWEEL.sub("", DIACRITICS.sub("", text))
    text = text.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩?", "0123456789؟"))
    if normalize:
        text = normalize_letters(text)
    text = REPEAT_V2.sub(r"\1\1", text)
    text = UNWANTED.sub(" ", text)
    # masafa hawalen kol emoji aashan el tokenizer ye'raha lewahdaha
    text = EMOJI.sub(lambda m: f" {m.group(0)} ", text)
    return re.sub(r"\s+", " ", text).strip()


# v1: nafs cleaning phase 1 men gheir ay taghyeer (lel mokarna)
def clean_v1(text: str) -> str:
    return clean_tweet(text)


# v2: benseb el ! w el arkam w el englizi w URL/USER, w benwahd el horof zay phase 1
def clean_v2(text: str) -> str:
    return _clean(text, normalize=True)


# v3: zay v2 bel zabt, bas benseb el horof zay ma el nas katbaha (أ ة ى)
def clean_v3(text: str) -> str:
    return _clean(text, normalize=False)


CLEANERS = {"clean_v1": clean_v1, "clean_v2": clean_v2, "clean_v3": clean_v3}


# function betseb el horof el araby bas, aashan nel2ot el tweets el metkrra hata lw el link mokhtalef
def dedup_key(text: str) -> str:
    text = clean_v2(text).replace("URL", " ").replace("USER", " ")
    return re.sub(r"\s+", " ", NOT_LETTERS.sub(" ", text)).strip()
