"""
Synthetic dataset generator for the PII NER assignment.

Usage examples:

python src/generate_synthetic.py --out data/synthetic_train.jsonl --per_label 200 --seed 42

The script generates simple controlled sentences where the entity position is known
so character offsets are computed exactly and validated.
"""

import argparse
import json
import random
import uuid
from datetime import datetime

FIRST_NAMES = ["john", "ramesh", "sarah", "maria", "alex", "li", "olga", "mohit"]
LAST_NAMES = ["doe", "sharma", "kumar", "singh", "garcia", "ng", "ivanova"]
CITIES = ["new york", "mumbai", "los angeles", "delhi", "london", "bengaluru"]
LOCATIONS = ["main street", "sector 17", "market road", "downtown plaza"]
EMAIL_DOMAINS = ["gmail.com", "yahoo.com", "hotmail.com", "example.com"]

LABELS = ["CREDIT_CARD", "PHONE", "EMAIL", "PERSON_NAME", "DATE", "CITY", "LOCATION"]

PREFIXES = ["i think", "please note", "hello", "my info is", "hey", "listen", "just so you know"]
SUFFIXES = ["thanks", "please update", "for reference", "thank you", "if needed"]


def gen_credit_card(spoken=False):
    # simple repeated 4-digit block
    blocks = ["4242", "1234", "1111", "9999", "0000"]
    card = " ".join(random.choice(blocks) for _ in range(4))
    if spoken:
        # simple spoken form: break digits into words (not perfect but useful)
        digit_map = {"0":"oh","1":"one","2":"two","3":"three","4":"four","5":"five","6":"six","7":"seven","8":"eight","9":"nine"}
        words = []
        for ch in card.replace(" ",""):
            words.append(digit_map.get(ch, ch))
        return " ".join(words)
    return card


def gen_phone(spoken=False):
    # generate 10 digit phone
    digits = "".join(str(random.randint(0,9)) for _ in range(10))
    if spoken:
        word_map = {"0":"oh","1":"one","2":"two","3":"three","4":"four","5":"five","6":"six","7":"seven","8":"eight","9":"nine"}
        spoken_form = " ".join(word_map[d] for d in digits)
        return spoken_form
    # variety in formatting
    fmt = random.choice(["{}-{}-{}", "({}) {}-{}", "{} {} {}", "{}{}{}"])
    return fmt.format(digits[:3], digits[3:6], digits[6:10])


def gen_email(spoken=False):
    local = random.choice(["john.doe", "ramesh", "maria_88", "alex99"])
    domain = random.choice(EMAIL_DOMAINS)
    if spoken:
        # replace @ and . with spoken tokens
        return local.replace('.', ' dot ').replace('@', ' at ') + ' at ' + domain.replace('.', ' dot ')
    return f"{local}@{domain}"


def gen_person_name(spoken=False):
    name = f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"
    if spoken:
        return name  # STT style will often keep names as words
    return name


def gen_date(spoken=False):
    # generate simple date variants
    year = random.randint(1990, 2024)
    month = random.randint(1,12)
    day = random.randint(1,28)
    if spoken:
        # spoken: "twenty third of may twenty twenty"
        return f"{day} {datetime(year, month, day).strftime('%B')} {year}"
    return f"{day:02d}/{month:02d}/{year}"


def gen_city(spoken=False):
    return random.choice(CITIES)


def gen_location(spoken=False):
    return random.choice(LOCATIONS)


GEN_FN = {
    "CREDIT_CARD": gen_credit_card,
    "PHONE": gen_phone,
    "EMAIL": gen_email,
    "PERSON_NAME": gen_person_name,
    "DATE": gen_date,
    "CITY": gen_city,
    "LOCATION": gen_location,
}


def build_sentence(entity_text, label):
    # choose whether to put the entity in various syntactic positions
    tpl = random.choice([
        "{prefix} {entity} {suffix}",
        "{prefix} {entity}",
        "{entity} {suffix}",
        "please note {entity} for reference",
        "the {label} is {entity}",
        "i believe {entity} is correct",
        "can you verify {entity} ?",
    ])
    prefix = random.choice(PREFIXES)
    suffix = random.choice(SUFFIXES)
    sentence = tpl.format(prefix=prefix, entity=entity_text, suffix=suffix, label=label.lower())
    # basic cleanup of extra spaces
    sentence = ' '.join(sentence.split())
    return sentence


def make_example(label, spoken_variant=False):
    gen = GEN_FN[label]
    ent = gen(spoken_variant)
    sent = build_sentence(ent, label)
    # compute offsets knowing we inserted entity once
    start = sent.find(ent)
    if start == -1:
        # fallback: place at end
        start = len(sent)
        sent = sent + " " + ent
    end = start + len(ent)
    assert sent[start:end] == ent, f"offset mismatch: [{sent}] [{start}:{end}] -> {sent[start:end]} vs {ent}"
    return {
        "id": f"synth_{label.lower()}_{uuid.uuid4().hex[:8]}",
        "text": sent,
        "entities": [{"start": start, "end": end, "label": label}],
    }


def generate(out_path, per_label=100, spoken_rate=0.3, seed=42):
    random.seed(seed)
    total = 0
    with open(out_path, 'w', encoding='utf-8') as f:
        for label in LABELS:
            for i in range(per_label):
                spoken = random.random() < spoken_rate
                ex = make_example(label, spoken_variant=spoken)
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
                total += 1
    print(f"Wrote {total} synthetic examples to {out_path}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='data/synthetic_train.jsonl')
    ap.add_argument('--per_label', type=int, default=200)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--spoken_rate', type=float, default=0.3,
                    help='fraction of samples that use spoken-style entity forms')
    args = ap.parse_args()
    generate(args.out, per_label=args.per_label, spoken_rate=args.spoken_rate, seed=args.seed)
