"""Generate a mock symptom -> condition dataset (synthetic, NOT medical data)."""
import argparse
import csv
import random
from pathlib import Path

# condition: (core symptoms, optional symptoms)
CONDITIONS = {
    "Common Cold": (["runny nose", "sneezing", "sore throat", "cough", "congestion"],
                    ["fatigue", "headache"]),
    "Influenza": (["fever", "body ache", "fatigue", "chills", "cough"],
                  ["headache", "sore throat", "loss of appetite"]),
    "Migraine": (["headache", "nausea", "sensitivity to light"],
                 ["blurred vision", "vomiting", "dizziness"]),
    "Food Poisoning": (["vomiting", "diarrhea", "stomach pain", "nausea"],
                       ["fever", "chills", "fatigue"]),
    "Allergic Rhinitis": (["sneezing", "itchy eyes", "runny nose"],
                          ["congestion", "cough", "watery eyes"]),
    "COVID-19": (["fever", "cough", "loss of smell", "fatigue", "shortness of breath"],
                 ["sore throat", "body ache", "headache"]),
    "Dengue": (["high fever", "severe headache", "joint pain", "rash", "pain behind eyes"],
               ["nausea", "vomiting", "fatigue"]),
    "Asthma": (["wheezing", "shortness of breath", "chest tightness"],
               ["cough", "fatigue"]),
    "Urinary Tract Infection": (["burning urination", "frequent urination", "lower abdominal pain"],
                                ["fever", "cloudy urine", "chills"]),
    "Strep Throat": (["sore throat", "fever", "swollen glands"],
                     ["headache", "nausea", "rash"]),
    "Anemia": (["fatigue", "pale skin", "dizziness"],
               ["shortness of breath", "headache", "cold hands"]),
    "Gastroenteritis": (["diarrhea", "stomach pain", "vomiting", "fever"],
                        ["nausea", "fatigue", "loss of appetite"]),
}

ALL_SYMPTOMS = sorted({s for core, opt in CONDITIONS.values() for s in core + opt})


def generate_rows(per_condition=150, seed=42, core_p=0.8, optional_p=0.3, noise_p=0.3):
    """Each row randomly drops core symptoms and adds optional/noise ones,
    so the classes overlap and accuracy is realistic (not 100%)."""
    rng = random.Random(seed)
    rows = []
    for condition, (core, optional) in CONDITIONS.items():
        for _ in range(per_condition):
            picked = [s for s in core if rng.random() < core_p]
            picked += [s for s in optional if rng.random() < optional_p]
            if rng.random() < noise_p:
                picked.append(rng.choice(ALL_SYMPTOMS))
            picked = sorted(set(picked)) or [rng.choice(core)]
            rows.append({"symptoms": ",".join(picked), "condition": condition})
    rng.shuffle(rows)
    return rows


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["symptoms", "condition"])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/symptoms.csv")
    parser.add_argument("--per-condition", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    write_csv(args.out, generate_rows(args.per_condition, args.seed))
    print(f"Wrote dataset to {args.out}")
