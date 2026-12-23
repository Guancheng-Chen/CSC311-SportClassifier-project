"""
Write fake survey data in exactly the format of the real survey, for the tests.

    python -m tests.make_fake_data              # write to the system temporary folder and print the path
    python -m tests.make_fake_data out.csv      # write to the given path

Why not test on the real data:
    - the real data is not in git, so the tests would not run on another computer
    - the tests split, train and export parameters, which must not mix with the real data/ and params/

So the fake data copies the real survey: the same 14 column names, one row per class for each id,
and the same messy spellings (ticket prices such as "$100 ", "80$", "$20-50", "Not willing", mixed
case, \\xa0, "none"). The tests therefore run the same code path as the real data; only the values
are made up.
"""
import os
import sys
import tempfile

import numpy as np
import pandas as pd

# ---- column names: exactly those of csc311_project_training_202609.csv ---------
ID = "id"
Q_EASY = ("How easy do you think it would be for someone with no prior experience "
          "to start playing this sport recreationally? Rate it on a scale from 0 to "
          "10, where 0 means extremely difficult and 10 means extremely easy.")
Q_STRATEGY = "Success in this sport depends heavily on strategy and planning."
Q_INJURY = "Players must be comfortable with a high risk of injury."
Q_BRILLIANCE = "Individual brilliance can outweigh teamwork in this sport."
Q_WHERE = "Where might you play this sport?"
Q_SEASON = ("During which seasons would you be most likely to play this sport "
            "recreationally in Toronto?")
Q_MUSIC = "What types of music do you most associate with this sport?"
Q_FOOD = ("What foods and drinks do you associate with watching this sport in the "
          "place or culture you know best?")
Q_COLOUR = "What colour do you associate with this sport?"
Q_SONG = "Which song do you associate with this sport?"
Q_FEEL = "How do you feel when you watch this sport?"
Q_PRICE = ("How much would you be willing to pay for a decent seat at a professional "
           "competition of this sport?")
LABEL = "label"

COLUMNS = [ID, Q_EASY, Q_STRATEGY, Q_INJURY, Q_BRILLIANCE, Q_WHERE, Q_SEASON,
           Q_MUSIC, Q_FOOD, Q_COLOUR, Q_SONG, Q_FEEL, Q_PRICE, LABEL]

# ---- schema used by the tests -------------------------------------------------
# the same as the schema at the top of src/features.py (decided in Data Exploration Q1(a), Q7);
# the fake data has the real column names, so the tests run the same code path as the real data.
SCHEMA = {
    "NUMERIC_COLS": [Q_EASY],
    "LIKERT_COLS": [Q_STRATEGY, Q_INJURY, Q_BRILLIANCE],
    "PRICE_COLS": [Q_PRICE],
    "CATEGORICAL_COLS": [],
    "MULTISELECT_COLS": [Q_WHERE, Q_SEASON, Q_MUSIC],
    "TEXT_COLS": [Q_FOOD, Q_COLOUR, Q_SONG, Q_FEEL],
    "TEXT_MISSING_INDICATOR_COLS": [Q_FOOD, Q_SONG],
    "LABEL_COL": LABEL,
    "ID_COL": ID,
    "CLASSES": ["Baseball", "Basketball", "Soccer"],   # the exact spelling the course requires
}

SPORTS = ["Baseball", "Basketball", "Soccer"]
BLANK_EVERY = 50          # one student in 50 leaves everything blank (3 of 290 in the real data)
LIKERT = ["Strongly disagree", "Disagree", "Neutral", "Agree", "Strongly agree"]
WHERE_OPTS = ["Indoor facility", "Outdoor public space",
              "School or university facility", "Community recreation facility",
              "Private sports facility", "At home or nearby", "Others"]
SEASON_OPTS = ["Winter", "Spring", "Summer", "Fall"]
MUSIC_OPTS = ["Pop", "Rock", "Hip-hop or rap", "Electronic or dance", "Country",
              "Latin", "Classical or jazz", "Folk or traditional", "Other",
              "No particular type"]

# a tendency per class, only so that the fake data carries some signal (values made up)
PROFILE = {
    "Baseball": dict(easy=5, likert=(3, 3, 3),
                     where=[0.2, 0.8, 0.6, 0.6, 0.5, 0.3, 0.1],
                     season=[0.05, 0.7, 0.9, 0.6],
                     music=[0.4, 0.4, 0.2, 0.1, 0.5, 0.1, 0.1, 0.1, 0.05, 0.2],
                     food=["hot dogs", "Hotdog", "peanuts", "beer", "Beer",
                           "cracker jack"],
                     colour=["Blue", "white", "Red", "navy"],
                     song=["Take Me Out to the Ball Game",
                           "Take me out to the ball game", "Centerfield", "none"],
                     feel=["Bored", "bored", "Relaxed", "Calm and relaxed"],
                     price=["50", "$50 ", "80$", "100 dollars", "$20-50",
                            "Not willing", "Thirty dollars"]),
    "Basketball": dict(easy=6, likert=(3, 2, 4),
                       where=[0.9, 0.5, 0.8, 0.7, 0.6, 0.4, 0.05],
                       season=[0.7, 0.5, 0.5, 0.5],
                       music=[0.5, 0.1, 0.8, 0.3, 0.05, 0.05, 0.05, 0.05, 0.05, 0.1],
                       food=["popcorn", "nachos", "coke", "Pizza", "soft drinks"],
                       colour=["Orange", "orange", "Red", "Black"],
                       song=["We Will Rock You", "Jump Around", "Sweet Georgia Brown",
                             "No particular song"],
                       feel=["Excited", "excited", "Hyped", "Energized and on edge"],
                       price=["200", "$200 ", "$100 - $300", "150 dollars", "5k",
                              "CAD 1000", "I would pay at most $200."]),
    "Soccer": dict(easy=7, likert=(4, 4, 2),
                   where=[0.4, 0.9, 0.8, 0.8, 0.5, 0.5, 0.1],
                   season=[0.1, 0.8, 0.9, 0.7],
                   music=[0.6, 0.3, 0.3, 0.3, 0.05, 0.6, 0.05, 0.2, 0.05, 0.1],
                   food=["beer", "chips", "Water", "* wings\n\n* beer\xa0", "empanadas"],
                   colour=["Green", "green", "White", "Blue"],
                   song=["Waka Waka", "waka waka", "Waka Waka by Shakira",
                         "Waka Waka (This Time for Africa)", "Seven Nation Army"],
                   feel=["Excited", "Nervous", "Intense, excitement", "Tense"],
                   price=["100", "$100 ", "50USD", "$2000 to $500", "=<$500", "0",
                          "Usually around 100 to 200"]),
}


def _multi(rng, opts, probs):
    picked = [o for o, p in zip(opts, probs) if rng.random() < p]
    return ",".join(picked) if picked else opts[int(np.argmax(probs))]


def _row(rng, sid, sport):
    p = PROFILE[sport]
    easy = float(np.clip(round(rng.normal(p["easy"], 2)), 0, 10))
    if rng.random() < 0.01:
        easy += 0.5                                    # the real data has answers such as 3.5 and 7.5
    lik = [LIKERT[int(np.clip(round(rng.normal(m, 1)), 1, 5)) - 1]
           for m in p["likert"]]
    row = {
        ID: sid, Q_EASY: easy,
        Q_STRATEGY: lik[0], Q_INJURY: lik[1], Q_BRILLIANCE: lik[2],
        Q_WHERE: _multi(rng, WHERE_OPTS, p["where"]),
        Q_SEASON: _multi(rng, SEASON_OPTS, p["season"]),
        Q_MUSIC: _multi(rng, MUSIC_OPTS, p["music"]),
        Q_FOOD: ", ".join(rng.choice(p["food"], size=rng.integers(1, 4),
                                     replace=False)),
        Q_COLOUR: str(rng.choice(p["colour"])),
        Q_SONG: str(rng.choice(p["song"])),
        Q_FEEL: str(rng.choice(p["feel"])),
        Q_PRICE: str(rng.choice(p["price"])),
        LABEL: sport,
    }
    # as in the real data, every column has a few blank answers
    for c in COLUMNS[1:-1]:
        if rng.random() < 0.02:
            row[c] = np.nan
    # as in the real data, some students leave all 12 questions blank: without the label their three rows are identical
    if sid % BLANK_EVERY == 0:
        for c in COLUMNS[1:-1]:
            row[c] = np.nan
    return row


def make_fake_survey(path, n_students=150, seed=0):
    """Write a fake survey to path: n_students students, one row per class each."""
    rng = np.random.default_rng(seed)
    rows = [_row(rng, sid, sport)
            for sid in range(1, n_students + 1) for sport in SPORTS]
    df = pd.DataFrame(rows, columns=COLUMNS)
    df = pd.concat([df, df.iloc[:3]], ignore_index=True)   # exact duplicate rows (must be removed in training)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    df.to_csv(path, index=False)
    return df


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else \
        os.path.join(tempfile.gettempdir(), "csc311_fake_raw.csv")
    df = make_fake_survey(out)
    print(f"wrote {out}: {df.shape}")
