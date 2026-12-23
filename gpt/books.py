"""Build business.txt from classic business and success books whose copyright has expired.

    python books.py
    python gpt.py --ckpt business.pt train --data business.txt --steps 4000
"""
import re
import time
import urllib.request
from pathlib import Path

BOOKS = {  # Project Gutenberg id: book
    8581: "P. T. Barnum, The Art of Money Getting",
    59844: "W. D. Wattles, The Science of Getting Rich",
    4507: "James Allen, As a Man Thinketh",
    368: "Russell H. Conwell, Acres of Diamonds",
    43855: "Benjamin Franklin, The Way to Wealth",
    148: "Benjamin Franklin, Autobiography",
    17976: "Andrew Carnegie, Autobiography",
    935: "Samuel Smiles, Self Help",
    21291: "Orison Swett Marden, Pushing to the Front",
    20513: "Orison Swett Marden, How to Succeed",
    21622: "Orison Swett Marden, Architects of Fate",
}


def clean(raw):
    text = raw.replace("\r\n", "\n")
    text = re.split(r"\*\*\* ?START OF.*?\*\*\*", text)[1]
    text = re.split(r"\*\*\* ?END OF|\n\s*End of (?:the |this )?Project Gutenberg", text)[0]
    index = text.rfind("\nINDEX\n")
    if index > 0.8 * len(text):  # an index is page numbers, not writing
        text = text[:index]
    text = re.sub(r"\[(Illustration|Footnote|Transcriber)[^\]]*\]", "", text)
    text = text.translate(str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "_": None}))
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ?(?<!\n)\n(?!\n) ?", " ", text)  # undo the fixed-width line breaks inside paragraphs
    return re.sub(r"\n\s*\n", "\n\n", text).strip()


if __name__ == "__main__":
    train, held_out = [], []
    for number, name in BOOKS.items():
        url = f"https://www.gutenberg.org/cache/epub/{number}/pg{number}.txt"
        text = clean(urllib.request.urlopen(url, timeout=60).read().decode("utf-8-sig"))
        # gpt.py holds out the last 10% of the file, so put the end of every book there.
        cut = int(0.9 * len(text))
        train.append(text[:cut])
        held_out.append(text[cut:])
        print(f"{len(text):>9,} characters  {name}")
        time.sleep(1)  # be polite to a free library
    Path(__file__).with_name("business.txt").write_text("\n\n".join(train + held_out), encoding="utf-8")
