"""Извлечение предложенной покупателем цены. См. команды в README.md."""

import argparse
import csv
import io
import json
import math
import os
import re
import zipfile
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "2"
import numpy as np


THRESHOLD = {"Goods": 0.47, "Realty": 0.34, "Services": 0.32, "Transport": 0.32}
NONE = "NONE"


def read_split(source, split):
    filename = split + ".csv"
    if source.is_dir():
        with (source / filename).open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
    else:
        with zipfile.ZipFile(source) as archive, archive.open(filename) as raw:
            with io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
    for row in rows:
        row["messages"] = json.loads(row.pop("payload"))
    return rows


# Все границы считаются в символах исходного сообщения.
SPACE = r"[ \t\u00a0\u202f]*"
NUMBER = r"\d+(?:(?:[.,]\d+)|(?:[ \u00a0\u202f]\d{3}(?!\d)))*"
WORDS = (
    r"од(?:ин|ну|на)|дв[ае]|три|четыре|пять|шесть|семь|восемь|девять|десять|"
    r"(?:один|две|три|четыр|пят|шест|сем|восем|девят)надцать|двадцать|тридцать|сорок|"
    r"(?:пять|шесть|семь|восемь)десят|девяносто|сто|двести|триста|четыреста|"
    r"(?:пять|шесть|семь|восемь|девять)сот|полтор[аы]|тысяч[аиу]?|миллион(?:а|ов)?|"
    r"полмиллиона|сотк[ау]|тыщ[ау]|пятихат\w*|полтинник|десятку|лям(?:а|ов)?"
)
UNIT = (
    r"(?:тысяч(?:ами|и|а|у)?|тыс(?:яч)?|тыщ[аи]?|т[.]?" + SPACE
    + r"(?:руб(?:лей|ля)?|р\b|₽)|тр\b|т\b|[kк]{1,2}\b|млрд|млн|миллион(?:ов|а)?|"
    r"мил(?:лион)?|мл|лям(?:а|ов)?|лимон(?:а|ов)?|м\b|штук)"
)
CURRENCY = r"(?:₽|[$€]|руб(?:лей|ля|ль|ли)?|рубл(?:ей|я|ь|и)|р\b|доллар(?:ов|а)?|евро|дирхам)"
SUFFIX = rf"(?:{SPACE}{UNIT}(?![а-яa-z]))?(?:{SPACE}{CURRENCY}(?![а-яa-z]))?"
PRICE = re.compile(
    rf"(?<!\d){NUMBER}{SUFFIX}|(?<!\w)(?:{WORDS})(?:(?: +)(?:{WORDS}))*(?!\w){SUFFIX}", re.I
)
MASK = re.compile(r"<[^>]*>|\\u[0-9a-fA-F]{4}")


def candidates(text):
    masked = MASK.sub(lambda match: " " * len(match[0]), text)
    for match in PRICE.finditer(masked):
        start, end = match.span()
        if text[start:end] != masked[start:end]:
            continue
        fragment = text[start:end]
        if text[end:end + 1] == "." and re.search(r"(?:тыс|млн|мил)$", fragment, re.I):
            extra = re.match(r"\.\s*(?:руб(?:лей|ля)?|р\b|₽)", text[end:], re.I)
            if extra:
                end += extra.end()
        if text[end:end + 1] == "." and re.search(r"(?:т\.\s?р|р\.\s?т)$", text[start:end], re.I):
            end += 1
        yield start, end
        if re.search(r"(?:млн|мил|миллион[а-я]*|лям|м)$", text[start:end], re.I):
            extra = re.match(r"[ .]+\d{1,3}(?!\d)" + SUFFIX, text[end:], re.I)
            if extra:
                yield start, end + extra.end()


def tokens(text):
    text = MASK.sub(" ", text.lower().replace("ё", "е"))
    words = re.findall(r"[а-яa-z]+|\d+|[?!%₽:+-]", text)
    return ["#" if word.isdigit() else word[:5] for word in words]


def examples(row):
    messages = row["messages"]
    context = [tokens(m["text"]) for m in messages]
    spans = [
        (i, start, end) for i, m in enumerate(messages) if not m["side"]
        for start, end in candidates(m["text"])
    ]
    for j, (i, start, end) in enumerate(spans):
        text = messages[i]["text"]
        fragment = text[start:end]
        left, right = tokens(text[:start]), tokens(text[end:])
        features = set()

        def add(key, *values):
            features.add(key + "=" + "_".join(map(str, values)))

        def bag(key, words, pairs=False):
            for word in words:
                add(key, word)
            if pairs:
                for first, second in zip(words, words[1:]):
                    add(key, first, second)

        vertical = row["vertical"]
        normalized = fragment.lower().replace("ё", "е")
        digits = re.sub(r"\D", "", fragment)
        length = len(digits)
        zeros = length - len(digits.rstrip("0"))
        add("vert", vertical)
        add("format", re.sub(r"\d+", "N", normalized))
        properties = {
            "length": length, "zeros": min(zeros, 4), "round": length - zeros,
            "money": bool(re.search("[₽р$€тмкk]", normalized)), "word": not digits,
            "first": i == 0, "last": i == len(messages) - 1, "single": len(spans) == 1,
            "only": not (left or right), "others": min(4, len(spans) - 1),
            "before": min(len(left), 5), "after": min(len(right), 5),
            "lastprice": j == len(spans) - 1, "firstprice": j == 0,
            "msgnums": min(5, sum(k == i for k, _, _ in spans)),
            "msglen": min(7, int(math.log2(len(text) + 1))),
            "year": length == 4 and "1900" <= digits <= "2035", "lenzero": f"{length}/{zeros}",
        }
        for key, value in properties.items():
            add(key, value)
            add(key + "V", value, vertical)
        if digits:
            add("val", digits)
            add("valV", digits, vertical)
        add("ending", normalized[-1])
        add("prefix", text[max(0, start - 1):start])
        add("suffix", text[end:end + 1])
        for key, nearby in [("l", left[-5:][::-1]), ("r", right[:5])]:
            for offset, word in enumerate(nearby):
                add(key + str(offset), word)
            add(key + "2", *nearby[:2])
            bag(key + "near", nearby, True)
        add("across", *left[-1:], *right[:1])
        bag("msg", left + ["@"] + right, True)
        bag("pr", context[i - 1][:70] if i else [], True)
        bag("nx", context[i + 1][:70] if i + 1 < len(messages) else [], True)
        for side in (True, False):
            words = [word for k, m in enumerate(messages) if k != i and m["side"] == side for word in context[k]]
            bag("sell" if side else "buy", words)
        yield fragment, features


class SparseFeatures:
    """По одному списку индексов активных признаков на каждый фрагмент."""

    def __init__(self, indices, offsets, width):
        self.indices = np.asarray(indices, dtype=np.int32)
        self.starts = np.asarray(offsets[:-1], dtype=np.intp)
        self.owners = np.repeat(np.arange(len(self.starts), dtype=np.int32), np.diff(offsets))
        self.width = width

    def dot(self, weights):
        return np.add.reduceat(weights[self.indices], self.starts)

    def transpose_dot(self, values):
        return np.bincount(self.indices, weights=values[self.owners], minlength=self.width)


def encode(rows, vocabulary=None):
    fit = vocabulary is None
    if fit:
        vocabulary = {}
    indices, offsets, fragments = [], [0], []
    for row_index, row in enumerate(rows):
        for fragment, features in examples(row):
            for feature in sorted(features):
                if fit:
                    indices.append(vocabulary.setdefault(feature, len(vocabulary)))
                elif feature in vocabulary:
                    indices.append(vocabulary[feature])
            if len(indices) != offsets[-1]:
                offsets.append(len(indices))
                fragments.append((row_index, fragment))
    return SparseFeatures(indices, offsets, len(vocabulary)), fragments, vocabulary


def sigmoid(values):
    return 1 / (1 + np.exp(-np.clip(values, -40, 40)))


def train(rows):
    matrix, fragments, vocabulary = encode(rows)
    labels = np.array([s == rows[i]["target"] for i, s in fragments], dtype=np.float32)
    if not len(labels):
        raise ValueError("В обучающих данных нет фрагментов-кандидатов")
    # L2-регуляризация и нелинейный метод сопряжённых градиентов с подбором шага.
    def loss(scores, weights):
        return np.logaddexp(0, scores * (1 - 2 * labels)).sum() + (weights @ weights) * 1.25

    scale = 1 / np.sqrt(2 + np.bincount(matrix.indices, minlength=matrix.width))
    weights = np.zeros(matrix.width)
    scores = np.zeros(len(labels))
    previous = None
    for _ in range(90):
        probability = sigmoid(scores)
        gradient = (matrix.transpose_dot(probability - labels) + 2.5 * weights) * scale
        if previous is None:
            direction = -gradient
        else:
            beta = max(0, (gradient @ (gradient - previous)) / (previous @ previous + 1e-20))
            direction = -gradient + beta * direction
        if direction @ gradient >= 0:
            direction = -gradient
        delta = direction * scale
        change = matrix.dot(delta)
        curvature = np.sum(probability * (1 - probability) * change**2) + 2.5 * (delta @ delta)
        if curvature == 0:
            break
        step = -(direction @ gradient) / curvature
        current = loss(scores, weights)
        while step > 1e-10 and loss(scores + step * change, weights + step * delta) > current:
            step *= 0.5
        weights += step * delta
        scores += step * change
        previous = gradient
    return weights, vocabulary


def predict(rows, weights, vocabulary):
    matrix, fragments, _ = encode(rows, vocabulary)
    best = [(0.0, NONE)] * len(rows)
    if fragments:
        for (i, text), score in zip(fragments, sigmoid(matrix.dot(weights))):
            best[i] = max(best[i], (round(float(score), 4), text))
    return [s if p >= THRESHOLD[r["vertical"]] else NONE for r, (p, s) in zip(rows, best)]


def evaluate(rows, predictions):
    scores = []
    print("vertical\tP\tT\tC\tF1")
    for vertical in THRESHOLD:
        pairs = [(r["target"], s) for r, s in zip(rows, predictions) if r["vertical"] == vertical]
        p = sum(s != NONE for t, s in pairs)
        t = sum(target != NONE for target, s in pairs)
        c = sum(target == s and s != NONE for target, s in pairs)
        score = 2*c/(p+t) if p+t else 0.0
        scores.append(score)
        print(f"{vertical}\t{p}\t{t}\t{c}\t{score:.5f}")
    print(f"macro-F1\t{sum(scores)/len(scores):.5f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["validate", "predict"])
    parser.add_argument("--data", type=Path, required=True, help="ZIP или папка с CSV")
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    parser.add_argument("--reviews", type=Path, help="CSV ручных поправок для теста")
    args = parser.parse_args()
    if args.mode == "validate" and args.reviews:
        parser.error("--reviews применяется только к тесту")
    training = read_split(args.data, "train")
    val = read_split(args.data, "val")
    if args.mode == "validate":
        evaluate(val, predict(val, *train(training)))
        return
    test = read_split(args.data, "test")
    predictions = predict(test, *train(training + val))
    review = {}
    if args.reviews:
        with args.reviews.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                chat_id = row["chat_id"]
                if chat_id in review:
                    raise ValueError(f"Дубль в поправках: {chat_id}")
                review[chat_id] = row["target_price"]
    ids = {r["chat_id"] for r in test}
    if len(ids) != len(test) or "" in ids or review.keys() - ids:
        raise ValueError("Проверьте соответствие идентификаторов теста и поправок")
    result = []
    for row, prediction in zip(test, predictions):
        value = review.get(row["chat_id"], prediction)
        if not value or value != NONE and not any(
            not m["side"] and value in m["text"] for m in row["messages"]
        ):
            raise ValueError(f"Некорректный фрагмент в чате {row['chat_id']}")
        result.append((row["chat_id"], value))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows(result)
    print(f"{args.output}: {len(result)} строк, ручных поправок: {len(review)}")


if __name__ == "__main__":
    main()
