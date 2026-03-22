import argparse
import math
import os
import re

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer


DEFAULT_TRAIN_FILE = "funds.xlsx"
DEFAULT_INPUT_FILE = "funds.xlsx"
DEFAULT_OUTPUT_FILE = "funds_prototype_classified.xlsx"
TEXT_COLUMN = "Investment Strategy - English"
LABEL_COLUMN = "Extracted Objective"
MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
BATCH_SIZE = 32
MAX_LENGTH = 256
REVIEW_SIMILARITY_THRESHOLD = 0.45
REVIEW_MARGIN_THRESHOLD = 0.04


def parse_args():
    parser = argparse.ArgumentParser(
        description="Classify fund objective types using Hugging Face MPNet label prototypes."
    )
    parser.add_argument("--train-file", default=DEFAULT_TRAIN_FILE)
    parser.add_argument("--input-file", default=DEFAULT_INPUT_FILE)
    parser.add_argument("--output-file", default=DEFAULT_OUTPUT_FILE)
    parser.add_argument("--text-column", default=TEXT_COLUMN)
    parser.add_argument("--label-column", default=LABEL_COLUMN)
    return parser.parse_args()


def extract_objective(text):
    if pd.isna(text):
        return ""

    text = str(text).strip()
    if not text:
        return ""

    first_sentence = re.split(r"\.\s", text)[0]
    first_sentence = re.sub(r"(?i)^the investment seeks to ", "", first_sentence)
    first_sentence = re.sub(r"(?i)^the investment seeks ", "", first_sentence)
    first_sentence = re.split(
        r"\b(through|via|by investing|by|primarily through)\b",
        first_sentence,
    )[0]
    return first_sentence.strip()


def normalize_spaces(text):
    return " ".join(str(text).split())


def detect_signals(text):
    lowered = normalize_spaces(text).lower()
    return {
        "esg": any(
            term in lowered
            for term in [
                "esg",
                "sustainable",
                "sustainability",
                "climate",
                "responsible",
                "environmental",
                "social",
                "governance",
                "impact",
                "social justice",
                "sdg",
                "low carbon",
                "clean energy",
                "responsible index",
            ]
        ),
        "total_return": "total return" in lowered,
        "income": any(term in lowered for term in ["income", "dividend", "yield", "current income"]),
        "growth": any(
            term in lowered
            for term in [
                "capital appreciation",
                "capital growth",
                "growth of capital",
                "long-term growth",
                "long term growth",
            ]
        ),
        "preservation": any(
            term in lowered
            for term in [
                "capital preservation",
                "preservation of capital",
                "principal preservation",
                "stability of principal",
                "risk to principal",
            ]
        ),
    }


def build_model_text(text):
    full_text = normalize_spaces(text)
    objective = extract_objective(full_text)
    signals = detect_signals(full_text)

    tags = []
    if signals["esg"]:
        tags.append("esg sustainable responsible")
    if signals["total_return"]:
        tags.append("total return")
    if signals["income"]:
        tags.append("income dividend yield")
    if signals["growth"]:
        tags.append("capital growth")
    if signals["preservation"]:
        tags.append("capital preservation")

    tag_text = " | ".join(tags)
    if objective and tag_text:
        return f"{objective} | {tag_text}"
    if objective:
        return objective
    return full_text


def mean_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    masked = last_hidden_state * mask
    summed = masked.sum(dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts


def embed_texts(texts, tokenizer, model, device, label):
    embeddings = []
    total_batches = math.ceil(len(texts) / BATCH_SIZE) if texts else 0

    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start:start + BATCH_SIZE]
        batch_number = (start // BATCH_SIZE) + 1
        print(f"Embedding {label} batch {batch_number}/{total_batches}...")

        inputs = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        inputs = {key: value.to(device) for key, value in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)

        pooled = mean_pool(outputs.last_hidden_state, inputs["attention_mask"])
        normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)
        embeddings.append(normalized.cpu().numpy())

    if not embeddings:
        hidden_size = getattr(model.config, "hidden_size", 768)
        return np.empty((0, hidden_size))

    return np.vstack(embeddings)


def build_label_prototypes(train_df, label_column):
    label_names = []
    label_texts = []

    grouped = train_df.groupby(label_column, dropna=True)
    for label, group in grouped:
        label_names.append(label)
        label_texts.append(group["Model Text"].tolist())

    return label_names, label_texts


def compute_prototypes(label_names, label_texts, tokenizer, model, device):
    prototype_vectors = []

    for label, texts in zip(label_names, label_texts):
        print(f"Building prototype for: {label}")
        embeddings = embed_texts(texts, tokenizer, model, device, f"prototype:{label}")
        prototype = embeddings.mean(axis=0)
        prototype = prototype / np.linalg.norm(prototype)
        prototype_vectors.append(prototype)

    return np.vstack(prototype_vectors)


def classify_rows(input_df, prototype_names, prototype_matrix, tokenizer, model, device, label_column):
    input_embeddings = embed_texts(input_df["Model Text"].tolist(), tokenizer, model, device, "input")
    similarity_matrix = input_embeddings @ prototype_matrix.T

    top_indices = np.argmax(similarity_matrix, axis=1)
    top_scores = similarity_matrix[np.arange(len(input_df)), top_indices]

    second_scores = np.full(len(input_df), np.nan)
    second_labels = np.full(len(input_df), "", dtype=object)

    if prototype_matrix.shape[0] > 1:
        sorted_indices = np.argsort(similarity_matrix, axis=1)
        second_indices = sorted_indices[:, -2]
        second_scores = similarity_matrix[np.arange(len(input_df)), second_indices]
        second_labels = np.array([prototype_names[idx] for idx in second_indices], dtype=object)

    predicted_labels = [prototype_names[idx] for idx in top_indices]
    margins = top_scores - np.nan_to_num(second_scores, nan=0.0)
    needs_review = (top_scores < REVIEW_SIMILARITY_THRESHOLD) | (margins < REVIEW_MARGIN_THRESHOLD)

    input_df[label_column] = predicted_labels
    input_df["Prediction Similarity"] = np.round(top_scores, 4)
    input_df["Second Best Objective Type"] = second_labels
    input_df["Second Best Similarity"] = np.round(second_scores, 4)
    input_df["Needs Review"] = needs_review

    return input_df


def print_summary(df, label_column):
    summary = df[label_column].value_counts().reset_index()
    summary.columns = ["Objective Type", "Number of Funds"]
    summary["Percentage"] = (summary["Number of Funds"] / len(df) * 100).round(2)

    review_summary = df["Needs Review"].value_counts().reset_index()
    review_summary.columns = ["Needs Review", "Rows"]

    print("\nSummary Table:\n")
    print(summary.to_string(index=False))
    print("\nReview Flags:\n")
    print(review_summary.to_string(index=False))


def print_agreement_if_available(pred_df, original_label_column, label_column):
    if original_label_column not in pred_df.columns:
        return

    comparable = pred_df[original_label_column].fillna("").astype(str).str.strip() != ""
    if comparable.sum() == 0:
        return

    agreement = (
        pred_df.loc[comparable, original_label_column].astype(str).str.strip()
        == pred_df.loc[comparable, label_column].astype(str).str.strip()
    ).mean()
    print(f"\nAgreement with existing labels: {agreement:.2%}")


def remove_existing_objective_columns(df, label_column):
    columns_to_drop = []
    normalized_label = label_column.strip().lower()

    for column in df.columns:
        normalized_column = str(column).strip().lower()
        if normalized_column == normalized_label:
            continue
        if normalized_column == f"existing {normalized_label}":
            columns_to_drop.append(column)
            continue
        if "extracted" in normalized_column and "objective" in normalized_column:
            columns_to_drop.append(column)

    return df.drop(columns=columns_to_drop, errors="ignore")


def main():
    args = parse_args()

    train_df = pd.read_excel(args.train_file)
    input_df = pd.read_excel(args.input_file)

    if args.text_column not in train_df.columns:
        raise KeyError(f"Training text column not found: {args.text_column}")
    if args.text_column not in input_df.columns:
        raise KeyError(f"Input text column not found: {args.text_column}")
    if args.label_column not in train_df.columns:
        raise KeyError(f"Training label column not found: {args.label_column}")

    train_df = train_df.copy()
    input_df = input_df.copy()

    train_df[args.label_column] = train_df[args.label_column].fillna("").astype(str).str.strip()
    train_df = train_df[train_df[args.label_column] != ""].copy()
    if train_df.empty:
        raise ValueError("No labeled training rows found.")

    train_df["Model Text"] = train_df[args.text_column].fillna("").apply(build_model_text)
    input_df["Model Text"] = input_df[args.text_column].fillna("").apply(build_model_text)

    input_df = remove_existing_objective_columns(input_df, args.label_column)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(1)

    print(f"Loading Hugging Face model: {MODEL_NAME}")
    print(f"Using device: {device}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(device)
    model.eval()

    prototype_names, prototype_texts = build_label_prototypes(train_df, args.label_column)
    prototype_matrix = compute_prototypes(prototype_names, prototype_texts, tokenizer, model, device)

    input_df = classify_rows(
        input_df,
        prototype_names,
        prototype_matrix,
        tokenizer,
        model,
        device,
        args.label_column,
    )
    print_summary(input_df, args.label_column)
    output_df = input_df.drop(columns=["Model Text"], errors="ignore")
    output_df.to_excel(args.output_file, index=False)
    print(f"\nSaved output file: {args.output_file}")


if __name__ == "__main__":
    main()
