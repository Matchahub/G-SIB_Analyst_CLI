"""Interactive pipeline orchestrator for the transcript analysis."""

import logging
import warnings
from pathlib import Path

# Suppress noisy warnings so console output stays readable.
warnings.filterwarnings(
    "ignore",
    message=".*_register_pytree_node.*",
    category=FutureWarning,
)
warnings.filterwarnings(
    "ignore",
    message=".*resume_download.*",
    category=FutureWarning,
)

# Importing all modules
from io_utils import download_pdf, extract_text
from preprocess_utils import (
    apply_custom_drop,
    split_sentences,
    remove_boilerplate_sentences,
    build_utterances,
)
from sentiment_utils import run_finbert
from topic_utils import build_topics
from keyword_utils import find_keyword_hits, group_hits_by_keyword
from output_utils import write_outputs, write_text_output
from cli_utils import print_sentiment_summary
from ai_utils import ollama_generate, parse_keyword_suggestions

# Below functions define the interactive choices for user when CLI tool is ran
def prompt_bool(label, default=False):
    # Prompt the user for a yes/no choice with a default.
    suffix = "Y/n" if default else "y/N"
    response = input(f"{label} ({suffix}): ").strip().lower()
    if not response:
        return default
    return response in {"y", "yes"}

def prompt_int(label, default):
    # Prompt for an integer value with a default.
    response = input(f"{label} [{default}]: ").strip()
    if not response:
        return default
    return int(response)

def prompt_text(label, default=""):
    # Prompt for a free-text value with a default.
    response = input(f"{label} [{default}]: ").strip()
    return response or default



def main():
    # Collect interactive inputs from the user.
    url = input("Paste PDF URL: ").strip()
    if not url:
        raise ValueError("URL is required.")

    outputs = "outputs"
    raw_dir = "data/raw"
    ollama_model = "qwen2.5:3b-instruct" #

    min_length = prompt_int("Min sentence length", 40)
    topics = prompt_int("Number of topics", 5)
    drop = prompt_text("Drop phrases (pipe-separated)", "")
    sentiment_summary = prompt_bool("Print sentiment summary?", True)
    keywords = prompt_text("Keywords (comma-separated, optional)", "")
    suggest_keywords = prompt_bool("Suggest keywords with Ollama?", False)
    memo = prompt_bool("Generate analyst memo? (requires keywords)", False)

    # Configure logging to show stage-by-stage progress.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    # Stage 1: Download the raw PDF.
    logging.info("Stage 1: Downloading PDF from %s", url)
    pdf_path = download_pdf(url, raw_dir)
    logging.info("Saved raw PDF to %s", pdf_path)

    # Stage 2: Extract text from the PDF.
    logging.info("Stage 2: Extracting text from PDF")
    text = extract_text(pdf_path)
    logging.info("Extracted %s characters", len(text))

    # Stage 3: Clean the raw text and split into sentences.
    logging.info("Stage 3: Cleaning text")
    extra_drop = [p.strip().lower() for p in drop.split("|") if p.strip()]
    if extra_drop:
        logging.info("Applying custom drop phrases: %s", ", ".join(extra_drop))
    text = apply_custom_drop(text, extra_drop=extra_drop)
    sentences = split_sentences(text)
    sentences = remove_boilerplate_sentences(sentences)
    logging.info("Split into %s sentences", len(sentences))

    # Stage 4: Build the canonical utterances dataset.
    logging.info("Stage 4: Building utterances dataset")
    df = build_utterances(sentences, min_length=min_length)

    # Stage 5 (optional): Ask Ollama to suggest keywords.
    if suggest_keywords:
        logging.info("Stage 5: Suggesting keywords via Ollama (%s)", ollama_model)
        sample_text = "\n".join(df["text_clean"].head(200).tolist())
        prompt_template = Path("prompts/keyword_suggestion.txt").read_text()
        prompt = prompt_template.format(transcript_sample=sample_text)
        raw = ollama_generate(prompt, model=ollama_model)
        suggested = parse_keyword_suggestions(raw)
        write_text_output("\n".join(suggested), outputs, "suggested_keywords.txt")
        logging.info("Suggested %s keywords → outputs/suggested_keywords.txt", len(suggested))

    # Stage 6: Run FinBERT sentiment on each utterance.
    logging.info("Stage 6: Running FinBERT sentiment")
    df = run_finbert(df)

    # Stage 7: Cluster utterances into topics.
    logging.info("Stage 7: Topic clustering (k=%s)", topics)
    df, topics_df = build_topics(df, n_topics=topics)

    # Stage 8: Write core output files.
    logging.info("Stage 8: Writing core outputs")
    write_outputs(df, topics_df, outputs)

    # Optional console summaries.
    if sentiment_summary:
        print_sentiment_summary(df)
        
    # Stage 9 (optional): Keyword search + report generation.
    if keywords:
        keyword_list = [k.strip() for k in keywords.split(",") if k.strip()]
        if keyword_list:
            logging.info("Stage 9: Keyword search (%s)", ", ".join(keyword_list))
            hits_df = find_keyword_hits(df, keyword_list)
            hits_path = Path(outputs) / "keyword_hits.csv"
            hits_df.to_csv(hits_path, index=False)
            print("\nKeyword hits written to", hits_path)
            logging.info("Keyword hits: %s rows", len(hits_df))

            # Stage 10 (optional): Generate analyst report from keyword hits.
            if memo and not hits_df.empty:
                logging.info("Stage 10: Generating analyst report via Ollama (%s)", ollama_model)
                grouped = group_hits_by_keyword(hits_df)
                memo_template = Path("prompts/analyst_memo.txt").read_text()
                memo_prompt = memo_template.format(keyword_hits=grouped)
                memo = ollama_generate(memo_prompt, model=ollama_model)
                write_text_output(memo, outputs, "analyst_report.md")
                logging.info("Wrote analyst_report.md")

    logging.info("Outputs have been created in the 'outputs/' directory")


if __name__ == "__main__":
    main()