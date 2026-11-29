"""Prepare the annotator's Chinese display text with local Argos EN→ZH inference."""

import argparse
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import pyarrow.parquet as pq

from .session import CACHE, DATASET, TRANSLATIONS, load_translations, write_json

PACKAGE = "translate-en_zh-1_9"


def translate_pending(model, descriptions, translations, output):
    # The web server only loads the resulting JSON. Translation dependencies are optional for it.
    try:
        import ctranslate2
        import sentencepiece
    except ImportError as error:
        raise SystemExit(f"请按 README 准备本地翻译依赖：{error}") from error

    with TemporaryDirectory(prefix="aprs-translation-") as directory:
        with ZipFile(model) as archive:
            for name in ("sentencepiece.model", "model/model.bin", "model/config.json",
                         "model/shared_vocabulary.json"):
                archive.extract(f"{PACKAGE}/{name}", directory)
        package = Path(directory) / PACKAGE
        tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(package / "sentencepiece.model"))
        workers = min(8, len(os.sched_getaffinity(0)))
        translator = ctranslate2.Translator(str(package / "model"), device="cpu", compute_type="int8",
                                            inter_threads=max(1, workers // 2), intra_threads=min(2, workers))
        for offset in range(0, len(descriptions), 256):
            batch = descriptions[offset:offset + 256]
            results = translator.translate_batch(tokenizer.encode(batch, out_type=str), max_batch_size=32,
                                                 beam_size=4, length_penalty=0.2, replace_unknowns=True)
            for source, result in zip(batch, results, strict=True):
                translated = tokenizer.decode(result.hypotheses[0]).replace("▁", " ").strip()
                if not translated:
                    raise RuntimeError(f"本地翻译结果为空：{source!r}")
                translations[source] = translated
            write_json(output, translations)
            print(f"本次已翻译 {offset + len(batch)}/{len(descriptions)} 条不同描述", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--model", type=Path, default=CACHE / f"{PACKAGE}.argosmodel")
    parser.add_argument("--translations", type=Path, default=TRANSLATIONS)
    args = parser.parse_args()
    if args.translations.resolve().is_relative_to(args.dataset.resolve()):
        parser.error("译文缓存必须位于原始数据集之外")

    source = pq.read_table(args.dataset / "data/train.parquet", columns=["Description"])
    descriptions = [text for text in source["Description"].to_pylist() if text and text.strip()]
    translations = load_translations(args.translations)
    pending = [text for text in dict.fromkeys(descriptions) if not translations.get(text, "").strip()]
    if pending:
        args.translations.parent.mkdir(parents=True, exist_ok=True)
        translate_pending(args.model, pending, translations, args.translations)
    for text in dict.fromkeys(descriptions):
        if not re.search(r"[\u3400-\u9fff]", translations[text]):
            print(f"请人工核对译文：{text!r} → {translations[text]!r}")
    print(f"已准备 {len(descriptions)} 行描述的中文译文。缓存：{args.translations}")


if __name__ == "__main__":
    main()
