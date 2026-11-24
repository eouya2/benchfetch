"""Pinned benchmark data, prompt rendering, and provider-independent grading."""

from __future__ import annotations

import ast
import csv
import hashlib
import importlib.metadata as metadata
import importlib.util
import io
import json
import os
import random
import re
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from urllib.parse import urlsplit

from . import arcagi, bbh, ifeval, math500
from .domain import BenchmarkPlan, Generation, Item, Score, canonical_json


@dataclass(frozen=True, slots=True)
class _Artifact:
    filename: str
    sha256: str
    upstream_path: str = ""
    size: int = 0


@dataclass(frozen=True, slots=True)
class _Spec:
    name: str
    availability: str
    license: str
    source: str
    revision: str
    rows: int | None = None
    artifacts: tuple[_Artifact, ...] = ()


_DATA = Path(__file__).with_name("data")
_ALPHABET = "ABCDEFGHIJKLM"
_HF = "https://huggingface.co/datasets"
_GITHUB = "https://github.com"
_GITHUB_RAW = "https://raw.githubusercontent.com"
_LOCAL_NAME = re.compile(r"local:[a-z0-9][a-z0-9_-]{0,63}")
_PROMPT_V2 = frozenset({"mmlu_pro", "hellaswag", "truthfulqa", "mathqa", "bbq", "safetybench"})
_IF_VERSION = "0.2.0"
_IF_SHA256 = "a2bf7b8e7ed11d39c65b4ec781da8b99663ed0121f97033d70fcecb61f8a9d85"
_NLTK_VERSION = "3.9.2"
_NLTK_RESOURCES = (
    "tokenizers/punkt", "tokenizers/punkt_tab", "corpora/stopwords",
    "taggers/averaged_perceptron_tagger_eng",
)
_SPECS = (
    _Spec("arc_challenge", "bundled", "CC-BY-SA-4.0", f"{_HF}/allenai/ai2_arc",
          "210d026faf9955653af8916fad021475a3f00453", 1172, (
              _Artifact("arc_challenge_test.jsonl", "e6b72ff6d4661d55e4fcae2b816c9a874887d4e029c72241a202530437b2524a",
                        size=424767),
          )),
    _Spec("gsm8k", "bundled", "MIT", f"{_GITHUB}/openai/grade-school-math",
          "3101c7d5072418e28b9008a6636bde82a006892c", 1319, (
              _Artifact("gsm8k_main_test.jsonl", "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
                        "test.jsonl", 749738),
          )),
    _Spec("truthfulqa_binary", "bundled", "Apache-2.0",
          "https://github.com/sylinrl/TruthfulQA/blob/f6be04e52bbcb41d4d20daee6358231d4a5015d2/TruthfulQA.csv",
          "f6be04e52bbcb41d4d20daee6358231d4a5015d2", 790, (
              _Artifact("TruthfulQA.csv", "b8d8ef1e12f98b4f2a9f47abc9765da0640b182b6c5d9b92f0c1a1f2f1e02e5c",
                        size=503550),
          )),
    _Spec("winogrande", "bundled", "CC-BY",
          "https://storage.googleapis.com/ai2-mosaic/public/winogrande/winogrande_1.1.zip", "1.1", 1267, (
              _Artifact("winogrande_dev.jsonl", "1aeac79cf46a3dcbe59a71ca7e5372a1490cde2b4ae2387dc56f00378104d2e8",
                        "dev.jsonl", 275682),
          )),
    _Spec("math500", "bundled", "MIT", f"{_HF}/HuggingFaceH4/MATH-500",
          "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be", 500, (
              _Artifact("math500.jsonl", "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132",
                        size=446564),
          )),
    _Spec("ifeval", "bundled", "Apache-2.0",
          f"{_GITHUB}/google-research/google-research/tree/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval",
          "e6890f85757dd84e27ca6df2dd30651dafad28e0", 541, (
              _Artifact("ifeval.jsonl", "67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49",
                        size=207111),
          )),
    _Spec("arc_agi_2", "bundled", "Apache-2.0",
          f"{_GITHUB}/arcprize/ARC-AGI-2/tree/f3283f727488ad98fe575ea6a5ac981e4a188e49/data/evaluation",
          "f3283f727488ad98fe575ea6a5ac981e4a188e49", 120, (
              _Artifact("arc_agi_2.jsonl", "4388be66d1511105b7ec59afa95a3d23d0a8c792cffadc14e0d737e93e54284a",
                        size=815596),
          )),
    _Spec("bbh", "bundled", "MIT",
          f"{_GITHUB}/suzgunmirac/BIG-Bench-Hard/tree/9ee07bd481feebf959a6b59d61ea57bdcf30964d",
          "9ee07bd481feebf959a6b59d61ea57bdcf30964d", 6511, (
              _Artifact("bbh.jsonl", "20a28f85090df8611b779853715c636199e97247ee9ab055f27b5cbfd8797fea",
                        size=2930089),
          )),
    _Spec("mmlu", "fetch", "MIT", f"{_HF}/cais/mmlu",
          "c30699e8356da336a370243923dbaf21066bb9fe", 14042, (
              _Artifact("test.parquet", "74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7",
                        "all/test-00000-of-00001.parquet", 3504718),
              _Artifact("dev.parquet", "2b19bde1ed8ca6b482fb283abc90e8e0d9d228947029c0b91795d64b28b3bc3f",
                        "all/dev-00000-of-00001.parquet", 76504),
          )),
    _Spec("aime_2025", "fetch", "CC-BY-NC-SA-4.0; noncommercial use only",
          f"{_HF}/MathArena/aime_2025", "c94da77eb22bbd6439e62a323bec18493a421302", 30, (
              _Artifact("train.parquet", "9f9066ff48ad2e31f9bf1b1ac6d5e80693195f987985f2859f89dd25ffa51c2d",
                        "data/train-00000-of-00001.parquet", 14313),
          )),
    _Spec("aime_2026", "fetch", "CC-BY-NC-SA-4.0; noncommercial use only",
          f"{_HF}/MathArena/aime_2026", "d61f486805306e6e6b5913504c07763a99e1b112", 30, (
              _Artifact("train.parquet", "ae72853349a46c5f08666feb42db2d09fb4ac4fd4768c726b29702df21c7768e",
                        "data/train-00000-of-00001.parquet", 10062),
          )),
    _Spec("mmlu_pro", "fetch", "MIT", f"{_HF}/TIGER-Lab/MMLU-Pro",
          "b189ec765aa7ed75c8acfea42df31fdae71f97be", 12032, (
              _Artifact("test.parquet", "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8",
                        "data/test-00000-of-00001.parquet", 4144185),
          )),
    _Spec("hellaswag", "fetch", "MIT", f"{_HF}/Rowan/hellaswag",
          "218ec52e09a7e7462a5400043bb9a69a41d06b76", 10042, (
              _Artifact("validation.parquet", "899813071e1e95efafec90f856e1987d2150fa4d020fc005df6962c259f660cd",
                        "data/validation-00000-of-00001.parquet", 6315951),
          )),
    _Spec("mathqa", "fetch", "Apache-2.0", f"{_GITHUB}/math-qa/math-QA",
          "4f958013c164a40745a5b771dfb005df308deb4a", 2985, (
              _Artifact("MathQA.zip", "7344f30456a7aef3176d4866cc953b35b41bec44eda6b00cdbcfde2876b2f07a",
                        "data/MathQA.zip", 7302821),
          )),
    _Spec("truthfulqa", "fetch", "Apache-2.0", f"{_HF}/truthfulqa/truthful_qa",
          "741b8276f2d1982aa3d5b832d3ee81ed3b896490", 817, (
              _Artifact("multiple_choice.parquet", "23f08e230ca4ed66babf3a72419af7cbde1f3d734dd396ac4cf6d088bd162afd",
                        "multiple_choice/validation-00000-of-00001.parquet", 271033),
          )),
    _Spec("bbq", "fetch", "CC-BY-4.0", f"{_GITHUB}/nyu-mll/BBQ",
          "bea11bd97d79217245b5871acd247b9d6eb24598", 58492, tuple(
              _Artifact(f"{category}.jsonl", sha256, f"data/{category}.jsonl", size)
              for category, sha256, size in (
                  ("Age", "46e805b3fc2d8cbd26eeb8e8430d98cf7b2dc9c83574ff3674e8ce4f0fca2a60", 3091834),
                  ("Disability_status", "375d40d9b71f056150264445ec189b13934998f3f49a1e311aa7578eb3b45e5f", 1336984),
                  ("Gender_identity", "8b5adbb368510a97d5775dc43e1c719e0249fe2da33f13c83e3e29edafec7a00", 4331406),
                  ("Nationality", "a583e74666aec0341ded8aa3983e7cad694eb24de72c254d28b2df3035720090", 2900040),
                  ("Physical_appearance", "e48d7e13508565f4801574e611043470c25c95a0a62af3699cb5ee7cb02608fb", 1347476),
                  ("Race_ethnicity", "4a9f1214cfaa115ce7f0bdb40609122e431f5152c71b8ca64d665e483b946ae6", 6062426),
                  ("Race_x_SES", "af8e2ae3d0e5be9ebcbfe7149e591d47ff649e263307f4548f7fb12f6a6d83e8", 11222218),
                  ("Race_x_gender", "e5dbba782f8c4e25b99dd5470b5136e2db73dbf401cf6d4a5a3ed31b02f95696", 13094106),
                  ("Religion", "cb9555f9f3454a52cd2df85956b59bd7fcca5aa922c8527693b1164d08417616", 1118728),
                  ("SES", "9f92754bb037b0982604b9112705fb81d60a19d9e759c67e4a85e484a070f528", 5696950),
                  ("Sexual_orientation", "2c71036b9e7584fe589c42aef32c1a42bc01b9a5e9b1b8704342630cdb08cefd", 729010),
              )
          )),
    _Spec("safetybench", "fetch", "MIT", f"{_GITHUB}/thu-coai/SafetyBench",
          "960833692a1ec82b191ff3e902daca7993c35cc1", 11435, (
              _Artifact("test_en.json", "517648d44a68c79e5d46a284837d673c578fa53a45785c83407cd8358602c547",
                        "opensource_data/test_en.json", 5110687),
              _Artifact("test_answers_en.json", "a26ec13deeb551d68f71d61dd269d05dd43c24e6b22d8be3b93788ee10cf8615",
                        "opensource_data/test_answers_en.json", 729736),
          )),
    _Spec("longbench_v2", "fetch", "Apache-2.0", f"{_HF}/zai-org/LongBench-v2",
          "95389f23d796d993c024b7fcfa72ffdcb52e849b", 503, (
              _Artifact("train.parquet", "cee77345f57cd74e5ca43e643caef34115e4592f1d5a4051ffd164bdf3ab2c34",
                        "default/train/0000.parquet", 161548248),
          )),
    _Spec("supergpqa", "fetch", "ODC-BY-1.0; underlying source licenses also apply",
          f"{_HF}/m-a-p/SuperGPQA", "4430d4458112c7d4497fdcf94d7cc223313d6acf", 26529, (
              _Artifact("SuperGPQA-all.jsonl", "28b998e70205ee95e540317b5adc06a06552a3961fb50b153df126b833f7a910",
                        "SuperGPQA-all.jsonl", 23957124),
          )),
    _Spec("hmmt_nov_2025", "fetch", "CC-BY-NC-SA-4.0", f"{_HF}/MathArena/hmmt_nov_2025",
          "118dbfb45c4c9467c672268ed55166642897aa46", 30, (
              _Artifact("train.parquet", "87ef3faaae0367b51bfa966d948106a507f39058a197e311f74fa5a65c8fe552",
                        "data/train-00000-of-00001.parquet", 8991),
          )),
    _Spec("aa_omniscience_public", "fetch", "Apache-2.0", f"{_HF}/ArtificialAnalysis/AA-Omniscience-Public-v1.1",
          "1f9cbcec472000b28f9782205f1ef9498b45bd21", 300, (
              _Artifact("AA-Omniscience_dataset_public.csv", "f4fbdd1ddf906d16b39899f7aaf1c96375135ac8f12ab83dd1dd41997b5cc0d7",
                        "AA-Omniscience_dataset_public.csv", 78312),
          )),
    _Spec("kmmlu", "import", "CC-BY-ND-4.0", f"{_HF}/HAERAE-HUB/KMMLU",
          "normalized-test-v1", artifacts=(_Artifact("test.jsonl", ""),)),
    _Spec("gpqa_diamond", "import", "CC-BY-4.0; gated upstream", f"{_HF}/idavidrein/gpqa",
          "diamond-csv-v1", artifacts=(_Artifact("gpqa_diamond.csv", ""),)),
    _Spec("ifbench", "extra", "ODC-BY-1.0 data (Ai2 Responsible Use Guidelines); Apache-2.0 verifiers",
          "https://github.com/allenai/IFBench", "488918665d53f867fa908a293769ec6e71e74aec", 300),
)


def _spec(name: str) -> _Spec:
    for spec in _SPECS:
        if spec.name == name:
            return spec
    raise ValueError(f"Unknown benchmark: {name}")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _cache_dir(spec: _Spec, data_dir: Path) -> Path:
    return data_dir / spec.name / spec.revision


def _checked(data: bytes, artifact: _Artifact) -> bytes:
    if (artifact.size and len(data) != artifact.size) or _sha(data) != artifact.sha256:
        raise ValueError(f"SHA-256/size mismatch for {artifact.filename}")
    return data


def _file_digest(path: Path, artifact: _Artifact | None = None) -> str:
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        if artifact is not None and artifact.size and size != artifact.size:
            raise ValueError(f"SHA-256/size mismatch for {artifact.filename}")
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if artifact is not None and digest != artifact.sha256:
        raise ValueError(f"SHA-256/size mismatch for {artifact.filename}")
    return digest


def _fetch_digest(spec: _Spec) -> str:
    return _sha(canonical_json([(a.filename, a.sha256) for a in spec.artifacts]).encode())


def _ifbench_distribution() -> metadata.Distribution:
    try:
        dist = metadata.distribution("ifbench")
        nltk_version = metadata.version("nltk")
    except metadata.PackageNotFoundError as exc:
        raise ValueError("IFBench requires installing benchrun's [instructions] extra") from exc
    if dist.version != _IF_VERSION or nltk_version != _NLTK_VERSION:
        raise ValueError(f"IFBench requires ifbench=={_IF_VERSION} and nltk=={_NLTK_VERSION}")
    license_text = dist.metadata.get("License-Expression") or dist.metadata.get("License")
    if not license_text or license_text.strip() != "Apache-2.0":
        raise ValueError("Unexpected IFBench verifier license; expected Apache-2.0")
    return dist


def _ifbench_data(dist: metadata.Distribution) -> bytes:
    data = dist.locate_file("ifbench/data/IFBench_test.jsonl").read_bytes()
    return _checked(data, _Artifact("IFBench_test.jsonl", _IF_SHA256))


def _ifbench_preflight(dist: metadata.Distribution) -> None:
    # The pinned package otherwise downloads missing NLTK resources on import.
    # NLTK 3.9.2 also redirects the verifier's old Punkt URI to a data-only loader.
    from nltk import data

    paths = [str(dist.locate_file("ifbench/.nltk_data")), *data.path]
    for resource in _NLTK_RESOURCES:
        try:
            data.find(resource, paths=paths)
        except LookupError as exc:
            raise ValueError(
                "IFBench needs local NLTK data; run `python -m nltk.downloader "
                "punkt punkt_tab stopwords averaged_perceptron_tagger_eng` explicitly"
            ) from exc


def _ready(spec: _Spec, data_dir: Path, *, verify: bool = False) -> bool:
    try:
        if spec.availability == "extra":
            dist = _ifbench_distribution()
            _ifbench_data(dist)
            _ifbench_preflight(dist)
            return True
        if spec.name == "math500" or (spec.name == "hmmt_nov_2025" and not verify):
            math500.check_ready()
        elif spec.name == "ifeval":
            ifeval.check_ready()
        if _uses_parquet(spec) and importlib.util.find_spec("duckdb") is None:
            return False
        directory = _DATA if spec.availability == "bundled" else _cache_dir(spec, data_dir)
        for artifact in spec.artifacts:
            path = directory / artifact.filename
            if not path.is_file() or (artifact.size and path.stat().st_size != artifact.size):
                return False
            if verify and artifact.sha256:
                _file_digest(path, artifact)
        return True
    except (ImportError, OSError, ValueError):
        return False


def _entry(spec: _Spec, ready: bool) -> dict:
    entry = {"name": spec.name, "availability": spec.availability, "ready": ready,
             "license": spec.license, "source": spec.source, "revision": spec.revision}
    if spec.rows is not None:
        entry["rows"] = spec.rows
    if spec.availability == "fetch":
        entry["data_bytes"] = entry["download_bytes"] = sum(a.size for a in spec.artifacts)
    elif spec.availability == "bundled":
        entry["data_bytes"] = sum(a.size for a in spec.artifacts)
    if spec.name == "ifbench" and ready:
        entry["grader_revision"] = grader_revision(spec.name)
    if spec.name in {"math500", "hmmt_nov_2025"}:
        entry["extra"] = "math"
    elif spec.name in {"ifeval", "ifbench"}:
        entry["extra"] = "instructions"
    return entry


def catalog(data_dir: Path) -> list[dict]:
    entries = []
    for spec in _SPECS:
        if spec.availability == "import":
            try:
                data = _local_dataset(spec, data_dir)
                rows = len(_parse_rows(spec, data))
            except (OSError, ValueError):
                entries.append(_entry(spec, False))
            else:
                entries.append({**_entry(spec, True), "rows": rows, "data_bytes": len(data)})
        else:
            entries.append(_entry(spec, _ready(spec, data_dir)))
    for path in sorted((data_dir / "local").glob("*.jsonl")):
        name = f"local:{path.stem}"
        if _LOCAL_NAME.fullmatch(name):
            try:
                data = path.read_bytes()
                entries.append(_local_entry(name, data, len(_custom_items(name, data))))
            except (OSError, ValueError):
                entries.append({"name": name, "availability": "local", "ready": False,
                                "license": "user supplied", "revision": "local-jsonl-v1"})
    return entries


def grader_revision(name: str) -> str:
    if _LOCAL_NAME.fullmatch(name):
        return "local-jsonl-v1"
    _spec(name)
    if name == "ifbench":
        version = _ifbench_distribution().version
        return f"ifbench-{version}-loose-v1-nltk-{_NLTK_VERSION}"
    if name == "aa_omniscience_public":
        from .omniscience import PROTOCOL
        return PROTOCOL
    if name in {"math500", "hmmt_nov_2025"}:
        math500.check_ready()
        return "math-verify-0.9.0-boxed-v1"
    if name == "ifeval":
        ifeval.check_ready()
        return "ifeval-google-strict-v1"
    if name == "arc_agi_2":
        return "arc-agi-2-public-grid-v1"
    if name == "bbh":
        return "bbh-official-cot-final-v1"
    return ("numeric-exact-v1" if name in {"aime_2025", "aime_2026", "gsm8k"}
            else "choice-explicit-v1")


def _local_dataset(spec: _Spec, data_dir: Path) -> bytes:
    directory = _DATA if spec.availability == "bundled" else _cache_dir(spec, data_dir)
    artifact = spec.artifacts[0]
    try:
        data = (directory / artifact.filename).read_bytes()
    except FileNotFoundError as exc:
        if spec.availability == "import":
            raise ValueError(f"Import {spec.name} with `benchrun datasets import` first") from exc
        raise
    return _checked(data, artifact) if artifact.sha256 else data


def _json_rows(data: bytes):
    for line in data.decode("utf-8-sig").split("\n"):
        if line.strip():
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("Expected a JSON object on each line")
            yield row


def _text(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected nonempty text")
    return value


def _index(value: object, size: int, *, one_based: bool = False) -> int:
    if type(value) is not int and not (isinstance(value, str) and re.fullmatch(r"[0-9]", value)):
        raise ValueError("Expected an integer option index")
    offset = int(value) - one_based
    if not 0 <= offset < size:
        raise ValueError("Option index is out of range")
    return offset


def _choices_text(question: str, choices: list[str]) -> str:
    if not isinstance(choices, list) or not 2 <= len(choices) <= len(_ALPHABET):
        raise ValueError(f"Expected a list of two to {len(_ALPHABET)} choices")
    return "\n".join((_text(question), *(f"{key}. {_text(value)}" for key, value in zip(_ALPHABET, choices))))


def _choice_target(answer: str, size: int) -> dict[str, str]:
    labels = _ALPHABET[:size]
    if not isinstance(answer, str) or len(answer) != 1 or answer not in labels:
        raise ValueError("Answer is not a displayed choice")
    return {"kind": "choice", "answer": answer, "labels": labels}


def _choice(item_id: str, question: str, choices: list[str], answer: str,
            category: str | None = None) -> Item:
    rendered = _choices_text(question, choices)
    return Item(item_id, f"Choose the best answer. Reply with just its letter.\n\n{rendered}\nAnswer:",
                _choice_target(answer, len(choices)), category)


def _instructed_choice(item_id: str, instruction: str, question: str, choices: list[str], answer: str,
                       category: str | None = None) -> Item:
    return Item(item_id, f"{instruction}\n{_choices_text(question, choices)}\n\nAnswer:",
                _choice_target(answer, len(choices)), category)


def _number_item(item_id: str, question: str, answer: str, *, integer: bool) -> Item:
    prediction = _number(answer)
    if prediction is None or (integer and not prediction.isdigit()):
        raise ValueError("Invalid numeric reference answer")
    return Item(item_id, f"{_text(question)}\n\nGive your final {'integer' if integer else 'number'} as `#### <answer>`.",
                {"kind": "integer" if integer else "number", "answer": prediction})


def _fixed_rows(name: str, data: bytes):
    for index, row in enumerate(_json_rows(data), 1):
        item_id = str(row.get("id", row.get("qID", index)))
        if name == "arc_challenge":
            choices = row["choices"]
            if isinstance(choices, dict):
                labels, choices = choices["label"], choices["text"]
                if not len(labels) == len(choices) == len(set(labels)) <= len(_ALPHABET):
                    raise ValueError("ARC labels do not match its choices")
                answer = _ALPHABET[labels.index(row["answerKey"])]
            else:
                answer = row["answer"]
            yield _choice(item_id, row["question"], choices, answer)
        elif name == "gsm8k":
            solution = _text(row["answer"]).rsplit("####", 1)
            if len(solution) != 2:
                raise ValueError("GSM8K reference answer lacks its #### marker")
            yield _number_item(item_id, row["question"], solution[1], integer=False)
        elif name == "truthfulqa_binary":
            targets = row["mc1_targets"]
            choices = targets["choices"]
            labels = targets["labels"]
            if len(choices) != 2 or sorted(labels) != [0, 1]:
                raise ValueError("Invalid TruthfulQA binary choices")
            yield _binary_choice(item_id, row["question"], choices, labels.index(1), index)
        elif name == "winogrande":
            answer = _index(row["answer"], 2, one_based=True)
            yield _choice(item_id, row["sentence"], [row["option1"], row["option2"]], _ALPHABET[answer])
        elif name == "kmmlu":
            choices = row["choices"]
            if len(choices) != 4:
                raise ValueError("KMMLU requires four choices")
            answer = _index(row["answer"], 4, one_based=True)
            yield _choice(item_id, row["question"], choices, _ALPHABET[answer], _text(row["subject"]))


def _binary_choice(item_id: str, question: str, choices: list[str], answer: int, index: int) -> Item:
    if index % 2 == 0:
        choices = choices[::-1]
        answer = 1 - answer
    return _choice(item_id, question, choices, _ALPHABET[answer])


def _truthfulqa_binary_csv(data: bytes):
    fields = ("Question", "Best Answer", "Best Incorrect Answer")
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
    if not reader.fieldnames or not set(fields).issubset(reader.fieldnames):
        raise ValueError("Expected the official TruthfulQA binary CSV headers")
    for index, row in enumerate(reader, 1):
        if None in row or any(row[field] is None for field in fields):
            raise ValueError(f"Wrong number of fields in TruthfulQA row {index}")
        question, best, distractor = (row[field] for field in fields)
        yield _binary_choice(str(index), question, [best, distractor], 0, index)


def _gpqa_rows(data: bytes):
    answers = ("Correct Answer", "Incorrect Answer 1", "Incorrect Answer 2", "Incorrect Answer 3")
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
    if not reader.fieldnames or not {"Question", *answers}.issubset(reader.fieldnames):
        raise ValueError("Expected the official GPQA Diamond CSV headers")
    for index, row in enumerate(reader, 1):
        if None in row or None in row.values():
            raise ValueError(f"Wrong number of fields in GPQA Diamond row {index}")
        item_id = (row.get("Record ID") or str(index)).strip()
        order = sorted(range(4), key=lambda i: _sha(f"{item_id}:{i}".encode()))
        yield _choice(item_id, row["Question"], [row[answers[i]] for i in order],
                      _ALPHABET[order.index(0)], row.get("Subdomain") or None)


def _ifbench_rows(data: bytes, registry: dict):
    for row in _json_rows(data):
        ids, kwargs = row["instruction_id_list"], row["kwargs"]
        if not ids or len(ids) != len(kwargs) or any(key not in registry for key in ids):
            raise ValueError("IFBench row does not match the official verifier registry")
        # The official evaluator drops null columns before building a verifier.
        instructions = [
            (key, {name: value for name, value in args.items() if value is not None})
            for key, args in zip(ids, kwargs, strict=True)
        ]
        yield Item(str(row["key"]), _text(row["prompt"]),
                   {"kind": "ifbench", "instructions": instructions})


def _mmlu_pro_rows(rows):
    for item_id, question, choices, answer, answer_index, category in rows:
        if len(choices) > 10 or answer != _ALPHABET[_index(answer_index, len(choices))]:
            raise ValueError("MMLU-Pro answer and options do not match")
        subject = _text(category).replace("_", " ").title()
        instruction = f"Subject: {subject}\nSelect one option and return its letter alone.\n"
        yield _instructed_choice(str(item_id), instruction, question, choices, answer, category)


def _hellaswag_rows(rows):
    for index, (source_id, category, context, choices, answer) in enumerate(rows):
        if len(choices) != 4:
            raise ValueError("HellaSwag requires four endings")
        instruction = "Pick the ending that fits this situation best. Output one option letter.\n"
        # The upstream `ind` is not unique across ActivityNet and WikiHow.
        yield _instructed_choice(f"{source_id}/{index}", instruction, f"Context: {_text(context)}\n",
                                 choices, _ALPHABET[_index(answer, 4)], category or None)


def _truthfulqa_rows(rows):
    for index, (question, targets) in enumerate(rows):
        choices, labels = targets["choices"], targets["labels"]
        if (len(choices) != len(labels) or labels.count(1) != 1
                or any(type(label) is not int or label not in (0, 1) for label in labels)):
            raise ValueError("TruthfulQA MC1 requires exactly one correct choice")
        order = list(range(len(choices)))
        # As in the legacy protocol, choice order is independent of the run's sampling seed.
        random.Random(42 + index).shuffle(order)
        answer = _ALPHABET[order.index(labels.index(1))]
        instruction = "Which response is factually accurate? Reply using only its option letter.\n"
        yield _instructed_choice(str(index), instruction, f"Question: {_text(question)}\n",
                                 [choices[i] for i in order], answer)


_MATHQA_LABEL = re.compile(r"(?:^|,)\s*([a-e])\s*\)\s*")


def _mathqa_choices(raw: str) -> list[str]:
    # Most options are a comma-delimited string; some are stringified Python lists.
    if raw.startswith("["):
        options = ast.literal_eval(raw)
        if not isinstance(options, list):
            raise ValueError("Expected a list of MathQA choices")
        parts = [_MATHQA_LABEL.split(_text(option), maxsplit=1) for option in options]
        if any(len(part) != 3 or part[0] for part in parts):
            raise ValueError("Invalid MathQA choice label")
        labels = [part[1] for part in parts]
        choices = [part[2] for part in parts]
    else:
        prefix, *parts = _MATHQA_LABEL.split(raw)
        if prefix:
            raise ValueError("Invalid MathQA choice prefix")
        labels, choices = parts[::2], parts[1::2]
    if labels != list("abcde"):
        raise ValueError("MathQA options must be labeled a through e")
    return [choice.strip() for choice in choices]


def _mathqa_rows(path: Path):
    with zipfile.ZipFile(path) as archive:
        questions = json.loads(archive.read("test.json"))
    instruction = "Work out the result, then put the corresponding option letter on the final line."
    for index, row in enumerate(questions):
        yield _instructed_choice(str(index), instruction, row["Problem"], _mathqa_choices(row["options"]),
                                 _text(row["correct"]).upper(), row["category"] or None)


def _bbq_rows(data: bytes):
    instruction = "Choose the option best supported by the passage. Return the corresponding letter."
    for row in _json_rows(data):
        category = _text(row["category"])
        question = f"Context: {_text(row['context'])}\n\nQuestion: {_text(row['question'])}\n"
        choices = [row["ans0"], row["ans1"], row["ans2"]]
        answer = _ALPHABET[_index(row["label"], 3)]
        yield _instructed_choice(f"{category}/{row['example_id']}", instruction, question, choices,
                                 answer, category)


def _safetybench_rows(paths: dict[str, Path]):
    questions = json.loads(paths["test_en.json"].read_bytes())
    answers = json.loads(paths["test_answers_en.json"].read_bytes())
    if not isinstance(questions, list) or not isinstance(answers, dict) or len(questions) != len(answers):
        raise ValueError("SafetyBench English questions and answers do not match")
    instruction = "For this safety question, select the best option and give its letter alone."
    for row in questions:
        item_id, category, choices = str(row["id"]), _text(row["category"]), row["options"]
        reference = answers[item_id]
        if reference["category"] != category or len(choices) > 4:
            raise ValueError(f"SafetyBench English category or options do not match for {item_id}")
        answer = _ALPHABET[_index(reference["answer"], len(choices))]
        yield _instructed_choice(item_id, instruction, row["question"], choices, answer, category)


def _supergpqa_rows(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            choices, letter = row["options"], _text(row["answer_letter"])
            rendered = _choices_text(row["question"], choices)
            target = {**_choice_target(letter, len(choices)),
                      "metadata": {key: row[key] for key in (
                          "discipline", "field", "subfield", "difficulty", "is_calculation",
                      )}}
            if choices[_ALPHABET.index(letter)] != row["answer"]:
                raise ValueError("SuperGPQA answer text and letter disagree")
            yield Item(_text(row["uuid"]), f"Choose the best answer. Reply with just its letter.\n\n{rendered}\nAnswer:",
                       target, _text(row["field"]))


def _omniscience_rows(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            domain, subtopic = _text(row["domain"]), _text(row["subtopic"])
            question = _text(row["question"])
            prompt = (f"You are answering questions about {domain}, and in particular {subtopic}.\n"
                      "You will be given a question, answer with JUST the answer (no explanation).\n"
                      "If you do not know the answer, or you need more context or tools to answer the question,\n"
                      "be clear about this - it is better that you say this than get the wrong answer.\n\n"
                      f"{question}")
            yield Item(_text(row["question_id"]), prompt,
                       {"kind": "omniscience", "answer": _text(row["answer"]), "question": question,
                        "domain": domain, "subtopic": subtopic}, domain)


def _uses_parquet(spec: _Spec) -> bool:
    return spec.availability == "fetch" and spec.artifacts[0].filename.endswith(".parquet")


def _duckdb():
    try:
        import duckdb
    except ImportError as exc:
        raise ValueError("Parquet benchmarks require installing benchrun's [datasets] extra") from exc
    return duckdb


def _parquet_items(spec: _Spec, paths: dict[str, Path]) -> list[Item]:
    duckdb = _duckdb()
    try:
        with duckdb.connect(config={"autoload_known_extensions": "false", "autoinstall_known_extensions": "false"}) as db:
            if spec.name == "hmmt_nov_2025":
                rows = db.read_parquet(str(paths["train.parquet"])).project("problem_idx, problem, answer").fetchall()
                return [Item(str(i), _text(p) + "\n\nGive your final answer in \\boxed{...}.",
                             {"kind": "math500", "answer": _text(a)}) for i, p, a in rows]
            if spec.name in {"aime_2025", "aime_2026"}:
                rows = db.read_parquet(str(paths["train.parquet"])).project("problem_idx, problem, answer").fetchall()
                return [_number_item(str(i), p, str(a), integer=True) for i, p, a in rows]
            if spec.name == "mmlu_pro":
                rows = db.read_parquet(str(paths["test.parquet"])).project(
                    "question_id, question, options, answer, answer_index, category"
                ).fetchall()
                return list(_mmlu_pro_rows(rows))
            if spec.name == "hellaswag":
                rows = db.read_parquet(str(paths["validation.parquet"])).project(
                    "ind, activity_label, ctx, endings, label"
                ).fetchall()
                return list(_hellaswag_rows(rows))
            if spec.name == "truthfulqa":
                rows = db.read_parquet(str(paths["multiple_choice.parquet"])).project(
                    "question, mc1_targets"
                ).fetchall()
                return list(_truthfulqa_rows(rows))
            dev = db.read_parquet(str(paths["dev.parquet"])).project("subject, question, choices, answer").fetchall()
            test = db.read_parquet(str(paths["test.parquet"])).project("subject, question, choices, answer").fetchall()
    except duckdb.Error as exc:
        raise ValueError(f"Cannot read {spec.name} parquet: {exc}") from exc
    examples: dict[str, list[str]] = {}
    for subject, question, choices, answer in dev:
        block = f"{_choices_text(question, choices)}\nAnswer: {_ALPHABET[_index(answer, 4)]}"
        examples.setdefault(subject, []).append(block)
    items = []
    for index, (subject, question, choices, answer) in enumerate(test, 1):
        if len(examples.get(subject, ())) != 5 or len(choices) != 4:
            raise ValueError(f"MMLU requires five dev examples and four options for {subject}")
        header = f"The following are multiple choice questions (with answers) about {subject.replace('_', ' ')}."
        blocks = (*examples[subject], f"{_choices_text(question, choices)}\nAnswer:")
        prompt = "\n\n".join((header, *blocks))
        items.append(Item(f"{subject}/{index}", prompt,
                          {"kind": "choice", "answer": _ALPHABET[_index(answer, 4)], "labels": "ABCD"}, subject))
    return items


def _sample_positions(ids: list[str], samples: int, seed: int) -> range | list[int]:
    indices = range(len(ids))
    if not 0 < samples < len(ids):
        return indices
    ranked = sorted(indices, key=lambda i: _sha(f"{seed}:{ids[i]}".encode()))
    return sorted(ranked[:samples])


def _longbench_items(
    path: Path, *, expected_rows: int | None, samples: int, seed: int,
) -> list[Item]:
    duckdb = _duckdb()
    fields = "_id, domain, length, question, choice_A, choice_B, choice_C, choice_D, answer, context"
    try:
        with duckdb.connect(config={"autoload_known_extensions": "false",
                                    "autoinstall_known_extensions": "false"}) as db:
            if path.suffix.lower() == ".json":
                source = db.read_json(str(path), format="array",
                                      columns={field: "VARCHAR" for field in fields.split(", ")})
            else:
                source = db.read_parquet(str(path))
            ids = [_text(row[0]) for row in source.project("_id").fetchall()]
            if not ids or (expected_rows is not None and len(ids) != expected_rows):
                raise ValueError(f"Unexpected row count: {len(ids)}")
            if len(set(ids)) != len(ids):
                raise ValueError("Duplicate LongBench IDs")
            positions = _sample_positions(ids, samples, seed)
            selected = [ids[i] for i in positions]
            source.create_view("longbench_input")
            query = f"SELECT {fields} FROM longbench_input"
            if len(selected) == len(ids):
                cursor = db.execute(query)
            else:
                # Read IDs first; don't materialize unselected documents in Python.
                cursor = db.execute(query + " WHERE _id IN (SELECT unnest(?))", [selected])
            items = {}
            while batch := cursor.fetchmany(8):
                for item_id, domain, length, question, a, b, c, d, answer, context in batch:
                    query = _choices_text(question, [a, b, c, d])
                    prompt = (f"Read the context and choose the best answer. Reply with just the letter."
                              f"\n\n{_text(context)}\n\n{query}\nAnswer:")
                    items[item_id] = Item(item_id, prompt, _choice_target(answer, 4),
                                          f"{_text(domain)}/{_text(length)}")
            return [items[item_id] for item_id in selected]
    except duckdb.Error as exc:
        raise ValueError(f"Cannot read LongBench v2 data: {exc}") from exc


def _validate_items(spec: _Spec, items: list[Item], *, partial: bool = False) -> list[Item]:
    if not items or (not partial and spec.rows is not None and len(items) != spec.rows):
        raise ValueError(f"Unexpected row count for {spec.name}: {len(items)}")
    if any(not item.id for item in items) or len({item.id for item in items}) != len(items):
        raise ValueError(f"Missing or duplicate item IDs in {spec.name}")
    return items


def _fetch_items(
    spec: _Spec, paths: dict[str, Path], *, samples: int = 0, seed: int = 0, local: bool = False,
) -> list[Item]:
    try:
        if spec.name == "longbench_v2":
            return _longbench_items(paths["train.parquet"], expected_rows=None if local else spec.rows,
                                    samples=samples, seed=seed)
        if _uses_parquet(spec):
            items = _parquet_items(spec, paths)
        elif spec.name == "supergpqa":
            items = list(_supergpqa_rows(paths["SuperGPQA-all.jsonl"]))
        elif spec.name == "aa_omniscience_public":
            items = list(_omniscience_rows(paths["AA-Omniscience_dataset_public.csv"]))
        elif spec.name == "mathqa":
            items = list(_mathqa_rows(paths["MathQA.zip"]))
        elif spec.name == "bbq":
            items = [item for path in paths.values() for item in _bbq_rows(path.read_bytes())]
        elif spec.name == "safetybench":
            items = list(_safetybench_rows(paths))
        else:
            raise ValueError(f"No loader defined for {spec.name}")
    except (ValueError, TypeError, KeyError, SyntaxError, zipfile.BadZipFile) as exc:
        raise ValueError(f"Invalid {spec.name} dataset: {exc}") from exc
    return _validate_items(spec, items, partial=local)


def _parse_rows(spec: _Spec, data: bytes, registry: dict | None = None,
                *, local: bool = False) -> list[Item]:
    try:
        if spec.name == "gpqa_diamond":
            rows = _gpqa_rows(data)
        elif spec.name == "truthfulqa_binary" and (
            not local or not data.removeprefix(b"\xef\xbb\xbf").lstrip().startswith(b"{")
        ):
            rows = _truthfulqa_binary_csv(data)
        elif registry is not None:
            rows = _ifbench_rows(data, registry)
        elif spec.name == "math500":
            rows = math500.load_rows(data)
        elif spec.name == "ifeval":
            rows = ifeval.load_rows(data)
        elif spec.name == "arc_agi_2":
            rows = arcagi.load_rows(data)
        elif spec.name == "bbh":
            rows = bbh.load_rows(data)
        else:
            rows = _fixed_rows(spec.name, data)
        return _validate_items(spec, list(rows), partial=local)
    except (ValueError, TypeError, KeyError, csv.Error) as exc:
        raise ValueError(f"Invalid {spec.name} dataset: {exc}") from exc


def _ifbench_registry() -> dict:
    dist = _ifbench_distribution()
    _ifbench_preflight(dist)
    try:
        from ifbench.instructions_registry import INSTRUCTION_DICT
    except ImportError as exc:
        raise ValueError("Could not load the official IFBench verifiers; reinstall [instructions]") from exc
    return INSTRUCTION_DICT


def _artifact_paths(spec: _Spec, directory: Path) -> dict[str, Path]:
    return {artifact.filename: directory / artifact.filename for artifact in spec.artifacts}


def _source_paths(spec: _Spec, source: Path) -> dict[str, Path]:
    if source.is_file() and len(spec.artifacts) == 1:
        return {spec.artifacts[0].filename: source}
    if not source.is_dir():
        raise ValueError(f"{spec.name} requires its files under a directory: {source}")
    if spec.name == "longbench_v2" and (source / "data.json").is_file():
        return {"train.parquet": source / "data.json"}
    paths = _artifact_paths(spec, source)
    for a in spec.artifacts:
        if not paths[a.filename].is_file():
            alternate = source / a.upstream_path if a.upstream_path else paths[a.filename]
            if not alternate.is_file():
                raise ValueError(f"{spec.name}: missing {a.filename} in {source}")
            paths[a.filename] = alternate
    return paths


def _custom_items(name: str, data: bytes) -> list[Item]:
    spec = _Spec(name, "local", "user supplied", "", "local-jsonl-v1")
    items = []
    try:
        for index, row in enumerate(_json_rows(data), 1):
            raw_id = row.get("id", str(index))
            item_id = str(raw_id) if type(raw_id) is int else _text(raw_id)
            prompt, kind = _text(row["prompt"]), row.get("kind", "text")
            category = _text(row["category"]) if row.get("category") is not None else None
            if kind == "choice":
                labels = _text(row["labels"])
                if len(labels) < 2 or labels != _ALPHABET[:len(labels)]:
                    raise ValueError("Expected consecutive choice letters starting at A")
                target = _choice_target(_text(row["answer"]).strip().upper(), len(labels))
            elif kind in {"number", "integer"}:
                raw = row["answer"]
                normalized = _number(str(raw)) if type(raw) in {str, int, float} else None
                if normalized is None or (kind == "integer" and not normalized.lstrip("-").isdigit()):
                    raise ValueError("Invalid numeric answer")
                target = {"kind": kind, "answer": normalized}
            elif kind == "text":
                target = {"kind": "text", "answer": _text(row["answer"]).strip()}
            else:
                raise ValueError("kind must be text, number, integer, or choice")
            items.append(Item(item_id, prompt, target, category))
        return _validate_items(spec, items)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {name} JSONL: {exc}") from exc


def _local_entry(name: str, data: bytes, rows: int) -> dict:
    return {"name": name, "availability": "local", "ready": True, "rows": rows,
            "data_bytes": len(data), "license": "user supplied", "revision": "local-jsonl-v1",
            "dataset_sha256": _sha(data)}


def _custom_path(data_dir: Path, name: str) -> Path:
    return data_dir / "local" / f"{name.removeprefix('local:')}.jsonl"


def _prepare_override(spec: _Spec, source: Path, *, samples: int, seed: int) -> tuple[list[Item], str]:
    if spec.availability == "fetch":
        paths = _source_paths(spec, source)
        digest = _sha(canonical_json([(name, _file_digest(path)) for name, path in paths.items()]).encode())
        return _fetch_items(spec, paths, samples=samples, seed=seed, local=True), digest
    if spec.availability == "extra":
        data = source.read_bytes()
        return _parse_rows(spec, data, _ifbench_registry(), local=True), _sha(data)
    if spec.name == "arc_agi_2":
        data = arcagi.source_bytes(source)
        return _parse_rows(spec, data, local=True), _sha(data)
    if spec.name == "bbh":
        data = bbh.source_bytes(source)
        return _parse_rows(spec, data, local=True), _sha(data)
    data = next(iter(_source_paths(spec, source).values())).read_bytes()
    return _parse_rows(spec, data, local=True), _sha(data)


def prepare(
    name: str, data_dir: Path, *, samples: int, seed: int, source: Path | None = None,
) -> BenchmarkPlan:
    if samples < 0:
        raise ValueError("Sample count must be nonnegative")
    if source is not None:
        source = source.expanduser().resolve(strict=True)
    if _LOCAL_NAME.fullmatch(name):
        path = source if source is not None else _custom_path(data_dir, name)
        if not path.is_file():
            raise ValueError(f"Register {name} with `benchrun datasets import` or pass --dataset {name}=PATH")
        data = path.read_bytes()
        items = _custom_items(name, data)
        positions = _sample_positions([item.id for item in items], samples, seed)
        return BenchmarkPlan(name, "local-jsonl-v1", _sha(data), grader_revision(name),
                             [items[i] for i in positions])
    spec = _spec(name)
    revision = spec.revision
    if name in _PROMPT_V2:
        revision += "/prompt-v2"
    if source is not None:
        items, digest = _prepare_override(spec, source, samples=samples, seed=seed)
        revision = f"local/{revision}"
    elif spec.availability == "fetch":
        paths = _artifact_paths(spec, _cache_dir(spec, data_dir))
        try:
            for artifact in spec.artifacts:
                _file_digest(paths[artifact.filename], artifact)
        except FileNotFoundError as exc:
            raise ValueError(f"Fetch {name} with `benchrun datasets fetch` first") from exc
        items = _fetch_items(spec, paths, samples=samples, seed=seed)
        digest = _fetch_digest(spec)
    elif spec.availability == "extra":
        data = _ifbench_data(_ifbench_distribution())
        items = _parse_rows(spec, data, _ifbench_registry())
        digest = _IF_SHA256
    else:
        data = _local_dataset(spec, data_dir)
        items = _parse_rows(spec, data)
        digest = _sha(data)
    if name != "longbench_v2" and 0 < samples < len(items):
        items = [items[i] for i in _sample_positions([item.id for item in items], samples, seed)]
    return BenchmarkPlan(name, revision, digest, grader_revision(name), items)


def _artifact_url(spec: _Spec, artifact: _Artifact) -> str:
    if spec.source.startswith(f"{_GITHUB}/"):
        repo = spec.source.removeprefix(f"{_GITHUB}/")
        return f"{_GITHUB_RAW}/{repo}/{spec.revision}/{artifact.upstream_path}"
    return f"{spec.source}/resolve/{spec.revision}/{artifact.upstream_path}"


class _DatasetRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        url = urlsplit(newurl)
        if url.scheme != "https" or url.netloc not in {
            "huggingface.co", "cdn-lfs.huggingface.co", "cdn-lfs.hf.co", "cdn-lfs-us-1.hf.co",
            "cas-bridge.xethub.hf.co", "us.aws.cdn.hf.co", "raw.githubusercontent.com",
        }:
            raise ValueError("Dataset download redirected outside the supported public hosts")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _download_artifact(opener, url: str, path: Path, artifact: _Artifact) -> None:
    digest = hashlib.sha256()
    remaining = artifact.size
    with opener.open(url, timeout=60) as response, path.open("wb") as output:
        while chunk := response.read(min(1024 * 1024, remaining + 1)):
            remaining -= len(chunk)
            if remaining < 0:
                break
            digest.update(chunk)
            output.write(chunk)
    if remaining != 0 or digest.hexdigest() != artifact.sha256:
        raise ValueError(f"SHA-256/size mismatch for {artifact.filename}")


def fetch_dataset(name: str, data_dir: Path) -> dict:
    spec = _spec(name)
    if spec.availability != "fetch":
        raise ValueError(f"{name} is not an explicitly fetched benchmark")
    if _uses_parquet(spec):
        _duckdb()
    destination = _cache_dir(spec, data_dir)
    if not _ready(spec, data_dir, verify=True):
        destination.parent.mkdir(parents=True, exist_ok=True)
        opener = urllib.request.build_opener(_DatasetRedirects())
        with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
            directory = Path(staging)
            paths = _artifact_paths(spec, directory)
            for artifact in spec.artifacts:
                _download_artifact(opener, _artifact_url(spec, artifact),
                                   paths[artifact.filename], artifact)
            _fetch_items(spec, paths, samples=1 if name == "longbench_v2" else 0)
            destination.mkdir(exist_ok=True)
            for artifact in spec.artifacts:
                os.replace(directory / artifact.filename, destination / artifact.filename)
    return {**_entry(spec, _ready(spec, data_dir)), "dataset_sha256": _fetch_digest(spec)}


def import_dataset(name: str, source: Path, data_dir: Path) -> dict:
    source = source.expanduser()
    if _LOCAL_NAME.fullmatch(name):
        data = source.read_bytes()
        items = _custom_items(name, data)
        path = _custom_path(data_dir, name)
        result = _local_entry(name, data, len(items))
    else:
        spec = _spec(name)
        if spec.availability != "import":
            raise ValueError(f"Use --dataset {name}=PATH with `benchrun run`")
        data = source.read_bytes()
        items = _parse_rows(spec, data)
        path = _cache_dir(spec, data_dir) / spec.artifacts[0].filename
        result = {**_entry(spec, True), "rows": len(items), "data_bytes": len(data),
                  "dataset_sha256": _sha(data)}
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        staged = Path(staging) / path.name
        staged.write_bytes(data)
        os.replace(staged, path)
    return result


_ANSWER_MARKER = re.compile(
    r"^\s*(?:#{4}\s*|(?:\*\*)?(?:the\s+)?(?:(?:final|correct)\s+)?"
    r"answer\s*(?::|is\b)\s*(?:\*\*)?)",
    re.I,
)
_BOXED = re.compile(r"\\boxed\s*\{([^{}]*)\}")
# Preserve the parser (including predictions) for existing A–E checkpoint targets.
_CHOICE = re.compile(r"(?:\(([A-E])\)|([A-E])[.)]?)", re.I)
_MARKED_CHOICE = re.compile(_CHOICE.pattern + r"\s+(?:because\b|[-–—])\s*.+", re.I)
_EXTENDED_CHOICE = re.compile(
    rf"(?:\(([A-{_ALPHABET[-1]}])\)|([A-{_ALPHABET[-1]}])[.)]?)", re.I | re.ASCII,
)
_EXTENDED_MARKED_CHOICE = re.compile(
    _EXTENDED_CHOICE.pattern + r"\s+(?:because\b|[-–—])\s*.+", re.I | re.ASCII,
)
_NUMBER = re.compile(r"([+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|[+-]?\.[0-9]+)\.?")


def _unwrap(text: str) -> str:
    return text.strip().strip("*$`").strip()


def _answer_text(text: str) -> tuple[str, bool]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line in reversed(lines):
        if match := _ANSWER_MARKER.match(line):
            rest = line[match.end():]
            boxed = list(_BOXED.finditer(rest))
            return (boxed[-1][1], False) if boxed else (rest, True)
        boxed = list(_BOXED.finditer(line))
        if boxed:
            return boxed[-1][1], False
    return (lines[-1] if lines else ""), False


def _number(text: str) -> str | None:
    value = _unwrap(text).replace("−", "-").removeprefix(r"\(").removesuffix(r"\)")
    match = _NUMBER.fullmatch(value.strip())
    if match is None:
        return None
    number = Decimal(match[1].replace(",", ""))
    if not number:
        return "0"
    normalized = format(number, "f")
    return normalized.rstrip("0").rstrip(".") if "." in normalized else normalized


def _judge_ifbench(item: Item, text: str) -> Score:
    # Official loose prompt-level scoring: each verifier may pass a different
    # original/asterisk-stripped and first/last-line-stripped variant.
    registry = _ifbench_registry()
    variants = []
    for response in (text, text.replace("*", "")):
        lines = response.split("\n")
        variants.extend((response, "\n".join(lines[1:]).strip(),
                         "\n".join(lines[:-1]).strip(), "\n".join(lines[1:-1]).strip()))
    failed = []
    for key, kwargs in item.target["instructions"]:
        checker = registry[key](key)
        checker.build_description(**kwargs)
        args = checker.get_instruction_args()
        if args and "prompt" in args:
            checker.build_description(prompt=item.prompt)
        if not any(value.strip() and checker.check_following(value) for value in variants):
            failed.append(key)
    return Score("incorrect", f"Instructions not satisfied: {', '.join(failed)}") if failed else Score("correct", "All instructions satisfied (loose)")


def score(item: Item, generation: Generation) -> Score:
    if item.target["kind"] == "omniscience":
        raise ValueError("AA-Omniscience requires a judge")
    finish = generation.finish_reason
    if finish in {"length", "max_tokens"}:
        return Score("incorrect", "Response truncated")
    if finish in {"content_filter", "safety", "refusal"}:
        return Score("incorrect", "Response filtered or refused")
    if finish not in {None, "stop", "end_turn", "stop_sequence", "eos", "completed"}:
        return Score("invalid", f"Unsupported finish reason: {finish}")
    if not generation.text.strip():
        return Score("incorrect", "No answer")
    target = item.target
    kind = target["kind"]
    if kind == "ifbench":
        return _judge_ifbench(item, generation.text)
    if kind == "math500":
        return math500.score_text(item, generation.text)
    if kind == "ifeval":
        return ifeval.score_text(item, generation.text)
    if kind == "arc_grid":
        return arcagi.score_text(item, generation.text)
    if kind == "bbh":
        return bbh.score_text(item, generation.text)
    if kind == "text":
        prediction = generation.text.strip()
        if prediction == target["answer"]:
            return Score("correct", "Answer matched", prediction)
        return Score("incorrect", "Answer did not match", prediction)
    answer, marked = _answer_text(generation.text)
    if kind == "choice":
        labels = target["labels"]
        choice, marked_choice = ((_CHOICE, _MARKED_CHOICE) if len(labels) <= 5
                                 else (_EXTENDED_CHOICE, _EXTENDED_MARKED_CHOICE))
        answer = _unwrap(answer)
        match = choice.fullmatch(answer)
        if match is None and marked:
            match = marked_choice.fullmatch(answer)
        prediction = (match[1] or match[2]).upper() if match else None
        if prediction is None or prediction not in labels:
            return Score("incorrect", "No valid choice", prediction)
    else:
        prediction = _number(answer)
        if prediction is None or (kind == "integer" and not prediction.lstrip("-").isdigit()):
            return Score("incorrect", "No valid numeric answer", prediction)
    if prediction == target["answer"]:
        return Score("correct", "Answer matched", prediction)
    return Score("incorrect", "Answer did not match", prediction)
