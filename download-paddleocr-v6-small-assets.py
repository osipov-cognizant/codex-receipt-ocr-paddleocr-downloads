#!/usr/bin/env python3
"""Download/cache the PP-OCRv6 small detector and recognizer used by Receipt Lens.

This script recreates the regular PaddleOCR assets used by:

  20260613T-paddleocr-v6-small-no-orientation-rotation-sweep-v2

It expects PaddleOCR and PaddlePaddle to be installed in the active Python
environment. It does not run the eval harness; it only forces PaddleOCR to
resolve/cache the PP-OCRv6 small detector and recognizer under the requested
cache root.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download PP-OCRv6 small assets.")
    parser.add_argument(
        "--output-dir",
        default="/Users/952657/Projects/receipt-lens-models/paddleocr/3.7.0",
        help="Cache root where PaddleOCR/PaddleX should store model assets.",
    )
    parser.add_argument(
        "--model-source",
        default="bos",
        help="PaddleX model source. Default matches the eval harness environment.",
    )
    parser.add_argument(
        "--insecure-download",
        action="store_true",
        help="Disable TLS verification for constrained corporate-network environments.",
    )
    return parser.parse_args()


def maybe_disable_tls_verification() -> None:
    import ssl

    import requests
    import urllib3

    ssl._create_default_https_context = ssl._create_unverified_context
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

    original_request = requests.sessions.Session.request

    def request_without_verification(self, method, url, **kwargs):
        kwargs.setdefault("verify", False)
        return original_request(self, method, url, **kwargs)

    requests.sessions.Session.request = request_without_verification


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("PADDLEOCR_HOME", str(output_dir / "paddleocr"))
    os.environ.setdefault("HF_HOME", str(output_dir / "huggingface"))
    os.environ.setdefault("XDG_CACHE_HOME", str(output_dir / "cache"))
    os.environ.setdefault("HOME", str(output_dir))
    os.environ.setdefault("PADDLE_PDX_MODEL_SOURCE", args.model_source)
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    os.environ.setdefault("PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT", "False")
    if args.insecure_download:
        os.environ.setdefault("PADDLEOCR_INSECURE_DOWNLOAD", "1")
        maybe_disable_tls_verification()

    from paddleocr import PaddleOCR

    PaddleOCR(
        text_detection_model_name="PP-OCRv6_small_det",
        text_recognition_model_name="PP-OCRv6_small_rec",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        device="cpu",
    )

    expected = [
        output_dir / ".paddlex" / "official_models" / "PP-OCRv6_small_det",
        output_dir / ".paddlex" / "official_models" / "PP-OCRv6_small_rec",
    ]
    missing = [path for path in expected if not path.exists()]
    if missing:
        raise SystemExit(f"Missing expected model directories: {missing}")

    print("PP-OCRv6 small assets are available:")
    for path in expected:
        print(path)


if __name__ == "__main__":
    main()
