# OCR Model Assets

This folder contains the model assets needed for the two best OCR evaluation runs:

- PaddleOCR-VL 1.6 full-pipeline constrained run: `20260615T-paddleocr-vl-v1.6-full-pipeline-plain-250k-1024-chunked-1-2-4-8`
- Regular PaddleOCR PP-OCRv6 small rotation sweep run: `20260613T-paddleocr-v6-small-no-orientation-rotation-sweep-v2`

The regular PaddleOCR run used the PaddleOCR Python package version `3.7.0` with the `PP-OCRv6_small_det` and `PP-OCRv6_small_rec` model assets. It is a PP-OCRv6 model profile, not a PaddleOCR 1.6 package.

## Files

- `paddleocr-vl-1.6-full-snapshot.tar.gz`: full offline model bundle, including `PaddleOCR-VL-1.6-0.9B`, `PP-DocLayoutV3`, `PP-LCNet_x1_0_doc_ori`, and `UVDoc`.
- `download-paddleocr-vl-1.6.py`: downloader script for recreating the full snapshot.
- `paddleocr-v6-small-rotation-sweep-assets.tar.gz`: regular PaddleOCR PP-OCRv6 small detector/recognizer assets used by the 20260613 run.
- `download-paddleocr-v6-small-assets.py`: downloader script for recreating the regular PaddleOCR PP-OCRv6 small model cache.
- `paddleocr-v6-small-rotation-sweep-assets/`: unpacked copy of the regular PaddleOCR assets and run manifest.
- `SHA256SUMS.txt`: checksums for integrity verification.

## PaddleOCR-VL Full Snapshot Verification

The PaddleOCR-VL archive has been checked and contains the full local/offline snapshot:

```text
paddleocr-vl-1.6-full-snapshot/PaddleOCR-VL-1.6-0.9B
paddleocr-vl-1.6-full-snapshot/PP-DocLayoutV3
paddleocr-vl-1.6-full-snapshot/PP-LCNet_x1_0_doc_ori
paddleocr-vl-1.6-full-snapshot/UVDoc
paddleocr-vl-1.6-full-snapshot/bundle-manifest.json
```

## Verification

```bash
cd eval/reports/downloads/paddleocr-vl-1.6-model-assets
shasum -a 256 -c SHA256SUMS.txt
```

The regular PP-OCRv6 asset tarball also contains its own internal checksum file:

```bash
tar -xzf paddleocr-v6-small-rotation-sweep-assets.tar.gz
cd paddleocr-v6-small-rotation-sweep-assets
shasum -a 256 -c SHA256SUMS.txt
```

## Unpack PaddleOCR-VL

```bash
mkdir -p /Users/952657/Projects/receipt-lens-models/transformers
tar -xzf paddleocr-vl-1.6-full-snapshot.tar.gz -C /Users/952657/Projects/receipt-lens-models/transformers
```

## Unpack Regular PaddleOCR PP-OCRv6 Small

```bash
mkdir -p /Users/952657/Projects/receipt-lens-models/paddleocr/3.7.0/.paddlex
tar -xzf paddleocr-v6-small-rotation-sweep-assets.tar.gz
cp -R paddleocr-v6-small-rotation-sweep-assets/official_models /Users/952657/Projects/receipt-lens-models/paddleocr/3.7.0/.paddlex/
```

## Evaluation Profiles

PaddleOCR-VL snapshot:

```text
20260615T-paddleocr-vl-v1.6-full-pipeline-plain-250k-1024-chunked-1-2-4-8
```

Regular PaddleOCR PP-OCRv6 small assets:

```text
20260613T-paddleocr-v6-small-no-orientation-rotation-sweep-v2
```
