# Brand Logo Detection Sample (Python)

Python と OpenCV を使って、入力画像に含まれるブランドロゴを参照ロゴ画像から判別するサンプルです。

## 仕組み

このサンプルは、事前に用意したブランド別の参照ロゴ画像と入力画像を ORB 特徴量で比較します。

1. `reference_logos/<brand_name>/` 配下のロゴ画像から特徴点を抽出します。
2. 判別したい画像から特徴点を抽出します。
3. BFMatcher と Lowe's ratio test で良いマッチ数を数えます。
4. スコアが最も高く、最低マッチ数を超えたブランドを検出結果として返します。

> 注意: これはサンプル実装です。商用利用では、ロゴの変形・隠れ・照明条件・類似ロゴへの耐性を高めるため、学習済み物体検出モデルや画像埋め込み検索との併用を検討してください。

## セットアップ

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 参照ロゴ画像の配置

ブランド名ごとにサブディレクトリを作り、1 枚以上のロゴ画像を入れてください。

```text
examples/reference_logos/
  brand_a/
    logo_front.png
    logo_white_bg.png
  brand_b/
    logo.png
```

## 実行例

```bash
python -m src.logo_detector \
  --image ./examples/sample_image.jpg \
  --logos ./examples/reference_logos \
  --min-good-matches 12
```

出力例:

```json
{
  "detected": {
    "brand": "brand_a",
    "score": 0.1825,
    "good_matches": 23,
    "reference_image": "examples/reference_logos/brand_a/logo_front.png"
  },
  "candidates": [
    {
      "brand": "brand_a",
      "score": 0.1825,
      "good_matches": 23,
      "reference_image": "examples/reference_logos/brand_a/logo_front.png"
    }
  ]
}
```

## コードから使う例

```python
from src.logo_detector import BrandLogoDetector

detector = BrandLogoDetector.from_directory("examples/reference_logos")
result = detector.detect("examples/sample_image.jpg")

if result is None:
    print("ロゴを判別できませんでした")
else:
    print(f"brand={result.brand}, score={result.score}, matches={result.good_matches}")
```

## 調整ポイント

- `--min-good-matches`: 誤検出が多い場合は大きくし、検出漏れが多い場合は小さくします。
- `max_features`: 小さいロゴや複雑な画像では増やすと検出しやすくなる場合があります。
- 参照画像: 背景違い・色違い・角度違いを複数用意すると精度が上がりやすくなります。
