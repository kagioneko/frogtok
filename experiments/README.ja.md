# 実験: 🐸の活性は語彙づくりに効くか

[English](README.md)

FrogTok は BPE と同じく「よく並ぶ2つをくっつける」で語彙を作り、くっつける順番だけを
`出現回数 × exp(重み × 点数)` でずらします。点数は CSE-Frog 風の活性グラフで文章を読んだときの
「両端では大きく変わり、内側では変わらない」度合いです。ここでは、その点数が本当に役に立つかを確かめました。

## 比べた条件

同じ教材・同じ語彙数で、点数だけを差し替えます。

| 条件 | 点数 |
|---|---|
| A | なし（重み 0、BPE 寄り） |
| B | 🐸の活性（FrogTok） |
| C | 文字 2-gram の surprisal（単純な比較用） |
| D | B の値を候補どうしでシャッフル（対照） |

重みは 1・5・20。点数の尺度は 2通り（`std`: C を B と同じ標準偏差にそろえる / `rank`: 順位に直して外れ値を消す）。

## 測ったもの

1. **形態素境界 F1**（`compare.py`）: janome の形態素境界に対する、トークン境界の F1。
   トークンを細かく切るほど F1 は上がるので、**同じ「1トークンあたり文字数」に補間して比べる**（`analyze.py`）。
2. **下流 LM の BPB**（`bpb.py`）: トークナイザーごとに同じ小さな GRU を学習し、検証データの
   1バイトあたりのビット数を比べる。教材の文章量は全条件で同じ。

## 結果（青空文庫、30万字ずつ 3回分）

### 形態素境界 F1 の差（同じ文字数で比較、`rank`、3回分平均）

| | 1.8文字 | 1.7文字 | 1.6文字 |
|---|---|---|---|
| B − C（修正前） | −0.023 | −0.028 | −0.026 |
| B − D（修正前） | −0.009 | −0.013 | −0.016 |
| B − C（`end_policy='skip'`） | −0.021 | −0.024 | −0.023 |
| B − D（`end_policy='skip'`） | −0.001 | +0.003 | +0.003 |

### 文書末尾の欠陥

点数の式は、候補の右端が文書末尾のとき、右端の値に固定の 1 を使います。🐸の値は中央値が約 0.5 なので、
1 は大きな外れ値になります（2-gram は中央値 0.84 なので影響が小さい）。実測では🐸点数の上位 5000 候補の
99% が「文書末尾にしか出ない部分文字列」でした（全体では 0.7%）。`end_policy='skip'`（1.1.0）は末尾での出現を
数えません。修正すると「シャッフルより悪い」は消えましたが、2-gram には 3回分すべてで負けたままでした。

### 下流 LM の BPB（小さいほど良い）

GRU 1層（埋め込み 256・隠れ 512）、語彙 8192、LM 教材 100万字×4周、検証 10万字、seed 3つ。

| 条件 | BPB 平均 | A との差（seed 0/1/2） |
|---|---|---|
| C 2-gram rank w5 skip | 1.6749 | −0.010（−0.004/−0.012/−0.014） |
| C 2-gram rank w5 | 1.6760 | −0.009（−0.006/−0.015/−0.007） |
| B 🐸 std w1（FrogTok 標準） | 1.6824 | −0.003（−0.000/−0.001/−0.006） |
| B 🐸 std w1 skip | 1.6839 | −0.001（−0.001/−0.002/−0.001） |
| A なし | 1.6849 | 0 |
| B 🐸 rank w5 | 1.6879 | +0.003 |
| B 🐸 rank w5 skip | 1.6919 | +0.007 |
| D シャッフル rank w5 | 1.6975 | +0.013 |
| D シャッフル rank w5 skip | 1.6989 | +0.014 |

## 結論

- この教材・この評価では、🐸の活性による補正の効果は確認できませんでした。標準設定では BPE 寄りと同等、強めると悪化します。
- 修正前に「シャッフルより悪い」と見えた分は、🐸の性質ではなく文書末尾の扱いの欠陥でした。
- 単純な 2-gram surprisal による補正は、境界 F1 でも BPB でも 3回とも A を上回りました（BPB −0.010）。
- 規模は小さい（30万字の語彙づくり、100万字の GRU、3回分）。別の言語・大きな教材・別の LM では未確認です。
- 技術系の文章（作者自身の記事、7万字・1回分）では一度🐸が勝って見えましたが、青空文庫では再現しませんでした。

## 再現方法

教材は [tiny-lm-growth](https://github.com/kagioneko/tiny-lm-growth) の取得スクリプトで作ります
（夏目漱石・宮沢賢治・芥川竜之介の著作権の切れた 335作品）。教材と、そこから作った語彙はこのリポジトリに含めていません。

```bash
git clone https://github.com/kagioneko/tiny-lm-growth
cd tiny-lm-growth
python fetch_aozora.py && python corpus_aozora.py
(cd data/aozora && sha256sum -c ../../aozora_sha256.txt)
export FROGTOK_DATA=$PWD/data

cd /path/to/frogtok
pip install . janome          # BPB 試験には torch も必要
cd experiments
python compare.py --corpus aozora --slice 0 --train-chars 300000 --valid-chars 100000 \
  --vocab 8192 --weights 1,5,20 --transform rank --end skip --out results/aozora_skip_rank_s0_v8192.json
python analyze.py 'aozora_skip_rank_s?_v8192.json'
python bpb.py --epochs 4 --conds A:none:0,B:std:1,C:rank:5:skip --out results/bpb_aozora.json
```

`--slice` を 0・1・2 にすると 3回分になります。`--end one` は FrogTok 1.0.0 の扱いです。
実行環境: Python 3.12.3、NumPy 2.5.5、janome 0.5.2、PyTorch 2.13.0（CPU）。
