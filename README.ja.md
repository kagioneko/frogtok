# FrogTok 1.1.0 🐸

CSE-Frogの研究から派生した、可逆な研究用トークナイザーです。Python 3.9以上、NumPy 1.24以上。[English](README.md)

BPE と同じく「よく並ぶ2つをくっつける」で語彙を作り、くっつける順番だけを `出現回数 × exp(重み × 点数)` でずらします。
点数は CSE-Frog 風の活性グラフで文章を読んで求めます。

**位置づけ: より良いトークナイザーではなく、研究の記録です。** 日本語の文章で試したところ、活性による補正は BPE 寄りの
基準と比べて効果が確認できませんでした。単純な文字 2-gram の surprisal による補正のほうがわずかに良い結果でした
（下流 LM の BPB −0.010）。文書末尾の点数の欠陥も見つけて修正しました。数字と再現方法は [`experiments/`](experiments/README.ja.md) にあります。

## 利用方法

`pip install .` でインストールします。

```python
from frogtok import FrogTok
texts = ['こんにちは🐸', '人工知能を研究する', 'Hello frog!']
frog = FrogTok(vocab_size=4096).fit(texts)
frog.fit_frequency(texts)
ids = frog.encode('こんにちは、カエルです🐸', mode='frequency')
assert frog.decode(ids) == 'こんにちは、カエルです🐸'
frog.save('tokenizer.json')
```

語彙容量は目標値であり、実際の語彙数は `vocab_size` で確認してください。0〜255は基本バイトID。BOS/EOSは通常語彙外です。既存LMでは辞書・符号化方式・頻度表を固定してください。`dp` は最小トークン数、`greedy` は最長一致、`frequency` は頻度を考慮したDPです。頻度表は学習用データだけで作成します。

`fit_cached(texts, 'features.json', chunk=1000, steps=1)` は処理済み件数と総件数を返します。同じ教材・設定で繰り返すと再開し、完了時に辞書を形成します。信頼できるローカルキャッシュのみ使用し、同時書き込みは避けてください。キャッシュに認証はありません。

## 文書末尾の扱い（1.1.0）

`FrogTok(..., end_policy='one')`（標準）は 1.0.0 と同じで、文書末尾で終わる候補の右端の値に 1 を使います。このため
文書末尾の候補の点数が高くなりすぎます。`end_policy='skip'` は末尾での出現を数えません。既存の語彙を再現できるよう
標準は変えていません。詳しくは `RELEASE_NOTES.md` を参照してください。

## 研究結果と制約

- [`experiments/`](experiments/README.ja.md): 活性・2-gram surprisal・シャッフルした点数を、同じ1トークンあたり文字数での
  形態素境界 F1 と、下流 GRU の BPB で比べました（青空文庫。境界 F1 は語彙づくりの教材 3回分、BPB は教材 1つ・seed 3つ）。
- これまでの経緯（RC2）: 999,951文字、22,298文章、16,384語彙で旧辞書と完全一致、1,706件の完全復元。1.0.0 は RC2 から
  バージョン番号だけの変更です。頻度重視DPは短期GRUの9比較で改善しましたが、平均BPBではBPEが優位でした。
- 新規性、一般的な圧縮の優位、自然な会話能力、本番運用の安全性は主張しません。純 Python 実装で、大きな学習には多くのメモリが要ります。

## テスト

`python -m unittest discover -s tests`。第三者由来の教材と、それで学習した語彙は含めていません。

## ライセンス

CSE-Frog と同じ MIT です。`LICENSE` を参照してください。
