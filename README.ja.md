# FrogTok 1.1.0 🐸

CSE-Frogの研究から派生した、独立型・可逆トークナイザーです。Python 3.9以上、NumPy 1.24以上。標準は疎グラフによる活性特徴量と高速語彙形成です。活性機構は選択式です。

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

RC2の最終試験では999,951文字、22,298文章、16,384語彙、旧辞書との完全一致、1,706件の完全復元を確認しました。正式版での100万文字再学習の新規実測ではありません。頻度重視DPは短期GRUの9比較で改善しましたが、平均BPBではBPEが優位でした。活性機構固有の効果、自然会話能力、公式CSE-Frogとの完全同値性、新規性は未確立です。

完全研究版は `python -m unittest discover -s tests` で検証できます。GitHub向け候補には第三者由来の教材・辞書を含めていません。再配布条件と公開ライセンスは未確定です。
