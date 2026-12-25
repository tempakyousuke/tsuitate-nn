# rnad/ — DeepNash（R-NaD）路線の学習

設計は tsuitate-bot の `docs/rl-deepnash-design.md`。環境・観測エンコード・行動マスクは
tsuitate-bot 側（Rust）にあり、ここからは PyO3 の拡張 `tsuitate_rl` 経由で呼ぶ。

## 準備

```sh
# tsuitate_rl（tsuitate-bot/rl-env）をこの venv へ入れる。tsuitate-bot の src/rl を変えたら再実行
.venv/bin/python -m pip install maturin
VIRTUAL_ENV=$PWD/.venv .venv/bin/maturin develop --release -m ../tsuitate-bot/rl-env/Cargo.toml
```

## M2a: 行動クローニング（配管の検証）

```sh
.venv/bin/python rnad/fetch_records.py --runs 30          # 日次 Mine tsume の記録 → data/rl_records/
.venv/bin/python rnad/train_bc.py --out out_rnad/bc      # 学習（MPS で 1エポック約3分）
.venv/bin/python rnad/export_weights.py out_rnad/bc/checkpoint.pt out_rnad/bc/policy.bin
# tsuitate-bot 側で対戦
ARENA_MATCH_SEED=20260927 cargo run --release --bin arena -- 100 "rl_policy:<policy.bin の絶対パス>" heuristic
```

## M2b: R-NaD（自己対局）

```sh
.venv/bin/python rnad/tests/test_rnad.py                       # 参照実装（OpenSpiel の JAX 版）との一致
.venv/bin/python rnad/train_rnad.py --init out_rnad/bc/checkpoint.pt --out out_rnad/rnad_bc
```

- `rnad.py`: R-NaD 本体。OpenSpiel の rnad.py（削除直前の d1dcdf5）の移植で、**損失と勾配が参照と
  一致する**ことを `tests/` のフィクスチャ（参照実装で乱数入力から計算した npz）で検査する。
  行動数が 11,259 あるので、参照が作る [A] 次元の Q ベクトルは作らず、アドバンテージを
  ステップごとのスカラーへ分解して持つ（数学的に同じ）
- `train_rnad.py`: 1回の更新 = バッチ数ぶんの局を最後まで自己対局 → 1ステップ。進み具合は
  **錨（既定は模倣学習のネット）との直接対戦の勝率**で測る。`<out>/log.jsonl` に更新・評価ごとの記録、
  `policy_<step>.bin` はターゲットネットの Rust 用の重み（CI の arena で測れる）
- BatchNorm は常に eval モード（初期化したネットの統計に固定）

| ファイル | 中身 |
| --- | --- |
| `model.py` | 方策・価値ネット（ResNet。方策 [139,9,9]、価値 tanh）。**層を変えたら tsuitate-bot の `src/rl/policy_net.rs` と `export_weights.py` も直す** |
| `train_bc.py` | 記録を真似る教師あり学習。局単位で学習/検証を分ける |
| `export_weights.py` | Rust 推論用の重み（`TSRLPV01` 形式、BatchNorm は畳み込みへ畳み込む）。`--tiny --test-vector` で tsuitate-bot のテスト用フィクスチャを作る |
| `widen_planes.py` | checkpoint の入力プレーンを広げる（v1 → v2）・v3 以降の組を足す（`--opp-hand-planes` / `--opp-foul-planes` / `--king-foul-planes` / v5 の `--lost-fresh-planes` / `--lost-role-planes` / `--cap-role-planes` / `--pawn-file-planes` / v6 の `--king-tight-planes` / `--check-clock-planes` / `--checker-memo-planes` / `--own-attack-planes` / `--king-line-planes` / `--opp-count-planes` / `--exposed-planes` / v7 の `--ray-hit-planes`）。足した列は 0 で、元と同じ関数のまま。R-NaD・MMD の checkpoint を読める（下の「入力プレーン」） |
| `deepen_blocks.py` | checkpoint の幹に残差ブロックを足して深くする（`--blocks 10 [--at end\|spread]`）。足したブロックは2つ目の BatchNorm の γ・β が 0 で恒等写像から始まるので、元と同じ関数のまま続けられる。Adam の状態は番号を付け替え、足した param は exp_avg 0・exp_avg_sq は隣の既存ブロックの写し。出力は新しい `--out` に `checkpoint.pt` として置いて同じ引数で再開する（元の `--out` の `extra_ema.pt` などは元の形のまま） |
| `fetch_records.py` | GitHub Actions の対局記録を取る |
| `league.py` | リーグ学習の相手の選び方（負けやすい相手ほど多く当てる） |
| `guard.py` | 防御特化（玉の周りの固め）の監視値の集計 |
| `shaping.py` | 報酬の整形（局の信号 `VecEnv.signals()` の差分 × 重みを報酬へ足す。plain / potential・負けるまでの長さ）と、信号の監視値の集計（下の「相手を固定してゼロから学習する」） |
| `signal_report.py` | 学習ログの `signals` から、学習曲線（得点と主な信号を更新の窓ごとに）と、勝ち局と負け局を分ける信号の表（`--split`）を出す |
| `ladder_eval.py` | ハンデの梯子（`<相手>@<ε>`）で run の書き出しを測り、ε50（得点が 0.5 になる ε）を出す。勝ちが出る前から同じ相手への近さを追う |
| `speedlab.py` | 学習の速さの比較: 固定パネル（`panel`）で run の書き出しを測り（`eval`、局ごとに鍵を決めた共通乱数）、腕ごとの学習曲線と対照とのペア差をまとめる（`report`）。締まりの効果を除いて比べるには `eval --decode greedy\|temp:<T>`（記録名 `<which>@greedy` など）、途中から始めた run の起点の書き出しは `export-ck`、起点を何度で指すと締まった腕にそろうかは `temp-match`（`--seed` を変えると別の局になる。パネルの評価の乱数は学習中のパネルの記録と対にするため変えない） |
| `input_ab.py` | 入力プレーンの A/B を小さい自己対局（32ch×3・1更新 64局・乱数初期化・序盤は定跡を 100% 強制）で比べる: `run` は 腕（入力の版 `v1`〜`v7` か `--arm 名前='引数'`）× seed を `--jobs` 本ずつ回し（途中で止めても続きから。`--time-limit` で止める・`--only 腕:seed,...` でその組だけ）、`status` は進み具合の表、`pending` はまだ届いていない本数、`depend` は書き出した重みが入力の組をどれだけ読んでいるか（組を 0 にしたときの方策の変化）。tsuitate-bot の `input-ab.yml` が CI で使う（対局と集計はあちらの `scripts/ci/input_ab.py`、読み方は `docs/rl-input-ab.md`）。テストは `tests/test_input_ab.py` |
| `log_windows.py` | 学習ログ（log.jsonl）の見張りの値（エントロピー・π>0.999 の割合・手数・反則・磁石への KL など）を step の窓ごとに平均して並べる。MMD の中止の門の形の指標はこの 100更新の窓の平均で見る（中央値は締まりを小さく見せる） |
| `openings.py` | 序盤の強制の定跡ブック（tsuitate-bot の `joseki.json` の形式）の読み込み・系統ごとの重み・env へ渡す引数・ログの監視値（`train_rnad.py --open-book`） |
| `opening_eval.py` | 序盤の多様さ（`entropy`: 初期局面の方策・最初の k 手の並びのエントロピー）と、序盤を強制した対局（`robust`: 相手 / 自分 / 両者の序盤を定跡に強制したときの得点・接触の前の反則を系統ごとに） |
| `gradsnr.py` | 学習なしの診断: 変種（クリップ・1/μ の上限・PG）ごとの局ごとの勾配の分散・期待勾配・雑音のスケール |
| `critic.py` | 方策とは別に持つ価値ネット（観測だけ / 観測＋真実の相手駒 / ＋相手の直近の観測）。学習で A を計算するためだけに使う（`--critic`、`truth_critic.py`） |
| `truth_critic.py` | 真実の盤面も見る価値ネット（学習時だけの critic）を MMD の A に使う前の見切り: 方策を固定した自己対局で critic だけを学習し、元の V・観測だけの対照と、結果の予測の二乗誤差と方策の勾配の有効 SNR を比べて合否を出す（checkpoint から再開できる） |
| `bench_update.py` | 1更新の壁時計（従来 / `--packed` / 連続 / `--pipeline`）と、packed の勾配の一致。`--collect-arms` / `--update-arms` で `--fast-collect` / `--device-batch` / `--fused` を同じ batch・同じ乱数のペアで測り、結果がビット単位で同じかも出す（`--step` で α を選ぶ・`--precision`）。更新の腕・`--mmd-arms` に `+compile` を付けると `torch.compile` の腕（勾配・ログの値の相対誤差とウォームアップの秒も出す。mode は `--compile`、ループは `--loop-compile`） |
| `distill.py` | 方策ネットを小さいネットへ蒸留する（CPU の代理 P2 の出発点） |
| `toy_kuhn.py` | クーンポーカーで R-NaD の変種の偏りを厳密な NashConv で見る |
| `stage_log.py` | 学習ログ（log.jsonl）だけでの事前確認: α<1 / α=1 ごとの1更新の秒と律速、錨への勝率の段階内の形と段階の平らさ g（Δm を縮めるかの判断）、`--out-dir` で区切りでの停止の時間とループの外の雑費 |
| `stage_profile.py` | 1つの段階の中の書き出しの KL の曲線（段階の頭の書き出しからの KL と隣どうしの KL）と、段階内の収束時間 T_r のあてはめ |
| `kl_versions.py` | 凍結版どうしの方策の KL・全変動距離・最善手の一致率を共通の局面の上で総当たりに測る（Δm ごとの1段階の動き） |
| `proto/speed2/` | 「さらに速くする」の試作と検算（収集・更新のビット一致の高速化、段階の見張りの差分など。学習には使わない。回し方は中の README.md） |

### 結果（2026-09-27、64ch×6ブロック、4,800局・53万試行、3エポック）

- 検証局（240局・2.6万試行、棋譜の署名でまとめて分割）: 教師の手の的中率 **50.0%**
  （マスク内一様なら 1.5%）、反則だった試行に限ると 37.8%、交差エントロピー 1.92。
  価値の MSE 0.937（常に0と答えると 1.0 前後）
- arena（`ARENA_MATCH_SEED=20260927`、100局）: **vs heuristic 100勝0敗**、反則/局 0.99（heuristic 9.76）、
  思考 平均 20ms
- arena（同 seed、100局）: **vs estimator_v6 73勝27敗（73.0%±8.7）**、反則/局 5.81（v6 8.40）、
  思考 平均 21ms（v6 1,418ms）。**手元の実測で、マシンに他の負荷があった**（v6 は壁時計で思考を
  打ち切るので、負荷で弱く出た可能性がある）。正式な計測は CI の arena で取り直す

## 学習の速さの実験（tsuitate-bot の `docs/rl-learning-speed.md`）

どれも**既定は従来と同じ**（付けなければ本線の学習は変わらない）。測り方・結果・GPU での手順は tsuitate-bot の doc。

| フラグ | 中身 |
| --- | --- |
| `--packed` | 方策の計算を合法手に詰めて行う（数式は同じ。`tests/test_packed.py`）。重み 0 の正則化ネットの順伝播は常に省く |
| `--pipeline` | 自己対局を別スレッド・別 CUDA ストリームで集め、更新と重ねる（1更新遅れの方策。ボーナスなし・補助ヘッドなしの設定。`--guard` / `--speed` / `--nyugyoku` / `--aux-truth` / `--league-device gpu` と併用すると止まる。自己対局だけなら `--shape` とは使える（リーグと `--shape` の併用は止まる。`tests/test_shape_forced.py`）。`--league`（`--league-device rust`）とは使える: リーグの局も同じスレッドで集め、相手の配分はその batch を使う step の乱数で決める。`tests/test_mmd.py` の T15） |
| `--compact-legal` | batch の合法手のマスクを添字で持つ（768局で 0.79GB → 11MB。`--pipeline` のメモリ対策） |
| `--fast-collect py\|rust` | 自己対局の収集の CPU の仕事を減らす（**batch はビット単位で同じ**。`tests/test_fast_collect.py`）。py は Python だけ（生きている局の行を1回だけ抜く・観測を fp16 で送る・合法手の添字を1回だけ作る）、rust は加えて Rust 側で生きている局だけを観測する（`VecEnv.observe_alive_f16_csr`。tsuitate-bot の rl-env を `maturin develop` で作り直す）。`--compact-legal` と一緒に使い、`--league-device gpu`・入玉ボーナス・補助ヘッドとは使えない |
| `--device-batch` | batch を更新の頭で1回だけ GPU へ送り、チャンクごとの転送と同期をなくす（**結果はビット単位で同じ**。`tests/test_fast_update.py`）。`--packed --compact-legal` と一緒に使う。GPU のメモリを batch あたり約1GB 使う |
| `--fused` | 1回目（勾配なし）の現在のネットの順伝播を2回目へまとめる（決定点あたり順伝播1回分が減る。チャンクを後ろから回して v-trace をチャンクごとに進め、勾配はチャンクごとに取っておいて従来と同じ順に足すので**結果はビット単位で同じ**）。`--league-device gpu` とは使えない。GPU のメモリを約130MB 使う。v-trace は CPU でチャンクごとに進めるので、`--device-batch` と併用してもチャンクごとに1回の同期は残る |
| `--compile default\|max-autotune-no-cudagraphs` | 更新（学習の順伝播・逆伝播）のネットを `torch.compile` する（既定 `off`。`rnad.compiled`）。R-NaD と `--algo mmd` の両方に効き、`--packed` / `--fused` / `--device-batch` / `--pipeline` / `--precision` と一緒に使える。**自己対局の推論は compile しない**（終局で batch の形が変わるので作り直しが続く）。行の数をチャンクの 1/4 の倍数に 0 で切り上げて形を4つに固定し、版は「形 × 勾配の扱い3通り」の最大12個ずつを最初に通ったときに作る（最初の数更新が遅い）。**結果はビット単位では同じでない**（BN・ReLU の融合で足し順が変わる。勾配の相対誤差 1e-6 程度。`tests/test_compile.py`）。checkpoint には残らないので再開のたびに付ける |
| `--inv-mu-cap K` / `--neurd-clip C` | v-trace の s の 1/μ の上限 / NeuRD のクリップ（まれな手のスパイクを取る） |
| `--policy-loss pg` | NeuRD の押し出しに π を掛ける（ソフトマックス方策勾配） |
| `--c-vtrace` / `--c-ply 時刻:λ` | v-trace の c（λ-return）/ 終盤だけ λ |
| `--target-avg` / `--adam-b1` / `--reuse` | ターゲットの平均化係数 / Adam の β1 / 1つの batch で複数回更新 |
| `--lr-sched cos:<割合>` / `--lr-warmup N` | 段階の中の学習率の余弦 / 最初の N 更新の線形の立ち上げ |
| `--reset-adam` | 再開時に Adam の状態を捨てる（**途中から更新の式を変える A/B は両腕に付ける**。2次モーメントが古い勾配を何千更新も覚えている） |
| `--reseed` | 再開時に checkpoint の乱数状態を使わず `--seed` で作り直す（同じ checkpoint から seed だけ変えた複製の対照） |
| `--extra-ema 係数,...` / `--tail-avg` / `--export-current` | 学習に使わない追加の平均・段階の後半の一様な平均・現在のネットを書き出す |
| `--panel <panel.json>` | 学習ループの中で固定パネルを測り `panel_eval.jsonl` へ（`speedlab.py report` の入力と同じ形） |
| `--planes` / `--threads` | `--init none` の入力のプレーン数 / torch のスレッド数 |

## 入力プレーン（エンコーダ v3 / v4 / v5 / v6 / v7 / v8 / v9 / v10 / v11、tsuitate-bot の `docs/rl-deepnash-design.md`「エンコーダ v3」）

v2（91枚）の後ろに観測と自分側だけで決まる事実を足した 101枚（v3）・102枚（v4）・124枚（v5）・142枚（v6）・150枚（v7）・171枚（v8）・176枚（v9）・202枚（v10）・243枚（v11）。**組ごとに別のフラグ**で使うかを
選べるので、効果を組ごとに測れる（既定は付けない = v2 のまま）。プレーン数は選んだ組が入る最小の版になる:

| フラグ | 組 | 中身 |
| --- | --- | --- |
| `--opp-hand-planes` | `opp_hand`（7枚） | 相手の持ち駒の上界（駒種別。取られた自駒の数で抑える） |
| `--opp-foul-planes` | `opp_fouls`（3枚） | 相手の反則の時系列（直前の手番 / 王手を受けていた手番 / 受けていない手番） |
| `--king-foul-planes` | `king_fouls`（1枚、v4） | 自玉の移動で反則したマス（鮮度は反則した手数から。その後に玉がそこへ移動できたら消える） |
| `--lost-fresh-planes` | `lost_fresh`（7枚、v5） | 取られた駒種ごとの、最後に取られた手数からの鮮度（全面。相手がその駒種をまだ持っていそうかの目安） |
| `--lost-role-planes` | `lost_roles`（7枚、v5） | 取られた駒種ごとのマス（回数で、薄れない。v1 の取られたマスは駒種を持たない） |
| `--cap-role-planes` | `cap_roles`（7枚、v5） | 取った駒種ごとのマス（回数で、薄れない。v1 の取った駒種のプレーンは1手ごとに薄れ、同じマスの2回目で上書きされる） |
| `--pawn-file-planes` | `pawn_files`（1枚、v5） | 相手の歩を取った筋（筋の全マスに回数、薄れない。相手がその筋に歩を打てる = 歩が切れているかの勘定） |
| `--king-tight-planes` | `king_tight`（1枚、v6） | 相手玉がいうるマスの締めた版（相手の駒取り・王手・動いていたと分かった駒の手では広げない）。**元の候補（v2 の 89番）は読まなくなる**（下） |
| `--check-clock-planes` | `check_clock`（6枚、v6） | 王手からの手数（全面）: 王手をかけた / 受けたことがあるか・最後の王手からの相手の手数・そのうち応手でも駒取りでも王手でもない手（手数は 12 で 1） |
| `--checker-memo-planes` | `checker_memo`（1枚、v6） | 取らずに逃げた王手駒がいたかもしれないマス（値は 鮮度 ÷ 王手の時点の候補数） |
| `--own-attack-planes` | `own_attacks`（2枚、v6） | 自駒の利き（確実な利き = 隣接と桂の跳びの枚数 / 遮られうる利き = 飛び駒の 2マス目以降の枚数。3枚で 1） |
| `--king-line-planes` | `king_lines`（2枚、v6） | 自玉の筋（8方向に最初の自駒の手前までのマス / その最初の自駒で、先に自駒でないマスが続くもの = ピンされうる駒） |
| `--exposed-planes` | `exposed`（2枚、v6） | 相手に位置が伝わっている自駒: 駒を取ったまま動いていない自駒 / 王手をかけた手で動かしたまま動いていない自駒（値はその手からの鮮度）。相手は「自分の駒を取られたマス」と「王手を受けたこと」を審判から知らされる。v1 の取ったマスの鮮度は、取った駒がその後動いたかを持たない |
| `--ray-hit-planes` | `ray_hits`（8枚、v7） | 飛び駒の線の先の確定駒: 正規化した8方向ごと（行動の方向と同じ並び）に、自分の飛・角・香・竜・馬のマスへ、自駒の手前まで辿って最初に当たる「相手の駒がいると確定したマス」（v2 の 86番と同じ集合）までの距離を (9 − 距離) / 8 で。方策の行動は移動元のマスに付くので、取る先の情報を幹で運ばなくても遠い取りが読める（幹の実効受容野は飛車 6〜7マス・角 4〜5マスまでだった。tsuitate-bot の設計 doc の v7） |
| `--drop-foul-planes` | `drop_fouls`（2枚、v8） | 歩以外の打ちの反則の打ち先（今の手番 = 1 / 過去の手番 = 鮮度）。v1 の反則の組は打ち先を駒種7つに分けて持つが、歩以外の打ちが反則になる原因（打ち先に相手の駒がいる / 王手中に王手を防いでいない）はマスだけで決まり、駒種が意味を持つのは打ち歩詰めのある歩だけなので、歩以外の6駒種を1枚にまとめた。**v1 の歩以外の打ち先 12枚（44〜49番・54〜59番）は読まなくなる**（歩の打ち先 43番・53番は読む。下） |
| `--king-tight4-planes` | `king_tight4`（1枚、v8） | 相手玉がいうるマスの締めた版に規則 4（今の手番の反則で埋まったと分かったマスから直前の相手の1手を計算し直す。tsuitate-bot の `KingCandidatesTight` の規則 1〜4。規則は名指しで固定してあり、後から規則が増えても 152番の中身は変わらない）を足したもの。124番の部分集合。v6 の `king_tight` は学習済みのネットが規則 1〜3 で読んでいるので変えず、別の1枚にした。**124番と 89番は読まなくなる**（既存の checkpoint に足すと、読んでいた方の列を 152番へ移す） |
| `--home-knight-planes` | `home_knights`（4枚、v8） | 相手の初期配置の桂の居場所: 2一の桂・8一の桂がいうる枠 {2一, 1三, 3三, 2五, 4五} / {8一, 9三, 7三, 8五, 6五} の中のマス（153・154番）と、それぞれが枠を出たか自分が取ったかもしれないか（155・156番、全面）。枠を出るには 1七・3七・5七 / 9七・7七・5七 へ跳ぶしかなく、跳んだ先に自駒がいれば駒を取られたと観測に出るので、そこが自駒で塞がっていれば枠の中にいると決まる。1三・3三（9三・7三）の歩が前へ出るまで桂がそこへ跳べないことも追う（tsuitate-bot の `rl::home_knight`） |
| `--opp-board-planes` | `opp_board`（14枚、v8） | 相手の盤上の駒数（駒種別・成りは戻す・全面、÷その駒種の総数）: 157〜163番 = 下界 = 保有数 − 持ち駒の上界、164〜170番 = 上界 = 保有数 − 持ち駒の下界。持ち駒の下界は駒種ごとに「取られたら +1、相手が駒を取らない手を指したら −1（0 で止める）」（駒を取った手は打ちではないので、取られた駒はその後の駒を取らない手の数までしか打たれていない）。下界は既存の保有数（v1）と持ち駒の上界（`opp_hand`）の差で作れるが、ネットが作っているかは別なので明示する。履歴が欠けたら下界 0・上界は保有数 |
| `--checkers8-planes` | `checkers8`（1枚、v9） | 王手駒がいうるマス（値 1/候補数）を行動マスクの版 8 で固定した推論（自駒の遮り・相手が持ちうる駒種・開き王手の元のマスの否定）で作ったもの。v2 の 88番（版 2 の推論）の部分集合。**88番は読まなくなる**（既存の checkpoint に足すと 88番の列を 171番へ移す） |
| `--checker-memo8-planes` | `checker_memo8`（1枚、v9） | 取らずに逃げた王手駒がいたかもしれないマスを、王手の時点の自駒と持ち駒から版 8 の推論の候補で作ったもの。v6 の 131番の部分集合。**131番は読まなくなる**（読んでいた checkpoint に足すと列を 172番へ移す） |
| `--king-tight6-planes` | `king_tight6`（1枚、v9） | 相手玉がいうるマスの締めた版の規則 1〜6（規則 5 = 居ると分かっている駒を王手の読みに使う、規則 6 = 自分の飛び駒が通り抜けたマスに玉はいない。名指しで固定）。152番の部分集合。**152番・124番・89番は読まなくなる**（読んでいた方の列を 173番へ移す） |
| `--hand-total-planes` | `hand_total`（2枚、v9） | 相手の持ち駒の合計の [下界, 上界]（全面、÷20 で 1 に張り付く）。下界は「取られたら +1、相手が駒を取らない手を指したら −1」を合計で数える（1手で打てるのは1枚なので、駒種ごとの下界の和以上。自己対局で決定点の 17% で和より高い）。上界は駒種ごとの上界の和 |
| `--king-free-planes` | `king_free`（1枚、v10） | 相手玉がいないと最後に確かめてからの鮮度。自分の手番の頭ごとに締めた相手玉の候補（規則 1〜9、名指しで固定）の外だったマスを記録し、0.95^(その時点からの相手の手数)。今の候補の外は 1、一度も外になっていないマスは 0。玉の候補は健全さのため相手が指すたびに 1マス広がり、一度外になったマスの情報が消えるのを残す（自己対局で、王手前に 9手以内に確かめたマスへの利きが王手になるのは 0.5〜0.8%、一度も確かめていないマスは 12.9%）。何も置き換えない |
| `--opp-seq-planes` | `opp_seq`（24枚、v10） | 相手の直近 8手の種類（全面）。k 手前（0 が直前）ごとに [駒を取った, 王手をかけた, その手番の反則数 ÷ 3]。手がまだ無い枠は 0 |
| `--king-tight9-planes` | `king_tight9`（1枚、v10） | 相手玉がいうるマスの締めた版の規則 1〜9（規則 7 = 玉が動いたなら玉のほかは動いていないので空と分かったマスは空のまま、規則 8 = 打ち歩詰めのありえない歩打ちの反則も占有の証拠、規則 9 = 通り抜けたマスに合駒は入っていない。名指しで固定）。173番の部分集合。**173番・152番・124番・89番は読まなくなる**（読んでいた方の列を 201番へ移す） |
| `--move-foul-planes` | `move_fouls`（36枚、v11） | 過去の手番の盤上の駒の移動の反則を**移動元のマス**に向きごとに。組は [王手中でない手番, 王手中の手番] × [向き8つの鮮度（0.95^手数）, 向き8つの距離 ÷ 8, 桂の2方向の鮮度]。同じ移動元・組・向きで複数の距離を反則していたら最も近い距離。反則した駒が動いた・取られたら消す。v1 の過去の反則（移動元・移動先を別々の面に重ねる）と違い、どの手を反則したかが分かる。何も置き換えない |
| `--carried-block-planes` | `carried_block`（1枚、v11） | 持ち越した遮り。原因が「間に相手の駒がいる」に絞れた飛び駒の反則の間のマスに 1/マス数 × 鮮度（手番をまたぐ `D_BLOCK`）。王手中の反則は、同じ手番の受理手が移動先の駒を取り、その駒が自玉に確かに利いていたときだけ（両王手は除けない）。自駒がその間のマスに止まった・通り抜けたら消す。ただし反則と同じ手番の受理手なら、相手はまだ指していないので空と分かったマスだけを除き、残りのマス数で付け直す（間のマスで駒を取った・残りが無くなったなら消す）。何も置き換えない |
| `--empty-fresh-planes` | `empty_fresh`（1枚、v11） | 空と確かめたマスの鮮度。自分の着手が受理されるたびに、直前に自駒がいた・通り抜けた・着地したマスを記録し、0.95^(それからの相手の手数)。いま自駒がいるマスは 1、一度も確かめていないマスは 0。自駒が取られた・相手の駒がいると確定したら 0 に戻す。何も置き換えない |
| `--seen-fresh-planes` | `seen_fresh`（1枚、v11） | 相手の駒を最後に見たマスの鮮度。自駒を取られたマスと、反則から相手の駒がいると確定したマス（86番は今の手番の分だけ）に 0.95^手数。後で自駒がいた・通り抜けた・着地したら消す。何も置き換えない |
| `--check-resolve-planes` | `check_resolve`（2枚、v11） | 王手が消える見込み（王手中だけ）。王手駒の候補（171番と同じ集合）を同じ重みで平均した、[玉以外の駒がそのマスへ行けば王手が消える割合, 候補が自玉の隣か桂の位置にある割合（全面）]。何も置き換えない |
| `--opp-count-planes` | `opp_counts`（4枚、v6） | 相手の手数の合計（全面）: 王手をかけてきた手（÷20）・駒を取ってきた手（÷30）・王手をかけながら駒を取ってきた手（÷10）・指した手（÷100）。指した手から王手と駒取りを引けば、行き先の手掛かりが無い手の数になる |

**締めた相手玉の候補は、元の候補の代わりに読む**（2026-11-23）: 元の候補（89番）は締めた版を含む広い集合で、締めた版が
ある限り相手玉の位置について新しい情報を持たない。残すと、同じ値の手番で勾配を分け合い、既存のネットを広げたときは
89番に付いた重みが残って締めた版へ移りにくい。そこで `--king-tight-planes` を付けたネットは 89番を読まない
（`config["drop"] = ["king_wide"]`。入力を 0 にするので stem のその列は 0 のまま、書き出した重みでも 0）。

- **観測の並びは変えない**（Rust 側は 89番も 124番も書く）。89番を読むネット（v2〜v5 の相手・錨・パネル）は同じ観測を
  そのまま読める。`config["drop"]` の無いネット・`pad_planes` が作る「入る組を全部読む」ネットは 89番を読む
- **既存の checkpoint に足すとき**（`widen_planes.py` / `train_rnad.py` の読み込み）は、89番の列の重みと Adam の状態を
  124番へ移す。広げた直後は「元の候補の代わりに締めた候補を読む」ネットで、この組だけは元と同じ関数にならない。
  既存のネットの 89番に締めた候補を流し込むだけなら強さは変わらなかった（学習なしの対局 2,000局で rl_scratch5_v2 51.1%±2.2、
  rl_mmdhandex_v2 47.9%±2.2）ので、出発点としては中立
- テスト: `tests/test_extra_planes.py` の `check_replace`

**歩以外の打ちの反則をまとめた組も、元の駒種別のプレーンの代わりに読む**（2026-11-30）: `--drop-foul-planes` を付けたネットは
v1 の歩以外の打ち先（今の手番 44〜49番・過去の手番 54〜59番）を読まない（`config["drop"] = ["drop_roles", "past_drop_roles"]`）。
既存の checkpoint に足すときは、6列の平均を 150番（今の手番）・151番（過去の手番）へ移す（Adam の状態も平均）。どれか1駒種の
打ちの反則への応答の平均から始まるので、元と同じ関数にはならない。テスト: `check_replace_drop_fouls`

**v9 の新しい推論の版（`checkers8` / `checker_memo8` / `king_tight6`）も元のプレーンの代わりに読む**（2026-12-11）: `config["drop"]` は
それぞれ `checkers_v2`（88番）/ `checker_memo_v6`（131番）/ `king_tight4_v8`・`king_tight_v6`・`king_wide`（152・124・89番）。
既存の checkpoint に足すと、元のネットが読んでいた列の重みと Adam の状態を新しい列へ移し、広げた直後は元と同じ関数（新しい推論の
値で元の重みを読む）。テスト: `check_replace_v9`

**v10 の規則 1〜9 の玉の候補（`king_tight9`）も同じ**（2026-12-14）: `config["drop"]` は `king_tight6_v9`・`king_tight4_v8`・
`king_tight_v6`・`king_wide`（173・152・124・89番）。v9 の checkpoint に足すと 173番の列を 201番へ移す。テスト: `check_replace_v10`

**v6 は 1組ずつ効きを確かめずにまとめて足す**（2026-11-23。安く作れて真実と矛盾しない入力をまとめて入れ、版ごとに 1回だけ
確かめる。定義と学習なしの検査の結果は tsuitate-bot の設計 doc の v6）。どの組が読まれたかは、学習後に
`input_ab.py depend`（組を 0 にしたときの方策の変化）で見る。

ゼロから学習し直すときに全部入れるなら（`--init none`。142枚になる。v5 までなら最後の 2行を外して 124枚）:

    --opp-hand-planes --opp-foul-planes --king-foul-planes \
    --lost-fresh-planes --lost-role-planes --cap-role-planes --pawn-file-planes \
    --king-tight-planes --check-clock-planes --checker-memo-planes --own-attack-planes --king-line-planes \
    --opp-count-planes --exposed-planes

- `train_rnad.py` に付けると、v2 以降の checkpoint（`out/checkpoint.pt` の再開でも `--init` でも）を読み込み時に組が入る版へ広げる
  （v3 の実験の checkpoint に `--king-foul-planes` を足せば 102枚、v5 の組を足せば 124枚、v6 の組を足せば 142枚になる）。
  足した列は 0 なので元と同じ関数から始まる（Adam の 2次モーメントは使っている列の平均で入れ直す）
- 一度足した組は以後の再開でも同じフラグを付ける（付け忘れると止まる。組は外せない）。後から組を足すのはフラグを足すだけ
- 使わない組はネットが入力を 0 にしてから読む（`config["extras"]`）ので、stem のその列は 0 のまま動かず、書き出した重みでも 0。
  Rust 側は観測を全部書くだけで、組の選び方を知らなくてよい。錨・リーグ・パネルの前の版（v1〜v4）のネットは観測の先頭だけを読む
- 同じことを学習の外で行うなら `widen_planes.py <元> <出力> --opp-hand-planes`（v3 の checkpoint に組を足すときも同じ）
- 検査は `tests/test_extra_planes.py`（tsuitate_rl が入っていれば Rust 側の組の並びとも照合する）

学習ログには `lr`（実際の学習率）と、方策の固まり方の見張り `pi_top_mean` / `pi_top_gt_0999` / `entropy_mean` が出る。

## MMD 学習器（Ataraxos 型、`--algo mmd`）

`--algo mmd` で更新を R-NaD から **Ataraxos（Stratego）型**に替える（`mmd.py`。既定は R-NaD のまま）。
設計・根拠・計測と 3070 での A/B の手順は tsuitate-bot の `docs/rl-learning-speed.md` 10節。

- 損失は PPO の比クリップ ＋ 近い方策への逆KL ＋ 磁石への逆KL × 温度 ＋ 価値の MSE。**1/μ がどこにも無い**
  （R-NaD の勾配の雑音の 99.6〜99.9% は v-trace の s = (G − v)/μ）
- アドバンテージは手番側ごとの GAE（λ_A 0.5）、価値の目標は TD(λ 0.8)。どちらも収集時の価値（`collect(actor_extras=True)` の
  `v_actor`）で作る。反則で同じ側が続く手番も、`v_trace_scalars` を η=0・π=μ=1・c=λ で呼べばそのまま扱える
- 学習に使う行は既定で **|A| に比例した確率の間引き（pps、割合 0.5）**。重み s̄/p で戻すので期待値は全行と同じ
  （Ataraxos どおりの「|A| の 75%点以上だけ」はクーンで固定点を均衡から外すので、`--mmd-preset ataraxos` の腕に残す）
- 1回の収集を 4 歩の Adam に分ける（行を無作為に並べて4等分）。段階（Δm）は無く、**磁石は既定でターゲット（現在のネットの
  EMA = 動く磁石）、温度は 0.05 固定**。設計の初版の「固定の磁石 ＋ 温度を下げる」形（`--mmd-preset mixinit`）は、クーンで
  R-NaD の約8倍遅く、代理 P2 で自己対局が短い詰みの筋に固まった（tsuitate-bot の docs 10.4）。**この既定（温度 0.05・磁石 = 書き出しの
  EMA）は 3070 の A/B（本線の 108,000 から）で 400更新のうちに方策が締まって中止の門に触れ、棄却した**。current の伸びは自分の系列に集中した
  （tsuitate-bot の docs 10.7。再挑戦するなら温度 0.2・別のゆっくりした磁石 `--mmd-magnet-avg 0.0003` で1回だけ。いつ回すかの条件は 10.7）
- `--pipeline` ではクリップと KL の中心を更新の頭の方策にし、μ との比を外側の重みにする（decoupled PPO）

R-NaD の checkpoint から続ける（net ← 現在のネット、ターゲットと磁石 ← ターゲット、step の番号を続ける。Adam は新しく作る）:

```sh
.venv/bin/python -u rnad/train_rnad.py --algo mmd --init out_rnad/ab_base_108000.pt --init-which both --init-step \
    --out out_rnad/ab_mmd_s1 --seed <本線と同じ> --steps <終わりの step> --batch 768 --anchor <本線と同じ> \
    --pipeline --compact-legal --fast-collect rust --device-batch --precision tf32 --lr-warmup 100
```

| フラグ | 既定（`--mmd-preset tsuitate`） | `ataraxos` | 中身 |
| --- | --- | --- | --- |
| `--mmd-filter` | `pps:0.5,floor=0.05`（`mixinit` は 0.25） | `quantile:0.75,min=0.01` | 方策の行: `pps:<割合>[,floor=]` / `quantile:<分位>[,min=]` / `topk:<割合>`（ちょうどその割合、同値は乱数）/ `none` |
| `--mmd-value-rows` | `auto` | `filtered` | 価値の行: `auto`（pps は方策と同じ行・重み、quantile は `uniform:0.25`）/ `all` / `uniform:<割合>` / `filtered` |
| `--mmd-gae-lambda` / `--mmd-td-lambda` | 0.5 / 0.8（`mixinit` は 0.8 / 0.8） | 0.5 / 0.8 | A と価値の目標の λ |
| `--mmd-lambda-unit` | `attempt` | 同じ | λ を試行ごと（反則も1回）/ `turn`（受理された手ごと）/ `attempt+check`（自分が王手をかけた手では λ をかけない）/ `turn+check`（その両方）。+check は反則・王手を観測のスカラーから読む（`own_next_flags`）ので序盤の強制と使える |
| `--mmd-gae-lambda-unit` | なし（= `--mmd-lambda-unit`） | 同じ | GAE（アドバンテージ）の側だけの単位。価値の目標は変えずに、詰まされた責任を王手の手で減らさずに手前へ届ける A/B 用（tsuitate-bot の docs/rl-learning-speed.md 10.8）。ログに `lam_check_frac` / `lam_foul_frac` / `adv_mean_check` が出る |
| `--mmd-magnet` | `target`（`mixinit` は `mix:init,0.03`） | `uniform` | `mix:init,<ε>` / `mix:target,<ε>` / `uniform` / `target` |
| `--mmd-magnet-avg` | 0 | 0 | 動く磁石（`target` / `mix:target`）の EMA の係数。0 = 書き出しのターゲット（`--target-avg`）をそのまま磁石にする |
| `--mmd-temp` / `--mmd-temp-t-off` | `0.05,0,0.05,0.05`（固定）/ 0（`mixinit` は `0.05,0.3,0.1,0.001` / 2000） | `0.05,0.3,0.1,0.001` / 0 | 温度 clip(coef/(t+1)^decay, floor, ceil)、t = MMD の更新回数 + ずらし |
| `--mmd-lr` / `--mmd-lr-t-off` | `1e-4,0,1e-4,1e-4`（固定）/ 0 | `0.5,1.1,1e-4,5e-6` / 0 | 学習率の予定（同じ式）。`--lr-warmup` を掛ける |
| `--mmd-clip` / `--mmd-kl` / `--mmd-vf` / `--mmd-pol-scale` | 0.2 / 0.1 / 1.0 / 1.0 | 同じ | 比のクリップ / 近い方策への KL / 価値 / 方策の項の係数 |
| `--mmd-decoupled` / `--mmd-prox-cap` | on / 2.0 | off | pipeline の中心を更新の頭の方策にする / 外側の重みの上限 |
| `--mmd-steps` / `--mmd-chunk` / `--mmd-epochs` | 4（`mixinit` は 8）/ 2048 / 1 | 8 / 2048 / 1 | 1更新の Adam の歩数 / 逆伝播のチャンク / 何周するか |
| `--mmd-max-grad-norm` / `--mmd-adam-b1` | 0.267 / 0.9 | 同じ | 勾配ノルムのクリップ（0 = なし）/ Adam の β1 |
| `--mmd-value-warmup` / `--mmd-filt-window` / `--mmd-t-scale` | 0 / 1 / 1.0 | 同じ | 最初の N 更新は価値の頭だけ / quantile の窓 / 予定の t の刻み |
| `--mmd-adv-norm` | 0（しない） | 同じ | A を max(std(A), この値) で割る（ゼロから強い相手に当たる学習向け。上の「相手を固定してゼロから学習する」） |
| `--init-which` / `--init-step` | `target` / なし | — | `--init` の checkpoint のどのネットから始めるか（`both` 推奨）/ step の番号を続ける |

- `--compact-legal` が要る。`--fast-collect`・`--pipeline`・`--device-batch`（`--packed` は無くてよい）・`--lr-warmup`・
  `--reset-adam`・`--reseed`・`--panel`・`--extra-ema`・`--export-current` は使える
- `--aux-class W`: **手の区分ごとの期待値を予測する補助ヘッド**（2026-11-24）。幹の上に価値の頭と同じ形で出力12本の頭
  （`model.ClassValueHead`）を付け、指した手の区分の出力を価値の目標（TD(λ)）へ合わせる二乗誤差 × W を損失に足す
  （価値の損失と同じ行・重み）。区分は tsuitate-bot の `rl::move_class`（玉を動かす・守りを固める・確定した駒を取りに行く・
  王手を狙う・逃げる・寄せの準備・当たりをかける・その他と、王手中の4区分）で、手番側の観測だけで決まる。報酬・方策の目的は
  変えず、頭は書き出さない（Rust の推論・凍結版は不変）。`--fast-collect`・`--pipeline` とも使える（区分は指す前に `VecEnv.move_classes` で1回取る）。R-NaD には付けていない
  （`tests/test_aux_class.py`）。**回している run に途中から付ける**と、checkpoint に無い `aux_class` は 0 として比べるので
  設定の食い違いで止まる。続きとして回すなら `--override-config` を付ける（補助ヘッドはその時点で新しく作る）。A/B なら
  `--init` で新しい run（別の `--out`）を始めれば要らない。区分の数（12）は tsuitate-bot と `model.NUM_MOVE_CLASSES` の2か所に
  あり、合わないと起動時に止まる
- `--critic obs|truth`: **A を計算する価値を、方策とは別の価値ネットから取る**（2026-12-25）。`truth` は観測に加えて真実の
  相手駒（駒種ごとの 14枚）を読み、`obs` は観測だけ（別に持つこと自体の効きを分ける対照）。大きさは方策のネットと同じで、毎更新、
  自分の価値で作った TD(λ) へ全行で学ぶ（学習率・歩数・周回・クリップは方策と同じ）。**変わるのは A だけ**: 方策のネットの入力・
  損失・価値の頭の学び方は従来と同じで、書き出す重みにも入らない（Rust の推論・凍結版は不変）。ログに `critic_mse` と `own_mse`
  （学習に使う前の critic / 方策のネットの価値の頭の、報酬の合計への二乗誤差）・`loss_critic`・`critic_sec` が出る。
  `--fast-collect`・`--device-batch`・`--pipeline` とも使える（2026-12-26〜）。小さい規模の A/B は `input_ab.py` の腕 `v11` / `v11obs` / `v11truth`。
  育ったネットを固定して critic だけを学習した見切り（`truth_critic.py`、2026-12-23）では、二乗誤差は 0.022 しか下がらず勾配の
  雑音も減らなかった。この引数は「ゼロから一緒に育てたらどうか」を見るためのもの（`tests/test_critic.py`）
  - `--critic-adv auto`: critic の予測が方策のネットの価値の頭を超えるまでは**横で学ばせるだけ**にし（A は価値の頭）、超えたら切り替える
    （2026-12-26。`--distill-teacher` と一緒に使うとき用: 価値の頭は教師の価値も教わるので、始めは critic より早く育つ）。直近 200更新の
    `own_mse − critic_mse` の平均が標準誤差の2倍を超えたら切り替え、以後は戻さない。ログの `critic_adv` が 0 / 1。既定の `always` は最初から使う
- `--aux-escape [W]`: **自玉の逃げ場を当てる補助ヘッド**（2026-11-27）。幹の上に出力8本の頭（`model.KingEscapeHead`）を付け、
  手番側の玉の周り8マス（手番側から見た前左・前・前右・左・右・後左・後・後右）のそれぞれについて「真実の盤面で玉がそこへ
  動けるか」（`Position::is_legal`。相手の駒を取る手を含む）を二値交差エントロピーで当てさせ、× W を損失に足す（価値の損失と
  同じ行・重み）。盤外と自駒のマスはラベル −1 で数えない（自駒は観測から分かるので、実質は相手の利きの推定）。ラベルは
  tsuitate-bot の `VecEnv.king_escape`（`EnvGame::king_escape_into`）。**W を省くと 0.1**（`train_rnad.AUX_ESCAPE_DEFAULT`。
  相手の駒が見えないぶん答えが観測から決まらない場面が多いので小さめ。A/B で確かめる前提）。ログに `loss_escape`
  （重みを掛ける前）と `acc_escape`（数えるマスの正解率）・`escape_pos`（数えるマスのうち「動ける」の割合 = 全部「動ける」と答えたときの正解率。比べる基準）、手数帯別（受理手の数で 0〜29 / 30〜59 / 60〜89 / 90〜。`mmd.ESCAPE_PLY_BANDS`）の `acc_escape_p<下限>` / `escape_pos_p<下限>`、数えるマスの数 `escape_cells_p<下限>`（batch の全行）が出る（終盤ほど相手の駒が見えず当てにくいので、帯ごとに基準との差を見る）。正解率と基準は**同じ行・同じ重み**（行ごとの数えるマスの平均を、数えるマスのある価値の行の重みで平均）なので差をそのまま読める。「動ける」が半分を切る帯では基準は 1 − `escape_pos_p<下限>`。報酬・方策の目的は変えず、頭は書き出さない。
  `--aux-class` と一緒にも使え（幹は1回だけ通す）、`--fast-collect`・`--pipeline` とも使える。R-NaD には付けていない
  （`tests/test_aux_escape.py`）。途中から付けるときの `--override-config` は `--aux-class` と同じ
- `--distill-teacher <教師>`: **オンポリシー蒸留**（2026-12-01）。入力を増やした・ネットを大きくした新しいネットを、今の強いネットの
  強さまで早く立ち上げる用。学習するネット（生徒）が**自分で**自己対局（リーグの局なら学習側の手番）した batch の局面で、固定した
  教師の方策へ**逆KL**（KL(π_生徒 ‖ π_教師)、合法手の上）、価値へ二乗誤差で寄せる項 `w_d × (KL + distill_vf × (v − v_教師)²)`
  （蒸留の行の平均）を損失に足す。強化学習の項（方策・磁石・価値・補助ヘッド）はそのまま残る。教師の棋譜を真似る `distill.py`
  （オフライン）と違い、生徒が自分の悪手で迷い込んだ局面でも教師の答えを教わる。
  - 教師の指定: 凍結版の名前（`rl_scratch7w_v3` → `--frozen-models/<名前>.bin`）・書き出した重み（`.bin`）・checkpoint
    （`target`）。**教師の入力は生徒以下のプレーン数**にする: 観測は生徒の版（v8 = 171枚）で作り、教師はその先頭だけを読む
    （観測は版を重ねても後ろに足すだけなので v7 の教師は 171枚の先頭 150枚 = v7 の観測をそのまま読む。`PolicyValueNet.trunk`）。
    教師の組の選び方・読まないプレーン（`config["extras"]` / `["drop"]`）も教師のネットがそのまま持つ。行動マスクは生徒の env の
    もの（教師の分布はその合法手の上で正規化し直す）。ネットの形（幅・深さ）は別でよい
  - `--distill W`（既定 1.0）/ `--distill-vf`（価値の倍率、既定 1.0）/ `--distill-rows`（蒸留に使う行の割合。全行から一様に引く。
    方策の行の pps は |A| に偏るので別に引く。既定 1.0）/ `--distill-decay <始め>:<終わり>`（蒸留を始めてからの更新回数。始めまでは W、
    終わりで 0 になるよう線形に下げ、**以後は教師を通さない = 通常の強化学習**。`<終わり>` だけなら最初から下げる。空 = 下げない）。
    更新回数は**蒸留が実際に始まった更新から**数える: 価値だけを合わせる始めの更新（`--mmd-value-warmup`）は蒸留しないので
    数えず、途中から蒸留を入れた run は入れた更新から。**途中から `--distill-decay` だけを付けた再開でも起点は変わらない**
    （6,000更新蒸留した後に `2000:4000` を付けると、その場で 0 になる。その時点から下げるなら `6000:8000`）。起動時に
    「蒸留を始めてから N 更新・今の重み」を出すので、そこで確かめる
  - **価値の蒸留は報酬の単位が 1 のときだけ**: 教師の価値は ±1 の勝敗の単位という前提で、そのまま目標にする。教師が
    報酬の整形・ボーナスつきで学習したネットだと単位が合わない（重みからは見分けられないので、そういう教師には
    `--distill-vf 0`）。学習する側が `--shape` / `--nyugyoku` / `--guard` / `--speed` を使う（reward_scale ≠ 1）ときは
    `--distill-vf 0` にしないと起動時に止まる（方策だけの蒸留は使える）
  - 蒸留が掛かるのは batch の行 = 学習側が自分で選んだ手番だけ。定跡で強制した序盤の手（`--open-book`）は行にならない。
    **序盤を定跡で強制して育てた教師**（rl_scratch 系）は強制なしの序盤の局面を学習していないので、学習する側も同じ
    `--open-book` / `--open-p` で回す（外すと、教師が知らない局面の方策へ寄せることになる）
  - 生徒は教師の強さで頭打ちになり、新しいプレーン（教師が読まない情報）の価値は蒸留だけでは引き出せないので、教師に追いついたら
    （錨を教師にして `eval_vs_anchor` が 50% 前後に来たら。`--anchor` も `.bin` を読める）重みを下げて強化学習へ移る想定。
    予定を最初に決めずに、途中から `--distill-decay` を付けて `--override-config` で再開してもよい
  - ログ: `distill_w`（その更新の重み）、`loss_distill_kl`・`loss_distill_v`（重みを掛ける前の蒸留の行の平均）、`distill_agree`
    （生徒と教師の最善手が一致した割合）、`rows_distill`。checkpoint の設定（`cfg`）に教師の重みの sha256（先頭16桁、
    `distill_teacher`）が入るので、再開で別の教師を黙って使うと止まる（ほかの設定と同じ扱いなので、`--override-config` を
    付けた再開は教師の差し替えも通す。上書きした項目は起動時に出る）。教師の重み自体は checkpoint に入れない（再開でも
    `--distill-teacher` を付ける）。勾配ノルムのクリップ（`--mmd-max-grad-norm`）は蒸留の項にも掛かる
  - v8（171枚）の生徒を v7 の教師で立ち上げる例（形は rl_scratch7w の run と同じ。補助ヘッドもそのまま付けられる）:
    ```sh
    .venv/bin/python rnad/train_rnad.py --algo mmd --compact-legal --init none --channels 128 --blocks 6 \
        --planes 171 <v8 の組のフラグ> <教師の run と同じ --open-book / --open-p> \
        --distill-teacher rl_scratch7w_v3 --distill-decay 2000:4000 \
        --anchor ../tsuitate-bot/models/rl_scratch7w_v3.bin --aux-class 1 --aux-escape --out out_rnad/scratch8_distill
    ```
  - R-NaD には付けていない（`tests/test_distill.py`）
- `--league`（相手を固定した局）は使える（2026-11-10 から。`--mmd-lambda-unit turn` / `--mmd-gae-lambda-unit turn` とは使えない）。
  報酬を足すなら `--shape` / `--lose-len`（上の「相手を固定してゼロから学習する」）
- 止める組み合わせ: `--fused`・`--reuse` > 1・`--lr-sched`・`--tail-avg`・ボーナス（`--nyugyoku` / `--guard` /
  `--speed`）・`--aux-truth`、R-NaD だけの設定（`--lr` `--eta` `--beta` `--neurd-clip` `--inv-mu-cap` `--policy-loss`
  `--c-vtrace` `--c-ply` `--schedule` `--schedule-start` `--adam-b1`）を既定以外にしたとき。R-NaD の `out` を MMD で
  （またはその逆で）再開しようとしたとき
- checkpoint は `algo: "mmd"` と `net` / `target` / `magnet_net` / `opt` / `step` / `mmd_t0` / 行の間引きの乱数を持つ。
  `--init` / `--anchor` / `distill.py` は R-NaD と同じに読める（`config` と `target` がある）。書き出しはターゲット
  （現在のネットの EMA）。**本線と同じ step 番号になるので、Release のタグには `mmd` を入れる**
- 再開: pipeline なしなら、続けて回した run とビット単位で同じ（`tests/test_mmd.py`）。pipeline では再開すると収集が
  `seed*1_000_003 + 17 + step` から始まるので、続けた run とは別の局になる（R-NaD と同じ）。`--lr-warmup` は MMD を
  始めた step から数えるので、同じコマンドで再開しても走り直さない。`--mmd-value-warmup` があれば、温めが終わった step（幹と方策の頭が
  初めて Adam の歩を踏む）から数え直す（2026-10-26 から。それまでは温めの間に使い切っていた）。`--reset-adam` を付けた実行は
  Adam が空になるので、その頭から数え直す（R-NaD と同じ。付けたまま再開すると毎回捨てるので、再開では外す）
- ログ（log.jsonl）: R-NaD と共通の `samples` `loss_v` `loss_nerd`（方策の項）`alpha`（1.0）`reg_update`（false）`lr`
  `collect_sec` `update_sec` に加え、`temperature` `mmd_t` `rows_kept` `keep_rate` `pps_c` `w_max`、信頼領域の
  `kl_prox_mean` / `kl_prox_last`（中心への KL）`kl_mu_unkept`（残さなかった行の更新後の KL(π‖μ)）`clip_frac`
  `ratio_dev_first` `prox_is_capped`、勾配の `grad_norm_p50/p90/max`（クリップ前）`clip_rate`、方策の `entropy_mean`
  `pi_top_mean` `pi_top_gt_0999`（収集方策の値）`magnet_kl`、価値の `calib_band`（|v| の帯ごとの mean(z·sign v)・mean|v|）
  `calib_slope_by_remain`（終局までの手番数の帯ごとの傾き）`resid_band`（V の帯ごとの mean(G_td − v)）
- `bench_update.py --mmd-arms 0.5,1 --calib net,target --loop-mmd <割合> --mmd-stale` で割合ごとの1更新の秒・勾配ノルムの
  分位・GPU のメモリ・価値の較正を測る（A/B の前に決めること。tsuitate-bot の `docs/rl-mmd-design.md` 6.0c。コマンドの全体は
  `docs/rl-learning-speed.md` 10.5）
- テスト: `tests/test_mmd.py`（λ-return と素直なループ・閉形式、extras の収集、Ataraxos の式の密な参照との損失と勾配、
  decoupled PPO、端から端の勾配、行の選び方の不偏性、予定、再開のビット一致、R-NaD の checkpoint からの始め方、
  止める組み合わせ、煙テスト）

## 相手を固定してゼロから学習する（報酬の整形・ハンデの梯子）

既存のモデルを相手に、乱数初期化から「早くその相手に勝てるようになる学習方法」を探すための道具。
設計・CPU のパイロットの結果・GPU での手順は tsuitate-bot の `docs/rl-fixed-opponent.md`。**どれも既定は使わない**
（付けなければ本線は従来と同じ）。

```sh
# tsuitate-bot の rl-env を入れ直してから（VecEnv の signals / random_legal_actions・相手の <名前>@<ε> が要る）
.venv/bin/python rnad/tests/test_shaping.py
X=rl_mmdopen_v15
# パイロットで離陸しやすかった設定（32ch×3・相手1体・駒得 ＋ 相手玉の周りへの利き ＋ 相手の反則。CPU 1スレッドで 1更新 約5〜9秒）
.venv/bin/python -u rnad/train_rnad.py --algo mmd --init none --anchor none --eval-every 0 --planes 91 \
    --channels 32 --blocks 3 --batch 64 --compact-legal --league $X --league-frac 1 --league-device gpu \
    --shape d_capture_value=0.02,king_attack=0.03,opp_fouls=0.05 --shape-cap 1.0 \
    --mmd-magnet uniform --mmd-temp 0.01,0,0.01,0.01 --mmd-lr 3e-4,0,3e-4,3e-4 \
    --mmd-steps 8 --mmd-epochs 2 --mmd-adv-norm 0.001 \
    --export-every 100 --export-current --checkpoint-every 50 --seed 1 --steps 600 --out out_rnad/fx_mat
.venv/bin/python rnad/signal_report.py out_rnad/fx_mat --vs $X                 # 学習曲線（得点と信号。--vs でその相手への得点の列）
.venv/bin/python rnad/signal_report.py out_rnad/fx_mat --split                 # 勝ち局と負け局を分ける信号
.venv/bin/python rnad/ladder_eval.py out_rnad/fx_mat --opponent $X             # ハンデの梯子で測る（ε50）
.venv/bin/python rnad/ladder_eval.py out_rnad/fx_mat --report
# 勝ちが出てきたら、同じ out を --shape-decay <今の更新>:<今の更新 + 200> --steps <...> を付けて再開（勝敗だけの報酬へ戻す）

# 腕（--shape の違い）× seed をまとめて回し、離陸の率と離陸までの局数を表にする（離陸 = 直近 50更新の勝率が 10% 以上）
.venv/bin/python rnad/takeoff.py run --root out_rnad/tk --opponent $X --seeds 1,2,3,4,5,6 --steps 400 --jobs 4 \
    --arm mat1='--shape d_capture_value=0.02 --shape-cap 1.0' \
    --arm mat_katk_ofoul='--shape d_capture_value=0.02,king_attack=0.03,opp_fouls=0.05 --shape-cap 1.0' \
    --arm katk_ofoul='--shape king_attack=0.03,opp_fouls=0.05 --shape-cap 1.0'
.venv/bin/python rnad/takeoff.py report out_rnad/tk --horizon 400
```

**パイロットで分かったこと**（2026-11-10、詳細は上の doc）: 勝敗だけの報酬は 1局も勝てない間は信号が無い（約 2.9万局で勝率 0.0〜0.1% の
まま）。駒得の報酬の 1本は約 1.9万局で離陸して 3.8万局で rl_mmdopen_v15 に五分（アリーナ 53.0% ± 9.8）になり、整形を 0 へ下げても
保ったが、**4 seed 中 1本だけ**で、勝ち方は決まった1本の手順への特化（別系統の凍結版には 0〜2%）。**`fouls` のペナルティだけを
付けるのは逆効果**（早く詰まされるほうが得になる）。梯子を `--league-weighting even` で回すと引き分けの多い最下段（ε = 1）に
配分が張り付く。

**駒得に何を足すと離陸が増えるか**（2026-11-11、上の doc の 8節。打ち切り 25,600局・腕ごとに 6 seed）:
- **`--shape-cap` は 1.0（既定）にする**。上の「4 seed 中 1本」は上限 0.5 で回していて、駒得が +25 点で頭打ちになっていた
  （駒得だけの腕は、上限 0.5 で 4本中1本・上限 1.0 で 6本中2本）
- **駒得 ＋ 相手玉の周りへの利き ＋ 相手の反則（`king_attack=0.03,opp_fouls=0.05`）は 6本中6本が 1.2万〜2.3万局で離陸**。
  片方ずつ足した腕は 6本中5本ずつ、駒得だけは 6本中2本、駒得 ＋ 王手（`checks=0.05`）は 6本中4本。利きか相手の反則を入れた
  4腕を合わせて 24本中21本 対 6本中2本（Fisher の片側 p = 0.02）
- **駒得は無くても離陸する**: 利き ＋ 相手の反則だけ（`--shape king_attack=0.03,opp_fouls=0.05`）で 6本中5本、離陸までの局数の
  中央値は 1.36万局でいちばん少ない。片方だけ（利きだけ・相手の反則だけ）は 4本中1本で、その1本も続かなかった（2本ずつの試行）
- 一手詰め・詰めろ（`mate_threat=0.3`）と、王手を外す報酬（`evasions=0.03,fouls_in_check=-0.03`）は離陸しなかった（1本ずつ）
- 勝ち方は「詰み」と「遠くからの王手で相手を反則負けに追い込む」の2通りで、**駒得と利きの両方があると詰み、どちらかが欠けると
  相手の反則負け**に寄る。離陸の直後のアリーナの勝率は駒得つきの組み合わせのほうが高い（rl_mmdopen_v15 に平均 32% 対 17%。
  いちばん高い 1本は 17,600局で 58.3% ± 12.5）。どちらも学習の相手への特化（別系統の凍結版には 0〜8%）
- **いちばん早く勝ち越した 1本は、駒得 ＋ 王手の seed 6**: ゼロから 19,200局（CPU 約 36分）でアリーナの rl_mmdopen_v15 に
  84.5% ± 5.0（200局）。先手・後手それぞれ決まった1本の詰みの手順への特化で、1本だけの結果
- **エンコーダ v4 の入力（`--king-foul-planes`。玉の移動で反則したマス）は、離陸を早くしなかった**（doc の 8.7節）:
  駒得 ＋ 利き ＋ 相手の反則の腕で v2・v4 とも 8本中7本、離陸までの局数は打ち切り込みの平均 1.67万局 対 1.50万局（片側 p = 0.27）。
  最初の 6 seed では差があるように見え（p = 0.09）、seed を 2つ足したら縮んだ。ネットはこの入力をまだ読んでいない
  （前に玉で反則したマスへの繰り返しが v2 と同じ割合。プレーンを 0 にしても方策がほとんど変わらない）。
  腕の引数に `--king-foul-planes` を足せば回る（相手が v2 でも `--league-device gpu` のまま）
- **やねうら王の手作り評価の項を報酬にしても、搾取役の学習は速くならなかった**（2026-11-12、doc の 11節。信号は
  `effect_attack`・`effect_guard`〔玉からの距離で重み付けた利き〕/ `tied_value`・`attacked_value`・`hanging_value`〔紐と質〕/
  `king_holes`〔玉の周りの穴〕）: 定跡に従う rl_mmdopen_v15 にゼロから 400更新・4 seed ずつで、最後の100更新の勝率は
  今の報酬（`d_capture_value=0.02,king_attack=0.03,opp_fouls=0.05`）27.6% に対し、足した・置き換えた 4腕は 7〜17%。
  ネットは報酬にした形を学習する（自玉の周りの穴 0.9 → 0.1〜0.2個）が、負けの 2/3〜5/6 は自分の反則負けで、形では減らない。
  離陸済みの checkpoint から報酬だけ変えて続けると差は出ない
- **守りの項を足した報酬（`d_capture_value=0.02,king_attack=0.03,opp_fouls=0.05,king_holes=-0.03,hanging_value=-0.004,tied_value=0.002`）
  で育つのは、長く粘って相手の反則を誘う型の搾取役**（2026-11-12、doc の 12節）: 400更新では勝率が低い（10〜19%）が、
  **報酬を替えずに 700更新まで続けると** 4 seed ともアリーナの定跡に従う相手に 29〜46%（途中で今の報酬へ替えても良くならない。
  勝敗だけ・`d_fouls` だけへ替えると純粋な型は一度崩れる）。本線の最新版は、こちらの 1段目へ角・飛車を打ち込もうとして
  反則を重ねる。相手の序盤にほとんど依らず、別系統の古い版にもよく通る（型が純粋な 1本は rl_mmd_v4 に 61%・rl_deduce_v10 に 54%）。
  局が長い（両者の合計で 120手前後）ので 1更新の時間は 1.2〜1.4倍
- **この型で報酬を勝敗だけへ替える（`--shape-decay`）のは損**（2026-11-12、doc の 12.4節。seed 4 だけ・どの腕も 1本）:
  整形を 0 にすると方策のエントロピーが 0.38 → 0.86 に上がって崩れる（学習中の勝率 12.8% → 6.3%）。正則化の温度を半分
  （`--mmd-temp 0.005,0,0.005,0.005`）にすると崩れは止まるが、崩れなくてもそのままの腕より伸びが遅い（1,000更新のアリーナで
  23.9% 対 41.7%。勝率 26% になってから替えた腕も 31.2%）。整形を残して温度だけ半分にした腕も遅い（700更新で 18.1% 対 31.8%）。
  整形の報酬は負け局でもほとんど取れていて（全局の 5〜6割が上限）、駒得と形の土台へ毎手払う報酬として、勝ちが出た後も効いている。
  見るのは `log.jsonl` の `entropy_mean`・`pi_top_mean` と `signals`

- **学習器は `--algo mmd`**（PPO 型）を `--league <相手> --league-frac 1` で使う。相手を固定した学習は一人用の RL で、
  磁石は一様（= エントロピーの正則化）にする。R-NaD（既定）でも同じフラグで回る
- **`--mmd-adv-norm <下限>`**: その更新の A を max(std(A), 下限) で割る。ゼロから強い相手に当たると1局も勝てず |A| が
  0.005 前後しかなく、本線の設定のままでは方策がほとんど動かなかった（1更新の KL 0.00001 未満）。`--mmd-steps 8 --mmd-epochs 2`
  （1更新 16歩）と合わせる。本線（勝率が五分前後）では付けない
- **勝敗だけの報酬で1局も勝てない間は、学ぶ信号が無い**（価値が −1 に張り付き A が 0 になる）。整形かハンデのどちらかが要る

| フラグ | 中身 |
| --- | --- |
| `--shape '鍵=重み,...'` | 局の信号に付ける重み。鍵は `tsuitate_rl.SIGNAL_NAMES` の名前（自分の信号）・`opp_<名前>`（相手の信号）・`d_<名前>`（自分 − 相手）。連続する2時点の Φ = Σ 重み × 信号 の差を報酬へ足す。例: `d_capture_value=0.02`（駒得。歩 1枚 0.02・飛車 0.19）/ `fouls=-0.05`（反則1回 −0.05）/ `d_checks=0.01` |
| `--shape-mode plain\|potential` | `plain`（既定）= 差分をそのまま足す（目的が変わる。駒得して負けた局は負けが軽くなる）/ `potential` = 終局で累計を差し戻す（1局の合計は 0 = 最適方策を変えないポテンシャル型。価値の頭に「Φ が形勢」という事前知識を与えるのと同じ） |
| `--shape-cap C` | 1局の Φ の変化の上限（±。既定 1.0）。勝敗 1 に対する整形の大きさの上限になる |
| `--lose-len 'λ[:H]'` | 負けた側の終局の報酬に λ × min(手数, H) / H を足す（負けるまでの長さ。0 ≤ λ < 1 なので 負け < 引き分け < 勝ち は保つ） |
| `--shape-decay '始め:終わり'` | 整形の倍率を更新回数で 1 → 0 へ線形に下げる（`--lose-len` にも掛かる）。勝ちが出てきたら勝敗だけの報酬へ戻す |
| `--watch-signals` | 報酬は変えずに、局の信号の監視値だけを log.jsonl の `signals` に出す（`--shape` / `--lose-len` を付ければ常に出る） |
| `--league '<相手>@<ε>,...'` | **ハンデつきの相手**: 相手の手番ごとに確率 ε で、相手の手を合法手の乱数手に差し替える（ε = 1 は全部が乱数手、0 = 本物）。`--league-weighting even`（勝率が五分前後の段に多く当てる）と組むと、同じ相手へ向かう梯子になる。`--league-device rust` / `gpu` の両方で使える |

- 報酬は 1 + cap + λ で割って価値の頭（tanh）の範囲に収める（`reward_scale`。倍率で下げ切った後も変えない）。MMD は磁石の温度と
  近い方策への KL の係数も同じ倍率で縮める（R-NaD が η を割るのと同じ）
- 整形の設定（重み・形・上限・負けの長さ）は checkpoint（`collect_cfg`）と `config.json` に残り、再開で付け忘れる・変えると止まる
  （`--override-config` で通す）。倍率の予定（`--shape-decay`）だけは再開で変えてよい（勝ちが出てきたのを見てから下げ始められる）
- `--pipeline`・`--fast-collect`・`--open-p`（自己対局の局の序盤の強制）と一緒に使える（2026-11-15〜。それまでは止めていた）。
  **強制した手は方策が選んだ手ではないので、その手で動いた整形の量は報酬にしない**: 強制の手が指された env.step の Φ の変化を
  基準（Φ の初期値）へ繰り入れる（`shaping.ShapeRun`。同じ step に方策の手が混ざっていてもその step は丸ごと数えない =
  相手がまだ強制の途中の間は整形が付かない。収集の頭の reset で指した強制の手はもともと基準に入っている）。
  `--pipeline` の倍率（`--shape-decay`）は、`--pipeline` なしと同じく「その batch を使う step」の値。
  止めたままの組み合わせ: `--pipeline` のリーグ（集める側のスレッドの env から学習側の色を持ち出していないので監視値を作れない）と、
  リーグの局で学習側を定跡から指させる `--league-open-sides learner`（試していない）。リーグの局で**相手の側だけ**を定跡から
  指させる `--league-open-p` とは使える。
  自己対局の局がある設定で零和でない整形（反対称でない重み・`--lose-len`）を付けると注意を出す（R-NaD の前提が外れる）
- ログ: `signals`（勝ち局・負け局・引き分けごとに、終局時と両者の受理手の合計が 20 / 40 / 60 に届いた時点の信号の平均と標準偏差。
  並びは [自分の信号…, 相手の信号…, 自分 − 相手…]、名前は config.json の `signal_names`）・`shape_mult`（倍率）・`reward_scale`・
  `adv_std_raw`（正規化の前の A の標準偏差）
- **`--league-device gpu` の v-trace を直した**（2026-11-10）: 相手の手番を記録しない局では、局の途中の無効な行で carry が 0 に戻り、
  終局の報酬が各局の最後の学習側の手番にしか届いていなかった（tsuitate-bot の docs/rl-learning-speed.md 9.8）。無効な行では carry を
  通すようにした。自己対局と `--league-device rust` の値は変わらない（`tests/test_rnad.py` の参照との一致・`tests/test_shaping.py` の S3）
- **`takeoff.py`**（腕 × seed の比較）: `run` は腕（`--arm 名前='<train_rnad.py の引数>'`）と seed の組を `--jobs` 本ずつ並べて回し、
  離陸したら `--after`（既定 30）更新だけ続けて止める。途中で止めても同じコマンドで続きから回る（終わった run は飛ばす。
  `--queue 腕:seed,...` で回す順を指定できる）。共通の引数は `--common`（既定は上のパイロットの CPU の設定。GPU なら
  `--device cuda` と大きいネットに替える）。`report` は腕ごとの離陸した本数・離陸までの局数・打ち切り込みの中央値の表を出す
  （`--extra 腕=dir,dir` で `run` の外で回した run も数える）
- テスト: `tests/test_shaping.py`（重みの書式、合成の信号での plain / potential / 負けの長さ、v-trace の隙間、collect の報酬の合計と
  対局の不変、相手を固定した batch の λ-return、reward_scale、ハンデつきの相手、train_rnad.py の配線）、
  `tests/test_shape_forced.py`（強制の手が指された step を数えないこと、強制つきの自己対局で速い収集が従来と同じ batch を返すこと、
  `--shape` ＋ `--open-p` ＋ `--pipeline` ＋ `--fast-collect` の配線）、
  `tests/test_takeoff.py`（離陸の判定、ログの読み方と表）

## 序盤の強制（`--open-book`）

方策ネットの序盤は約40,000更新から飛車先の歩の速攻1本に固まり、ほかの手は確率 1e-18 まで落ちている（MMD の 138,000 では
1e-8 まで戻ったが、自己対局で指されることはなく序盤は 100% 同じ）。
自己対局の局ごと・**先後それぞれ独立に**確率 p で、その側の最初の数手を定跡のラインから指させ、どんな序盤から来ても
ぶつかった後をうまく指すことを学ばせる。強制した手は env の中で指すので学習器から見ると環境の手で、R-NaD・MMD とも
学習器は変えていない。設計と計測は tsuitate-bot の `docs/rl-opening-diversity.md`。

```sh
# tsuitate-bot の rl-env を入れ直してから（VecEnv の openings / opening_prob が要る）
.venv/bin/python rnad/train_rnad.py ... --open-book ~/Develop/tsuitate-bot/joseki.json --open-p 0.25
```

- `--open-p`: 側ごとの確率（両者とも強制される局は p²）。`--open-len LO:HI`: 強制する手数を局ごとに一様に引く
  （既定はラインを切った後の最後まで）。`--open-weight`: `category`（既定。系統ごとに同じ確率）/ `line` /
  `uniform`（系統もラインの `weight` も見ず全ラインを同じ確率。`weight` が 0 のラインは外したまま。2026-12-01〜）
- 止める条件: どちらかの駒取り・王手（両者とも止める）・その側の反則・予定の手数。定跡の最後の駒取りの手は指させない
  （初期配置の相手の駒に触れる手の手前で切る）
- `--league` とは使える（`--open-p` が強制するのは自己対局の局だけ）。
- **リーグの局（相手を固定した局）の強制は `--league-open-p P`**（`--open-book` のブックを使う。`--open-p` とは別で、
  片方だけでも指定できる）。`--league-open-sides opponent`（既定）なら相手の側だけ、`learner` なら学習側だけを、確率 P で
  定跡から指させる。相手を Rust で指させる形・ネットで指させる形（`--league-device gpu`）・`--pipeline` のどれでも効く
  - **定跡に従う相手を搾取する搾取役**: `--league <相手> --league-frac 1 --league-device gpu --open-book <ブック>
    --league-open-p 1.0` ＋ 報酬の整形。ゼロから 3.2万〜5.1万局で、局ごとに定跡を引く相手（arena の `open:book:<相手>`）に
    34〜52%（tsuitate-bot の `docs/rl-fixed-opponent.md` 10節。手口は seed ごとに違うので数本回して合わせる）
  - **本線で搾取役を相手にするとき**: `--league "rl_policy:<搾取役の重み>,..." --league-open-p 0.25 --league-open-sides learner`
    で、リーグの局でも本線の側が定跡から指す（小さいネットで動くことだけを確かめた。効果は測っていない）
  - ログの `league_opening` に、強制の監視値と**ラインごとの学習側の [勝, 負, 分]**（`by_line`。ラインはブックの添字）
  - `--league-open-adapt γ`（`--league-open-window`）: ラインの重みを学習側の直近の勝率で付け替える
    （重み ∝ 元の重み × max(1 − 勝率, 0.05)^γ = 勝てていないラインの局を増やす。`openings.LineAdapter`）。
    **試した 1組では全体が下がった**（勝てていたラインが崩れる。同 10.5節）ので、勧めない。`--pipeline` とは使えない
- 使えない組み合わせ: `--guard`・`--speed`・`--nyugyoku`・`--c-ply`・`--mmd-lambda-unit turn`（`--mmd-gae-lambda-unit turn` も。`turn+check` は使える）。`--pipeline` は使える。
  `--open-len` / `--open-weight` は `--open-book` と `--open-p` と一緒に使う（片方だけなら止める）。起動時に tsuitate_rl が
  序盤の強制を知っているかを1局指して確かめる
- 設定は checkpoint（`collect_cfg`）と `config.json` に残り、再開で `--open-*` を付け忘れると止まる（`--override-config` で通す）。
  乱数は更新ごとの番号から作るので、再開しても同じ局に同じ定跡が付く
- ログの `opening`: 強制した側の割合・平均の手数・止めた理由・両者とも強制した局の割合・最初の接触の手数・接触の前の反則・
  序盤（各側の受理手 12 まで）の反則（`fouls_early_per_side`）・その batch の乱数列（`seed`。batch を使う step から作る）。
  強制した側の序盤の局面は学習の行に入らないので、`pi_top_*` やエントロピーは強制しない run と直接は比べられない
- 測る: `opening_eval.py entropy NAME=weights.bin ...`・`opening_eval.py robust --cand a.bin [--ref b.bin] --book joseki.json`
- テスト: `tests/test_openings.py`（ブック・env の挙動と p = 0 がブックなしと同じ局・collect の不変量・再開のビット一致・
  付け忘れの再開の停止・使えない組み合わせ・リーグの局の強制〔相手の側だけ・ラインごとの勝敗〕・ラインの重みの付け替え）

## 防御特化（玉の周りの固め）モデル

「自玉の周りに駒を打ちまくって相手の打ち反則を誘い、自分の打ち反則で相手の駒を検知して取る」戦法の
練習相手を作る。本命をこの戦法に勝ち切れるように鍛えるためのもの。設計は tsuitate-bot の
`docs/rl-deepnash-design.md` の「防御特化（玉の周りの固め）モデル」。

```sh
# tsuitate-bot の main（PR #60 以降）の rl-env を入れ直してから
.venv/bin/python rnad/tests/test_guard.py                      # 報酬の配り方と集計の検査
.venv/bin/python rnad/train_rnad.py \
  --init <本命の checkpoint.pt> --anchor <本命の checkpoint.pt> --out out_rnad/guard_l05 \
  --league "rl_policy:<本命の policy.bin>" --league-frac 1 \
  --guard 0.5 --guard-radius 1 --steps <更新回数>
```

- **報酬** = 勝敗(±1) + λ × 対局を通した自玉の周りの占有率の平均（自玉から距離 r 以内の盤上のマスの
  うち、玉以外の自駒がいる割合。開始局面と受理手の直後ごとに測って平均）。加算は Rust 側の
  `VecEnv(guard_bonus=λ, guard_radius=r)` が終局の報酬に対して行い、両者それぞれに足す（**非ゼロ和**）
- **本命を固定して、その相手への最善応答として学習する**（`--league <本命> --league-frac 1`）のが想定。
  自己対局に入れると両側ともボーナス付きになり、R-NaD の収束保証が外れる
- `--guard` は `--nyugyoku` と同じ書式の λ の予定（`"1.0:400,0.5"` など）。入玉と違い、玉の周りに打つ
  手はランダム方策でも普通に出る（8近傍の占有率は平均 0.45）ので、固定の λ から始めてよい。
  自己対局の env は λ が変わったときに作り直す（`guard_bonus` は env を作るときに決まるため）
- 錨を本命にすると、`eval_vs_anchor` が「ボーナス抜きの勝敗で本命にどれだけ勝てるか」になる
- **監視**: `log.jsonl` の `guard_league`（相手固定の局）/ `guard_self`（自己対局の局）。
  10更新ごとに画面にも出す

  | キー | 中身 |
  | --- | --- |
  | `guard_r1` / `guard_r2` | 学習側の占有率の対局平均（`--guard-radius` の半径のもの） |
  | `near_drops` | 学習側の、自玉から距離2以内への打ち（受理）の1局あたりの回数 |
  | `near_drop_fouls` | 同じ範囲への打ちの反則のうち、打ったマスに相手の駒がいたもの（＝検知） |
  | `near_captures` | 同じ範囲での駒取り |
  | `fouls` | 学習側の反則数 |
  | `opp_guard_r*` / `opp_fouls` | 相手側の占有率と反則数（相手固定の局だけ）。**この戦法の狙いは相手の反則を誘うこと** |

- **確かめ方**: λ を 0（対照 = ボーナス無しの最善応答）/ 0.5 / 1.0 で振り、占有率・検知・相手の反則数・
  `eval_vs_anchor` を並べる。狙いどおりなら占有率と相手の反則数が上がり、本命への勝率は大きく
  落ちない。占有率だけ上がって勝率が崩れるなら λ が大きすぎる（ただ固めるだけのモデル）
- 計算の都合: 相手（`rl_policy:`）の手番は Rust 側で1手ずつ推論するので、自己対局より1局が重い

## 速攻特化（決着の速さ）モデル
tsuitate-bot の `docs/rl-deepnash-design.md` の速攻特化の案（tsuitate-bot PR #65 の `VecEnv(speed_bonus=...)`）。

```sh
# tsuitate-bot の main（PR #65 以降）の rl-env を入れ直してから
.venv/bin/python rnad/tests/test_speed.py                      # 報酬の配り方と集計の検査
.venv/bin/python rnad/train_rnad.py   --init <本線の checkpoint.pt> --anchor <本線の checkpoint.pt> --out out_rnad/speed   --speed 2.0 --speed-horizon 120 --league rl_v15,...,rl_v24 --league-frac 0.5 --steps <更新回数>
```

- **報酬** = 勝敗(±1) + 勝った側に λ × max(0, (H − 手数) / H)。手数は受理手の数で、引き分けには付かない。
  `--speed-sum own`（既定）は勝った側だけ（非ゼロ和）、`zero` は負けた側から同じ額を引く（負けそうな側に
  「手数を延ばせ」という動機ができるので既定にしない）
- `--speed` は `--nyugyoku` と同じ書式の λ の予定。`--speed-horizon` を縮めると手数の差が効きやすい
  （H=120 なら 50手で 0.58・100手で 0.17）
- 防御特化と違い、自己対局でも両側が速攻を目指すだけなので、**自己対局＋リーグ**で回せる
- **監視**: `log.jsonl` の `speed_self`（自己対局の局）/ `speed_league`（相手固定の局）。10更新ごとに画面にも出す

  | キー | 中身 |
  | --- | --- |
  | `win_plies` / `win_speed` | 学習側の勝ち局の平均手数と速さの係数の平均 |
  | `win_mate` | 学習側の勝ち局のうち詰みで終わった割合（残りは相手の反則負けなど） |
  | `loss_plies` | 学習側の負け局の平均手数（相手固定の局だけ） |
  | `wins` / `losses` / `draws` | 局数（自己対局は決着した局をすべて学習側の勝ちとして数える） |

### ボーナス込みの報酬の縮め方（入玉・防御・速攻特化に共通、issue #4）

- 価値の頭は tanh（−1〜1）なので、ボーナス込みの終局報酬（最大 1 + λ）と η を同じ倍率
  s = 1 + 入玉の λ の最大 + 固めの λ の最大 + 速攻の λ の最大 で割ってから学習する（`RNaDLearner.update(reward_scale=s)`）。
  s は **λ の予定全体で固定**（区切りごとに変えると価値の単位が変わり、ターゲットネットの v が追いつかない）。
  ボーナスなし（本線）は s = 1 で従来と同一
- **ログの比較**: `loss_v` は 1/s²、`v_target_mean`・`s_abs_mean` は 1/s の単位になる。s の違う run 同士は
  log.jsonl の `reward_scale` で換算してから比べる
- **既存の checkpoint からの再開**: s=1 で学んだ checkpoint を s>1 で続けると、Adam の2次モーメントが古い勾配の
  大きさのままなので、最初の約1,000更新は実効の学習率が最大で 1/s 程度まで下がる（新しく始めるなら関係ない）
