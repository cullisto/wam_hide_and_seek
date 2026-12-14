# wam_hide_and_seek

2D格子かくれんぼで、WAM（World Action Model）エージェントを自己対戦させる実験。

## セットアップ

[uv](https://docs.astral.sh/uv/) が必要（Python 3.14 は uv が自動で用意する）。

```sh
uv sync
uv run pytest
```

- Linux（Azure の GPU VM など）では、PyPI 版の torch が CUDA 対応版として入る。Windows では CPU 版になる。
- Lint とフォーマット：`uv run ruff check .`、`uv run ruff format .`

## 構成

- `src/wam_hide_and_seek/`：パッケージ本体（環境・エージェント・学習）
- `tests/`：テスト
