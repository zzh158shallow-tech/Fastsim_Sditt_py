# Python SDITT

这是从当前 SDITT 仓库拆出的 Python-only 工作副本。

## 内容

- `python/sditt/`: Python 包源码。
- `python/scripts/`: Python 辅助脚本。
- `python/tests/`: 测试。
- `python/data/portable/`: 已从 MATLAB 原始数据转换出的 portable 数据，使用 `.npz`、`.json`、`.txt`、`.prr`，不包含 `.mat` 文件。

## 常用命令

```bash
cd /Users/zhou/Documents/Codex/Python_SDITT/python
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[test]"
python -m sditt.validation.full_case_short_run --steps 1 --cut-freq 50
```

如果 `python/data/portable/manifest.json` 存在，程序会自动优先读取 portable 数据，不再读取原始 MATLAB `.mat` 文件。

> 注意：`python/data/portable/` 包含约 1GB 的运行数据，其中单个 `.npz`
> 文件超过 GitHub 普通 Git 文件 100MB 限制。源码仓库默认忽略该目录；
> 如需完整可运行数据，应通过 Git LFS 或 GitHub Release 资产单独分发。
