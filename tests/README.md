# 自动化测试

本目录混有两类文件：

- **pytest 用例**（自动收集）：`test_report_contract.py` 把
  `docs_summary/experiment_report.pdf` 的关键数字固化为断言。
- **历史手工冒烟脚本**：其余 `test_*.py` 在 import 阶段加载本机 torch/mmdet3d、
  直接 `sys.exit(1)` 或起 Flask 服务，因此被 `conftest.py` 从收集阶段排除，
  需要时手工运行（例如 `python tests/test_real_model.py`）。

```bash
# 只跑自动化断言（无需 GPU/mmdet3d）
python -m pytest tests -q

# 报告契约单独运行
python -m pytest tests/test_report_contract.py -q
```
