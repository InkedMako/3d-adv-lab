"""pytest 收集配置。

``tests/`` 下除 ``test_report_contract.py`` 外都是历史手工冒烟脚本：它们在 import
阶段加载本机 torch/mmdet3d、直接 ``sys.exit(1)`` 或起 Flask 服务，作为 pytest 用例
收集会 INTERNALERROR 或挂起。这里显式排除它们，不在收集阶段执行。

新增的自动断言请直接写成 pytest 用例（新的 ``test_*.py``），不要用 ``sys.exit``。
"""

collect_ignore = [
    "test_advanced_methods.py",
    "test_api.py",
    "test_bev.py",
    "test_bev_direct.py",
    "test_conda.py",
    "test_import.py",
    "test_model_load.py",
    "test_mvxnet_load.py",
    "test_mvxnet_m正式推理.py",
    "test_path.py",
    "test_path2.py",
    "test_real_data.py",
    "test_real_model.py",
    "test_run.py",
]
