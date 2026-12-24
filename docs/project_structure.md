# 工程结构

```text
src/pcb_evaluation/         # PCB 数据与评估工作台
├── desktop.py              # 主窗口、页面导航、后台任务协调
├── detection_report_pages.py  # 检测指标、缺陷复核和补充样本选择
├── project_manager.py      # 读取项目登记并导入 LabelMe 数据集
└── …                       # 数据处理、评估、导出及对应页面
src/labelme_ui/              # 共用标注画布、图片视口和文件信息组件
src/dataset_manager/
├── domain/                 # 纯模型、枚举、领域规则
├── application/            # 用例服务与抽象端口
├── infrastructure/         # JSON、路径、解析器等适配器
├── ui/                     # PySide6 窗口、页面、画布、后台 UI 工作线程和主题
├── main.py                 # 依赖装配与程序入口
└── __main__.py
tests/、test_*.py           # 自动化测试与 fixtures
docs/                       # 需求和设计文档
```

工作台默认将评估记录保存在 `runtime/runs/`。项目管理默认使用 `runtime/` 下的 `config/`、`Projects/`、`Cache/`、`Temp/`、`Resources/`。开发时可通过 `DATASET_MANAGER_HOME` 指定项目管理的数据目录。

