# 架构设计

## 工作台与项目管理

PCB 主窗口负责页面导航和任务协调。`DetectionReportPages` 管理检测报告、按类别和缺陷类型筛选、图片预览及报告导出。选中的缺陷通过回调写入补充清单。

`pcb_evaluation.project_manager` 读取 Dataset Manager 的项目登记，提供 LabelMe 数据集选择并转换目录。主窗口接收工作台自己的数据集模型并登记。

工作台的图片浏览和标注编辑由 `CatalogPage` 管理。`labelme_ui` 提供共用画布、矩形交互和文件信息组件，工作台和独立 Dataset Manager 分别接入自己的扫描和标注存储。

`tests/test_architecture.py` 检查两个应用的导入边界，以及 Dataset Manager 的分层依赖方向。

## 分层

依赖方向为 `UI -> Application -> Domain`，Infrastructure 实现 Application 所需的持久化与解析能力，并依赖 Domain 数据模型。Domain 不依赖任何外层模块。

- **UI**：窗口、页面、对话框、主题和用户交互，只调用应用服务。
- **Application**：组织用例和事务边界。后续包含扫描、质量、文件、划分、合并、类别、转换、统计和版本服务。
- **Domain**：项目、数据集、图片、标注、Shape、类别、版本与划分等模型和规则。
- **Infrastructure**：原子 JSON 存储、路径、LabelMe/其他格式解析、图像读取和扫描缓存。

## 关键边界

`ProjectRepository` 与 `AnnotationParser` 使用抽象接口，使 JSON 实现和 LabelMe 实现可替换。解析结果携带结构化问题，不通过吞异常伪装成功。源 JSON 的未知字段保存在 `extra` 中，序列化时可以无损合并。

扫描缓存写入、模型测试 JSON 写入和预处理引擎同样通过 Application 端口注入。预处理的具体引擎由 Infrastructure 的 `create_preprocessing_dependencies()` 统一创建，并只在 `main.py` 组合根装配；Application 不导入具体基础设施实现。

模型测试按职责拆分为流程编排、批量/分块推理、LabelMe 文档构建、结果事务提交和可视化渲染。Pillow 可视化是 Infrastructure 适配器。失败回滚由独立提交器负责。模型测试生成的评判记录与人工修改复用同一份 JSON 格式和注入的写入端口。预处理的数据源选择、扫描缓存复用和外部目录临时扫描由 `ProcessingRecordProvider` 封装。

预处理 UI 不引用 `PreprocessingService`：`PreprocessingPage` 只与 `PreprocessingController` 协作，Controller 和后台 Worker 只依赖 `PreprocessingUseCase` 协议。操作允许的处理范围、输出模式和原地修改属性集中在 `operation_catalog`，页面展示规则与服务端校验共享同一份策略，避免两层分别维护条件分支。

## 一致性设计

- 管理 JSON 写入同目录临时文件，刷新并 `fsync` 后使用 `os.replace` 原子提交。
- 完整扫描写临时缓存，仅成功结束时替换正式缓存；取消时丢弃临时数据。
- 文件批量操作将在应用层建立计划、预检冲突与空间，再逐项执行并记录可撤销步骤。
- 不确定的图片/标注匹配只报告问题，不执行联动修改。
- 标注类别编辑通过 Application 服务和 `AnnotationWriter` 端口执行；基础设施层只原子修改目标 `shapes[index].label`，UI 不直接写 JSON。

## 后台任务

扫描使用 `QThreadPool/QRunnable` 或专用 `QThread`。工作线程只产生不可变进度/结果消息；UI 线程只显示状态。任务管理器按数据集 ID 加锁，预留跨数据集并发策略。

当前实现使用专用 `QThread` 和合作式取消事件。同一数据集 ID 由 `ScanService` 互斥；不同数据集暂不设置全局并发上限。扫描结果以 `dataset_id/scan_id.json` 形式保存为不可变快照，项目配置只引用 `active_scan_id`。因此未完成或已取消扫描不会替换上次完整结果。

数据集显示名称不承担唯一键职责。不同 session 中允许存在同名相机目录，系统始终使用不可变数据集 ID 区分，并在界面显示/提示实际根路径。

