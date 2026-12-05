# AP242 语义 MBD 到制造特征图

## 权威关联与推理关联必须分开

AP242 文件内部的 PMI、Datum、ShapeAspect、GeometricItemSpecificUsage 与
ADVANCED_FACE 引用属于文件提供的语义证据。系统沿这些 STEP `#entity` 引用解析，
不再用文字相似度或几何距离猜测 PMI 的目标面。

AAGNet 输出的制造特征类别和实例分割属于模型推理。系统先用 Open CASCADE
TransferReader 的 Part 21 `StringLabel` 建立 `STEP #entity ↔ OCC Face index`，再利用
AAGNet 与 OCC 相同的 TopologyExplorer Face 顺序做精确 ID join。必须同时报告：

1. AP242 PMI→Face 是否存在完整语义路径；
2. STEP Entity→OCC/AAGNet Face bridge 覆盖率；
3. AAGNet Face 数量与解析曲面类型顺序一致率；
4. AAGNet 实例置信度、Face 占比和质量门控状态；
5. 无法证明的关系进入 review/unresolved，禁止强制绑定。

## CAPP 使用边界

只有通过质量门控的 AAGNet 特征或由 AP242 明确指向的语义目标面可以进入确定性
CAPP 基线。低置信度或异常合并实例可作为候选交给专家复核，但不能作为 LLM 的
既定事实。LLM 可以解释 Setup、顺序、风险和检测闭环，不得改变 STEP Entity、
Face、PMI 数值和 DatumSystem 顺序。

## 验证工具

发布级 AP242 一致性应使用 NIST STEP File Analyzer/Viewer 和 CAx-IF 推荐实践进行
外部验证。本项目的 Part 21 审计、OCC 转换和引用图检查是研究运行时校验，不等价
于标准认证。
