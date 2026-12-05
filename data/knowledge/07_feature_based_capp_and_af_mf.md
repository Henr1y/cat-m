# 基于制造特征的CAPP与AF→MF证据层

## 特征为什么是CAPP的桥梁

NIST的STEP/STEP-NC研究把制造特征与workingstep用于连接设计几何、工艺、刀具和技术参数。
自动分层工艺规划可按整件、单次装夹、单个加工/检测特征三个层级组织，而工艺计划的核心是
有前置关系的加工操作、Setup和刀具需求，不是孤立的Face分类标签。

一手来源：
- https://www.nist.gov/publications/feature-based-process-planning-based-step
- https://www.nist.gov/publications/automated-hierarchical-process-planning-system
- https://www.nist.gov/publications/roadmap-step-nc-enabled-interoperable-manufacturing

## AAGNet输出的证据含义

AAGNet以B-Rep几何属性邻接图gAAG为输入，同时执行语义分割、实例分割和底面分割。其输出可说明
哪些B-Rep Face被模型判为同一加工特征实例以及类别概率，但神经网络实例仍不是经CAM验证的
材料去除体。训练数据域、相交特征、Face拓扑和实例阈值会影响泛化。

一手来源：
- https://doi.org/10.1016/j.rcim.2023.102661
- https://github.com/whjdark/AAGNet

## 本项目的AF→MF整合契约

- AF（atomic fragment）保存AAGNet原始实例、Face、类别、置信度、底面概率和邻接亲和度。
- MF（manufacturing feature）是面向CAPP的整体候选特征。
- 只有同族、B-Rep连通且亲和度达阈值的AF可以合并。
- hole必须包含可验证的圆柱/圆锥回转壁；pocket/slot必须有可解释的底壁/侧壁结构；不满足者进入review。
- AP242 PMI/Datum到Face的语义链可以补充受控表面，但不能把错误AAGNet类别变成权威事实。
- 只有通过所有硬门控且`planning_eligible=true`的MF进入工序生成。

这一路径把“模型识别证据”和“可用于工艺规划的制造对象”分层，避免用一个彩色Face直接证明
加工特征完整性。
