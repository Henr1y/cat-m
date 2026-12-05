# QIF 语义 MBD 与本项目数据链

本项目把 QIF MBD 作为唯一权威输入，不再把二维工程图中的标注与独立 STEP 模型进行概率映射。QIF 3.0 是 XML/XSD 数据模型，可同时组织产品几何与拓扑、Features、Characteristics、DatumDefinitions、DatumReferenceFrames、图形 PMI、测量计划与结果。每个对象的持久 ID 构成机器可读的数字主线。

## 权威语义关联

本系统沿以下链路解析制造约束：

`CharacteristicNominal → CharacteristicDefinition → FeatureNominal → FeatureDefinition → EntityInternalIds → topology Face → Surface`

- CharacteristicDefinition 保存公差值、材料条件、公差带和 DatumReferenceFrameId。
- CharacteristicNominal 通过 FeatureNominalIds 指向受控特征。
- FeatureNominal 通过 FeatureDefinitionId 获得孔、槽、平面、圆柱等定义，并通过 EntityInternalIds 直接指向拓扑 Face。
- DatumDefinition 也通过 FeatureNominalIds 指向基准特征；DatumReferenceFrame 按 PRIMARY、SECONDARY、TERTIARY 保存优先级。

因此，这里没有“算法猜测哪个标注属于哪个面”的环节。只要 QIF 的内部引用完整，关联状态就是 `authoritative_qif`，同时保留 QIF Characteristic、Feature、Datum 和 Face ID 供 CAPP、检测与 Skin Model Shape 追溯。

## 文献依据与研究接口

Rezaei Aderiani 等在 *Model-based definition in computer aided tolerance analyses* 中指出，MBD 的关键不是三维模型的可视化，而是 PMI/GD&T 作为几何特征的机器可解释属性；QIF 可交换几何、拓扑、测量特征、GD&T、测量计划和统计结果。来源：https://doi.org/10.1016/j.procir.2022.10.016

Roth 等在 *Linking Model-Based Definition and Non-Intrusive Finite Element Analysis for Automated Variation Simulation* 中利用 QIF 的 Face、Feature 和 Characteristic 语义关联，将公差传播到网格偏差模型，并按基准依赖顺序处理特性。该工作也指出，形状偏差可进一步接入 Skin Model Shape 形貌策略。来源：https://doi.org/10.1016/j.cad.2025.104003

官方 QIF Community Hub 提供 schema browser、QIF 3.0 样例、验证器入口和多语言绑定：https://qifstandards.org/community-hub/

## 本项目的边界

内置解析器执行安全 XML 解析、QIF 命名空间、持久 ID 唯一性、引用完整性和 `n` 计数审计，并利用 Curve12 参数边界与解析 Surface23 重建可旋转网格。发布或交换前仍应使用 DMSC 官方 QIF 验证工具完成 XSD/XSLT 一致性验证。若输入 QIF 缺少 FeatureNominalIds、EntityInternalIds 或装配约束，系统必须显式列为缺链，不能由大模型补造权威关联。

