# 面向公差的 CAPP 数据组织

工艺知识库至少需要六个互相关联的层次：材料与热处理、加工特征、候选工艺链、设备能力与工作空间、刀具/夹具选择、检测资源与过程能力。单独保存“某工序典型 Ra”不足以生成可投产 CAPP，因为相同工序名称下的材料组、刀具牌号、有效直径、悬伸、冷却、装夹刚度和机床状态会显著改变结果。

## 推荐实体

- Part、Material、HeatTreatment、MachiningFeature、Datum、PMIRequirement。
- Process、Operation、Setup、Fixture、Machine、ToolAssembly、CuttingInsert。
- ParameterWindow、CapabilityEvidence、MeasurementPlan、InspectionResource。
- DefectMode、VariationSource、SurfaceSignature、SkinModelRule。
- Standard、Manual、Paper、ShopTrial、MeasurementDataset 作为可追溯证据。

## 参数治理

Sandvik 的公制铣削公式给出 `vf = fz × n × zc`、`vc = π × Dcap × n / 1000` 等关系。数据库不应只保存孤立的 rpm，而应保存 vc、fz、有效直径、刃数和公式，再由具体刀具与机床约束计算。来源：

https://cdn.sandvik.coromant.com/files/sitecollectiondocuments/services/metal-cutting-e-learning/formulas-and-definitions/formulas-and-deinitions-for-milling-metric-enu.pdf

设备网页中的行程、最高转速、功率和刀库容量是物理筛选条件，不等于可保证的几何精度。例如 Haas VF-2 标准配置的行程和主轴规格可进入设备表，但零件过程能力仍需实验室校准、热状态、夹具和测量系统数据：

- https://www.haascnc.com/machines/vertical-mills/vf-series/models/small/vf-2.html
- https://www.haascnc.com/machines/lathes/st/models/standard/st-20.html
- https://www.mazak.com/us-en/products/variaxis-j/

孔加工可把钻孔、铰孔和珩磨建成分层路线。铰孔通常是钻后小余量精加工，用于改善孔尺寸、形状和表面；是否还需珩磨取决于圆度/圆柱度、粗糙度与功能要求。来源：

- https://www.secotools.com/article/seco_holemaking_solutions_51298dc
- https://www.secotools.com/article/seco_reaming_solutions

所有跨材料的宽参数范围只能标记为 research starting window。量产工艺卡必须绑定材料牌号/状态、刀具订货号、刀具寿命状态、夹具、具体机床资产和验证批次。

