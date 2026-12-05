# 可追溯切削参数与工艺知识治理

## 参数必须作为相关量保存

铣削数据库不能只存一个转速或进给值。Sandvik Coromant 的公制公式把切削速度、有效切削直径、
转速、每齿进给、有效齿数、工作台进给、轴向/径向切深、材料去除率、功率和扭矩关联起来：

- `n = vc × 1000 / (π × Dcap)`；
- `vf = fz × n × zc`；
- `Q = ap × ae × vf / 1000`；
- `Pc = ae × ap × vf × kc / (60 × 10^6)`。

因此CAPP中的ParameterWindow应保存单位、材料组、刀具有效直径、有效齿数、径向/轴向啮合、
悬伸、冷却、机床转速/功率/扭矩边界和来源日期，再在具体工序上计算，而不是检索一个孤立rpm。

一手来源：
https://cdn.sandvik.coromant.com/files/sitecollectiondocuments/services/metal-cutting-e-learning/formulas-and-definitions/formulas-and-deinitions-for-milling-metric-enu.pdf

## 平均切屑厚度与啮合

Seco指出，切削温度、切削力、切屑形成/排出、刀具寿命、磨损和振动均受切削刃几何与平均切屑
厚度关系影响。因此从刀具目录得到的每齿进给不能脱离径向啮合、主偏角和实际刀路直接使用。
高动态粗加工还必须控制刀具接触弧和平均切屑负荷。

一手来源：
- https://www.secotools.se/article/the_role_of_average_chip_thickness_in_milling_oper_22d4386
- https://www.secotools.com/article/advanced_roughing_strategies___faster_through_opti
- https://www.secotools.com/article/machining_calculators?language=en

## 产品级推荐值的证据边界

Kennametal和Mitsubishi Materials提供与具体刀具系列、刀具直径、材料组和加工方式绑定的起始
切削速度/每齿进给或tooling sheet。这类值可以进入候选参数窗口，但不得推广为不同刀具的通用
过程能力，也不能替代首件试切、刀具寿命、颤振、温升和测量系统验证。

一手来源：
- https://www.kennametal.com/content/dam/final/kennametal/docs/application-data/harvi-ii-te/harvi-ii-te-application-data_en.pdf
- https://www.mitsubishicarbide.net/contents/mhg/enuk/html/product/technical_information/
- https://www.mitsubishicarbide.net/webcatalog/OMD01F001BLogic.do?gng_rykshu=enus&inch=M&mkt_rykshu=mmus

## RAG使用规则

1. `formula` 可用于确定性计算，但变量必须齐全且单位一致。
2. `manufacturer_starting_window` 只生成候选，不得输出“保证精度”。
3. `machine_specification` 只用于行程、转速、功率和接口的物理筛选。
4. `process_capability` 必须绑定机床资产、刀具组件、材料批次、夹具、程序版本、测量系统和样本。
5. 来源缺少材料组、刀具订货号或应用方式时，LLM必须要求工艺员核定。
