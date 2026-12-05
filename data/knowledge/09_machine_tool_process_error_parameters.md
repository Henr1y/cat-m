# 机床—刀具—工艺参数与SMS误差建模

本文件只提供可追溯的研究先验和模型选择证据。厂商机床规格是容量边界，刀具厂商推荐值是特定产品、材料组和工况下的起始参数；两者都不能代替当前设备标定或过程能力试验。

## 铣削确定性公式

Sandvik Coromant 公制铣削公式给出：`n=vc*1000/(pi*Dcap)`、`vf=fz*n*zc`、`Q=ap*ae*vf/1000`、`Pc=ae*ap*vf*kc/(60*10^6)`、`Mc=Pc*30*10^3/(pi*n)`。数值计算必须同时保存变量、单位和来源，缺少有效直径、有效齿数或比切削力时不得虚构功率和扭矩。

来源：https://cdn.sandvik.coromant.com/files/sitecollectiondocuments/services/metal-cutting-e-learning/formulas-and-definitions/formulas-and-deinitions-for-milling-metric-enu.pdf

## 产品级刀具参数

Kennametal GOmill PRO KCU20 的官方应用数据按 ISO 材料子组、刀具直径、侧铣/槽铣分别给出切削速度和每齿进给。P0 钢侧铣示例的切削速度范围为 150–200 m/min，起始值 175 m/min；每齿进给随直径变化，槽铣建议在相应侧铣值上降低 20%。最长悬伸产品还要求降低径向吃刀量。只能在产品族、材料组和工况匹配时使用。

来源：https://www.kennametal.com/content/dam/final/kennametal/docs/application-data/gomillpro/gomill-pro-application-data_en.pdf

## 机床容量与误差状态

Haas VF-2 标准配置的官方容量包括 8100 rpm、22.4 kW、122 N·m@2000 rpm，以及 16.5 m/min 最大切削进给。这些数据可用于排除不可行的CAPP参数，但不能推出定位精度、体积精度或零件过程能力。

来源：https://www.haascnc.com/machines/vertical-mills/vf-series/models/small/vf-2.html

三轴机床误差模型应容纳每个线性轴的位置、两项直线度、三项角度误差，以及三对轴的垂直度，总计21个体积误差自由度。实际数值应来自激光干涉仪、多轴校准仪、球杆仪或其他有效标定。Renishaw的体积补偿说明覆盖线性、角度、直线度、滚转和垂直度；NIST 2023综述把几何、运动学、热、载荷、体积和不确定度统一纳入机床标定。

来源：

- https://www.renishaw.com/en/carto-add-ons--24159
- https://www.nist.gov/publications/machine-tool-calibration-measurement-modeling-and-compensation-machine-tool-errors

## 系统误差机理

机床、夹具和工件基准误差应通过统一的刀具—工件相对运动模型传播到加工Face。刀具挠曲必须绑定切削力、悬伸和刀具/刀柄柔度；夹紧变形必须绑定定位点、夹紧点、夹紧力、材料和当前中间几何；热误差应绑定环境、暖机状态、主轴负载和温度观测。没有这些输入时只允许输出带范围和低证据等级的先验，不能输出伪测量值。

来源：

- https://doi.org/10.1016/j.ijmachtools.2008.03.014
- https://doi.org/10.1016/j.ijmachtools.2011.01.009
- https://www.nist.gov/publications/thermal-issues-machine-tools

## 多工序SMS与公差闭环

每一道工序都应产生中间几何，并把机床运动、夹具和重新定位误差传播到下一阶段。最终SMS必须按原AP242/QIF特性执行虚拟计量。超差实例必须保留并计入预测失效率；闭环应修改CAPP资源、Setup或参数后重新仿真，不能通过丢弃超差样本伪造过程能力。

来源：https://doi.org/10.1016/j.procir.2020.05.178
