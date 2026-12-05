# 标准与验证资料清单

本知识库只保存标准元数据、适用范围摘要和引用入口，不复制受版权保护的标准全文。

- ISO 1101:2017：形状、方向、位置和跳动几何公差的符号语言与解释规则。https://www.iso.org/standard/66777.html
- ISO 25178-2:2021：面形貌参数术语、定义与参数体系。https://www.iso.org/standard/74591.html
- ISO 23952:2020 / QIF：质量信息框架的数据模型方向；本项目以 QIF 3.0 的 XML、持久 ID、Features、Characteristics 和 DatumReferenceFrames 为主要接口。
- DMSC QIF Community Hub：提供 QIF 3.0 schema browser、样例、验证工具入口与语言绑定。https://qifstandards.org/community-hub/
- DMSC QIF Community GitHub：提供官方 QIF 3.0 样例、XSD 与绑定；本项目内置 NIST QIF 样例来自该仓库。https://github.com/QualityInformationFramework/qif-community
- NIST PMI 测试模型：用于验证 QIF/AP242 MBD 的几何、PMI 和下游互操作。https://www.nist.gov/el/systems-integration-division-73400/mbe-pmi-validation-and-conformance-testing-project

项目验收应分三层：XML/持久 ID 结构审计、Feature—Characteristic—Datum—Face 关联回归测试、DMSC 官方 XSD/XSLT 验证。只有外部验证通过后才能宣称 QIF 文件具有发布级标准一致性。
