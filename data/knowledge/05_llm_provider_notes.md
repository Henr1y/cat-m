# 大模型 API 选择记录（核对日期：2026-07-30）

系统用统一 OpenAI-compatible 客户端适配多个提供商，并保留完全离线的确定性 CAPP + 本地 RAG 路径。

## Gemini Developer API

Google 官方定价页列出了免费层，并显示 Gemini 2.5 Pro 的免费输入/输出 token；免费层数据可能被用于改进产品，且区域和速率限制适用。Gemini 还提供 OpenAI compatibility endpoint。因此它是当前项目最合适的“免费优先”候选，但敏感图纸不应在未完成数据治理评估时上传免费层。

- https://ai.google.dev/gemini-api/docs/pricing
- https://ai.google.dev/gemini-api/docs/openai

## OpenRouter Free Models Router

`openrouter/free` 会在可用免费模型中路由，适合零成本试验和降级，但底层模型可能变化，不适合要求严格可复现的论文对比或量产工艺决策。

https://openrouter.ai/openrouter/free

## DeepSeek

DeepSeek 官方 API 是计费服务而不是稳定免费 API；当前模型、价格和旧模型名的停用时间应以官方 pricing/change log 为准。它可作为低成本强推理备选，而不是“永久免费”承诺。

- https://api-docs.deepseek.com/quick_start/pricing
- https://api-docs.deepseek.com/updates/

## 豆包

保留现有 ARK API 兼容配置，避免迁移时破坏已经可用的系统。模型选择应通过本项目自有评测集比较：PMI JSON 忠实度、工序可执行性、参数幻觉率、引用正确率、Skin Model 因果链完整性，而不是只比较通用榜单。

