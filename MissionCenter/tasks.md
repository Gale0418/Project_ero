# 任務清單

- [x] `ERO-01`: 建置 Atelier WebUI（FastAPI + SSE + Vanilla JS 雙主題工作檯）與本機 Gemma 4 E4B 調度
- [x] `ERO-02`: 實作單圖自動驗收、2×2 選秀、2～24 幕連環故事分鏡與歷史最佳版本保護回溯
- [x] `ERO-03`: 整合 `sd-forge-couple` 多人區域站位、ADetailer 修手修臉、畫前選擇題與動態專家團
- [x] `ERO-04`: 實作方案 ①「兩階段批次精描管線」（前端選單 + 單圖／選秀／故事全場 <= 1 次模型切換）
- [x] `ERO-05`: 修復實作審查發現之高風險缺陷（`models_match` 邊界、跨家族 VAE 清理、`GemmaService` 啟動不阻斷鎖、中斷不存殘影、Origin CSRF 防護、ComfyUI `ImageScale`/`CLIPSetLastLayer`）
- [x] `ERO-06`: 前端體驗優化（頂欄緊湊排版 1366×860 零裁切、下拉選單與進度條防閃爍、Keyed DOM 底片列、錯誤處理）
- [x] `ERO-07`: 建立 `tests/test_invariants_and_properties.py` 隨機化屬性與不變量測試（總計 66 項測試全綠）
- [x] `ERO-08`: 通過多專家對抗複驗（0 P0 / 0 P1）與 CodeRabbit CLI 全檔掃描（0 findings）
- [x] `ERO-09`: 精簡重寫 `README.md`、更新 `MissionCenter/` 並整理推送至 GitHub `main`
- [x] `ERO-10`: 新增太空船駕駛艙遙測儀表板（`🛰 駕駛艙 HUD`：階段耗時、`nvidia-smi` GPU 戰情、60s 波形示波器、分數曲線與模組 LED 燈排）並通過 67 項測試與實機 QA（0 P0 / 0 P1）
- [x] `ERO-11`: 版畫工作室美學精修（單列霧面玻璃浮動 Dock + `⋯ 更多` 選單、三欄黃金比例、單列駕駛艙卡片與 LED 燈排、四角校色標記、Lightbox 鍵盤切換、雙主題訂製細緻捲軸、SVG 朱印 Favicon 與未過審防誤標規則）並通過 141 項測試與雙主題實機 QA（0 P0 / 0 P1 / 0 P2）
