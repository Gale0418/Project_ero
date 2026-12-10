# 架構決策紀錄 (ADR)

## ADR-01: 兩階段繪圖採用「同模型批次定稿 → 單次切換精描」而非單雙模型並駐顯存／記憶體
- **背景**: 主機配備 RTX 3060 12 GB VRAM 與 32 GB 系統 RAM，其中無審核 Gemma 4 E4B Q8 已佔用約 8 GB RAM。SD WebUI Forge 的 `forge_model_reload()` 每次換檔皆清空模型並重讀，不保留多模型在 CPU RAM。
- **決策**: 在單圖／選秀／連環故事階段先由主力模型常駐完成全部構圖與 Gemma Vision 驗收，確認後才於 `_run_phase2_refiner_batch` 統一切換 1 次模型對定稿批次做低重繪 `img2img`。
- **影響**: 10 幕連環故事由 20 次換模型降至最多 1 次，免去硬體 OOM 與虛擬記憶體抖動。

## ADR-02: 跨架構切換必須同時驗證模型家族、VAE 與品質標籤
- **背景**: SDXL／Pony 與 SD1.5 的 VAE 張量通道與品質咒語（`score_9`、Pony/XL LoRA）不相容；舊版子字串比對會將 `kawaii`/`waifu` 誤判為 `"wai"` (SDXL)，且 `"" in name` 導致空字串誤匹配。
- **決策**: 採用詞界正規 `_WAI_WORD_RE`、僅剝除已知副檔名的 `models_match()`、雙向 `_vae_conflicts_with_family()` 主動清空舊架構 VAE，並在 Phase 2 前透過 `_adapt_prompt_for_model()` 剝離不相容 `<lora:...>` 與 Pony 權重標籤。

## ADR-03: 以形式不變量與種子隨機屬性測試鎖定歷史缺陷
- **決策**: 將所有曾發生的回歸錯誤（SSE UTF-8 亂碼、正反向標籤衝突、單冠軍指標不一致、路徑穿越、中斷後保存半成品圖、Phase 2 取消續跑總表）全數收斂至 `tests/test_invariants_and_properties.py`，確保未來重構不破壞既定契約。
