# 專案 — Project Ero · Atelier

- 目標: 打造結合本機無審核 Gemma 4 E4B（企劃／視覺驗收）與雙繪圖引擎（SD WebUI Forge / ComfyUI）的自動繪圖導演工作檯，兼具高穩定性、單頁零閃爍操作體驗與可驗證的不變量保護。
- 週期: Atelier v4.1 穩定發布版
- 標籤: FastAPI, Gemma-4-Vision, SD-WebUI-Forge, ComfyUI, Property-Testing, CodeRabbit
- 維護分支: `main` (`https://github.com/Gale0418/Project_ero.git`)

## 核心設計原則

- **兩階段批次精描（Phase-Batched Refiner）**: SDXL／Pony 等大模型常駐完成全數單圖／選秀／連環故事定稿後，全場最多切換 1 次模型至指定精描模型執行批次 `img2img` 轉畫風，避免 12 GB VRAM 反覆載卸載導致的時間浪費。
- **不變量與屬性測試保護**: 模型名稱比對絕不誤匹配空字串或版本小數點；跨架構（SDXL ↔ SD1.5）切換必定清除不相容 VAE 與 Pony／LoRA 遺留標籤；中斷取消絕不保存半去噪殘影圖；Prompt 正反向衝突破壞必定透過詞界正規與雙趟檢查消除。
- **純淨公開倉庫界線**: 模型權重（`.gguf` / `.safetensors`）、生成輸出、玩家工作坊資料與推論執行檔一律透過 `.gitignore` 排除，僅維護乾淨原始碼、文件與自動化測試。
