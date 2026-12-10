# 🎨 Project Ero — Atelier（印刷畫室工作檯）

結合 **Gemma 4 E4B（無審核視覺導演／評審）** 與 **SD WebUI Forge / ComfyUI** 的本機 AI 繪圖工作坊。  
只要用自然台灣繁體中文描述想法，系統會自動完成企劃拆解、出圖、看圖驗收、多輪迭代修正，並在畫壞時自動回溯保留歷史最高分版本。

---

## ✨ 核心特色

- **閉環自動驗收與版本保護**：Gemma Vision 依需求逐項檢查畫面與手部結構，未達標自動調整提示詞或 `img2img` 修補；若後續愈修愈歪，自動停止並回溯最佳版本。
- **兩階段批次精描（Phase-Batched Refiner）**：先讓大型模型（如 SDXL／Illustrious）畫完單圖或全套連環故事並通過驗收，**全程僅切換 1 次模型**至指定精描模型批次轉畫風，兼顧構圖準度與切換效能。
- **四大工作模式**：單圖自動驗收（預設目標 90 分）、2×2 選秀海選、自訂幕數（2～24 幕）連環故事分鏡與總覽拼圖、純聊天導演對話。
- **多人站位與細節救援**：支援 `sd-forge-couple` 區域站位隔離、衝突標籤清理（如雙人／靈異手互動與 `solo` 衝突處理）、ADetailer 修臉修手、畫前選擇題釐清、以及動態專家團討論與評審。
- **本機隱私與高效排程**：內建本機 `llama-server` 調度與記憶體檢查，支援和紙暖白／深夜炭墨主題、CPU 背景低優先模式、BOSS 偽裝終端與一鍵匯出 LoRA 訓練標籤組。

---

## 🚀 快速啟動

### 1. 前置環境
- Windows＋Python 3.10+
- 已安裝並啟動至少一個繪圖後端：
  - **SD WebUI Forge**（`http://127.0.0.1:7860`，建議加上 `--api` 與 ADetailer / `sd-forge-couple`）
  - 或 **ComfyUI**（`http://127.0.0.1:8188`）
- 本機無審核 Gemma 4 模型置於 `data/models/` 與推論執行檔 `tools/llama/`（可直接由畫室頂部欄一鍵啟動／停止）。

### 2. 啟動 Atelier 畫室
雙擊執行專案根目錄的 [`start_webui.bat`](start_webui.bat)，或於終端機執行：

```powershell
python -m uvicorn webui.app:app --host 127.0.0.1 --port 8000
```

接著用瀏覽器開啟 `http://127.0.0.1:8000/` 即可開始作畫。

*(若需以舊版 CLI 腳本批次執行 `data/story.json`，可使用 `python main.py`。)*

---

## 🧪 執行測試

在不連線真實 GPU 引擎與大模型的情況下，執行完整單元測試與隨機化屬性／不變量測試：

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```
