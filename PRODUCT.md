# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

- 主要使用者是單機 Windows 創作者，使用 RTX 3060 12GB／32GB RAM，在其他程式持續運作時管理本地 AI 生成工作。
- 使用者希望以導演台方式操作提示詞、素材、seed、預覽、核准與定稿，不需要直接操作 ComfyUI node graph。

## Product Purpose

Project Ero 是本地生成導演台。第一階段把 MiniMax H3 影片工作流包成可理解、可回退、可監控的三階段流程：Quick Draft、Full Preview、Approved Final；既有圖片生成能力保留為 Image Lab，不得拿其他影片模型冒充 H3 預覽。

成功代表使用者能在一個介面裡建立 H3 任務、看見資源與階段、保留核准版本，並選擇保真增強或 H3 高品質重算。

## Positioning

Preview 與 Final 使用同一 MiniMax H3 模型家族，保留輸入、prompt snapshot、seed、workflow 與版本 provenance；產品不以跨模型低畫質代理來偽裝可預測的預覽。

## Operating Context

1. 文字或圖片輸入，建立 H3 Quick Draft。
2. 修改 prompt、seed、鏡頭與輸入素材，產生 Full Preview。
3. 核准某個版本後，分流為 Faithful Enhance 或 H3 Quality Rerender。
4. 保留 preview、final、workflow、log、manifest 與資源監控；失敗可診斷、可安全回退。

## Capabilities and Constraints

- 現有 stack：FastAPI＋靜態 HTML／CSS／JavaScript；本輪沿用，不引入前端框架。
- 完全本地；禁止雲端 fallback、MiniMax API 或其他影片模型自動代打。
- MiniMax H3 是影片生成唯一主要模型家族；Wan、LTX 不得作為 preview 或 final proxy。
- 已驗證的平衡候選：608×352、25 steps、Spectrum degree 4／warmup 5／bootstrap off；C1 原生 608×352／25 steps 必須保留作保真回退。
- 可用 RAM 低於 1GB、commit 達 98%、OOM／異常退出時中止自己啟動的工作；不得關閉使用者其他程式。
- 變更解析度、steps 或 Turbo 狀態後，即使 seed 相同也不保證內容一致；UI 必須明確提示。
- 本輪已建立可測的 H3 backend 契約、狀態模型與安全互動；真 runner 仍預設 disabled，不宣稱已有可生成的正式 H3 backend。C1/C2 均為 H3、LoRA none、text-only；核心 I2V 首尾幀（2 張）與 Reference-to-Video 多參考（最多 9 張）尚未由本批 preset 驗證，UI 予以禁用。H3 目前一次只允許一個 active job，runner 未回傳受 containment 驗證的 artifact 時不得標記完成，未注入 resource probe 時 fail-closed。
- H3 後處理以固定 allowlist 整合：Upscayl 720p（1280×720／24fps）為品質預設，RIFE v4.26 48fps 為可選 smooth 並產生獨立 artifact；FaceRefine 因實測 sharpness 下降與高成本維持 experimental/disabled，RTX VSR 因 NvVFX_CreateEffect code -2 維持 disabled。Project Ero 不接受後處理 executable、path、URL 或 flags，僅能透過已驗證 harness executor。

## Brand Commitments

- 名稱保留 Project Ero。
- 介面使用繁體中文，語氣聰明、親切、有少量 OWO／顏文字性格，但操作與錯誤訊息保持精準。
- 綁定「科幻感 OWO+」方向；科幻感不得犧牲可讀性、資訊層級或長時間操作舒適度。

## Evidence on Hand

- H3 實驗結果：`D:/AI影片/H3_Experiments/RainDance_2026-08-21/data/h3_m1_results_2026-08-22.md`。
- C0／C1／C2 原生、720p、接觸表、workflow、監控與 manifest 已保留於同一實驗目錄。
- 現有 Image Lab backend 與測試位於 `webui/app.py`、`webui/job_history.py`、`tests/`；既有行為不得因殼子重設計而被無關破壞。
- 尚無可宣稱的正式使用者案例、商業成效或完成版 H3 backend；介面示範資料必須標示為「介面預覽」。

## Product Principles

1. 同模型家族的可預測工作流，勝過跨模型的假預覽。
2. 核准版本永不覆寫；每個輸出都可追溯、比較與回退。
3. 品質優先、速度第二，資源安全是不可繞過的硬限制。
4. 複雜度由系統承擔；使用者操作的是導演決策，不是 node graph。
5. 未接線、未實測與 unknown 必須如實顯示，不用漂亮 UI 假裝完成。

## Accessibility & Inclusion

- 鍵盤可操作、可見焦點、語意化控制、足夠對比與 reduced-motion 支援。
- 狀態不只依賴顏色；錯誤、警戒與停機原因都提供文字說明。
