# 客訴圖像 · Lakehouse 分層治理與 Data Pipeline 實作

客訴截圖 Medallion 管線（Bronze → Silver → Gold）· 示範 `dataset_id=drinks`

**問題**：客訴散落在截圖裡，難以結構化分析。  
**做法**：OCR → **Medallion** → 可核准發行之痛點快照，供下游商業分析與 ML 使用。  
**示範**：手搖飲 50 張深色 UI 截圖。

本 repo **做到核准發版為止**；商業分析平台與 ML 訓練管線刻意不實作（見路線圖末端 Node）。  
技術：**Flask · PySpark 3.5 · Delta Lake · MinIO · Tesseract · Jieba · Docker**

---

## 畫面預覽

以下為 PoC 實際畫面（`dataset_id=drinks`）。無法本機啟動時，可先由此了解管線與 Dashboard 產出。

### 管線（Bronze → Silver → Gold）

Medallion 各層實際操作頁：OCR 寫入、銀層分詞、金層 TF-IDF 落盤；各層可獨立重建。

![管線：Bronze → Silver → Gold](meeting_png/pipeline.png)

### 痛點正式版（核准發行）

Dashboard **正式版**：讀取 manifest 核准之 `topic_snapshot`（商業痛點主軌，非 TF-IDF 探索結論）。

![Dashboard 正式版：痛點主題分類](meeting_png/Dashboard_pulish.png)

### 探索軌（TF-IDF / PMI）

Dashboard **探索版**：TF-IDF 候選詞（Phase A）與 PMI 片語（Phase B），支援 `dev` 停用詞與規則迭代。

![Dashboard 探索版：TF-IDF 與 PMI](meeting_png/Dashboard_explore.png)

### 快照對照

多個 `snapshot_at` 痛點頻率對照，驗證調參前後差異與管線可追溯性。

![痛點主題快照對照](meeting_png/Dashboard_explore_snapshot.png)

---

## 管線路線圖

```mermaid
flowchart LR
  N1[上傳] --> N2[Bronze OCR]
  N2 --> N3[Bronze 篩選]
  N3 --> N4[Silver 入口]
  N4 --> N5[Silver 轉換]
  N5 --> N6[Gold 痛點]
  N5 --> N7[Gold 探索]
  N6 --> N8[核准發版]
  N8 --> N9[商業分析]
  N8 --> N10[ML 訓練]
  N6 -. PoC 驗收 .-> DASH[Dashboard]
```

> 維運橫切：Resource Guard、外部探針、`pipeline_guardian.py` 比對發行契約（`manifests/`）。

### 節點說明

| Node | 功用（錨點） |
|------|----------------|
| **上傳** | 只讓可信截圖進湖（`media_validation`） |
| **Bronze OCR** | 保留 OCR 原文，供稽核與重跑（`extracted_text`／`ocr_signature`） |
| **Bronze 篩選** | 硬失敗不污染主表（`OCR_ERROR_*`） |
| **Silver 入口** | 低品質列不進下游（`bronze/quarantine`、熔斷） |
| **Silver 轉換** | 產出可分析語料（`cleaned_text`／`tokens`、品質閘門） |
| **Gold 痛點** | 結構化客訴痛點，供對外結論（`topic_snapshot`、`analytics_tokens`） |
| **Gold 探索** | 支援規則／詞表迭代，不當發版結論（`dev` 停用詞、TF-IDF） |
| **Dashboard** | PoC 驗收入口：預覽試看版／正式版（`/`；非下游 BI 本體） |
| **核准發版** | 對外只認一批可追溯快照（**發行契約** `manifests/drinks.json`、`approved_snapshot_at`） |
| **商業分析** | 消費核准版痛點做決策／簡報（讀 `topic_snapshot`；分析平台不在本 repo）；**與 ML 併行下游** |
| **ML 訓練** | 以清洗語料／主題特徵作模型輸入（`未接入訓練管線`）；**與商業分析併行下游**，互不依賴 |

---

## 快速開始

1. 複製環境設定：`cp .env.example .env`（填入 MinIO 金鑰與位址）
2. 啟動（連外部 MinIO 時請改 `.env` 內 `MINIO_ENDPOINT`）：

```powershell
docker compose up --build
```

3. 開啟 **http://127.0.0.1:5000**，`dataset_id` 選 **drinks**

本機含 MinIO 一鍵示範：

```powershell
docker compose -f "docker-compose(new_minio).yml" up --build
```

管線頁：`/pipeline/bronze` → `/pipeline/silver` → `/pipeline/gold` · 一鍵至金：`POST /delta/pipeline/to-gold/run`  
發行契約與核准快照 → [`manifests/README.md`](manifests/README.md)

---

## 主要 API（精選）

| 用途 | 方法 |
|------|------|
| 上傳截圖 | `POST /api/upload/images` |
| Bronze OCR | `POST /delta/ocr/bronze/run` |
| Silver ETL | `POST /delta/silver/ocr/run` |
| Gold ETL | `POST /delta/gold/run?dataset_id=drinks` |
| 一鍵至金層 | `POST /delta/pipeline/to-gold/run` |

完整路由見 `app.py`。寫入類 API 可設 `ADMIN_TOKEN`（見 `.env.example`）。

---

## 專案結構（精選）

| 路徑 | 說明 |
|------|------|
| `services/ocr_spark.py` | Bronze OCR |
| `services/spark_service.py` | Silver / Gold ETL |
| `services/bronze_quarantine.py` | 列級隔離與熔斷 |
| `services/pain_funnel.py` | 痛點漏斗 |
| `services/pipeline_guardian.py` | 發行契約與 manifest |
| `dic/` | 停用詞、Jieba、OCR 詞 |
| `tests/` | `pytest`（含 CI） |

---

## 開發與測試

```powershell
pip install -r requirements.txt -r requirements-dev.txt
pytest -q
```

Push / PR 至 `main` 或 `master` 時執行 GitHub Actions（`.github/workflows/ci.yml`）。

---

## 授權

個人作品集／學習專案；使用與再散布請自行評估依賴套件授權。

> 本 repo 目錄名 `flask_spark_delta_docker` 為歷史命名；不影響管線行為。
