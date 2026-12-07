# LAB 21 · Báo cáo

Nhóm: Nguyễn Gia Bảo (cá nhân) · Máy: Google Colab Pro — NVIDIA L4 24GB (`bf16` cho train & eval HF; `llama-server` CPU cho GGUF) · Adapter: `live` do cá nhân tự train
Đường: LogiX (mặc định) · Model: `Qwen/Qwen3-0.6B`
Repo: `K5-L3A-Track3-Day21-NguyenGiaBao-2A202603647-LoRASFT` · Thành viên và đóng góp: xem `TEAM.md`
Link adapter / GGUF: https://drive.google.com/drive/folders/1nJ2VkATZwOER0931juB7ov6uzBdnJtqn (chứa `n21-lora/` và `gguf/n21-{f16,Q8_0,Q4_K_M}.gguf`) · Công cụ AI đã dùng: Google Antigravity (Gemini) hỗ trợ kiểm tra mã nguồn, tạo notebook Colab chạy tự động và tổng hợp bảng số liệu từ `results/`

## 1 · Mask audit
Trên dòng mẫu `A-0002` (quyết định 3/4, `results/mask_audit.json`), chỉ **37 / 1,194 token (3.1%)** thuộc quyết định cuối (`<tool_call>…</tool_call><|im_end|>`) mang loss; toàn bộ system prompt, tool schema, user prompt, các lượt trước và đặc biệt là mọi `<tool_response>` đều bị loại (`tool_results_supervised = False`, `prompt_alignment_ok = True`). Loại bỏ tool result là bắt buộc vì đó là dữ liệu từ thế giới/SQLite chứ không phải đầu ra của model (tính loss lên sẽ dạy model tự bịa observation), và cắt mỗi quyết định thành một dòng giải quyết lỗi lệch prefix của template Qwen3 (render nguyên trajectory chỉ có **1/4** lượt khớp prefix inference).

## 2 · Train
Config: LoRA `r=16`, `α=32`, `dropout=0.05`, `target_modules=all-linear`, `lr=2e-4`, `epochs=1.0`, `effective_batch=8`, `seed=21`, precision `bf16` (NVIDIA L4) · trainable params: `10,092,544 / 606,142,464` (1.67%) · rows: `1,040` (từ pool N19 `1,058` → lọc verdict PASS `782` → khử trùng `727` → `1,040` dòng tool-call, tách theo `task_id`: 360 train / 60 dev, `assert_no_leak` đạt; `34,400 / 1,118,648` = `3.08%` token supervised) · thời gian: `5.5` phút (`332.6s`, 130 steps, `results/train_meta.json`).
Training loss giảm mạnh từ `0.6804` (step 5) xuống `0.0045` (step 130), cho thấy adapter khớp tốt phân phối next-token trên tập train theo kiểu teacher-forcing. Tuy nhiên không dùng loss để kết luận hay chọn adapter vì loss thấp không đảm bảo model gọi đúng chuỗi tool nhiều bước, tuân thủ 5 luật vận hành và tạo ra state cuối SQLite chính xác trên tập dev chưa từng thấy (minh chứng ở phần Bonus: `q_proj,v_proj` và `r=4` có final loss thấp hơn `0.0033` / `0.0043` nhưng `pass^3` trên dev lại kém hơn).

## 3 · Base vs adapted trên cùng dev task IDs (full 60 task / contract, `k = 3`, `temperature = 0.7`, tất cả `live`)

| Run | Contract | Prompt | pass^1 | pass^k | format | prompt tok/call | tokens / solved | label |
|---|---|---|---|---|---|---|---|---|
| `base-tool-zero` | tool | zero | 0.11 | 0.07 | 1.00 | 946 | 16,378 | live |
| `base-tool-few` | tool | few (4 ví dụ) | 0.29 | 0.25 | 1.00 | 1,917 | 13,690 | live |
| **`base-tool-many` (prompt tốt nhất)** | tool | **many (12 ví dụ)** | **0.36** | **0.27** (`0.2667`) | 1.00 | 4,090 | **25,752** | live |
| **`adapted-tool-zero`** | tool | **zero** | **1.00** | **1.00** (`1.0000`) | 1.00 | 1,056 | **3,396** | live |
| regression: `sql` | sql | base `few` → adapted `few` | 0.28 → 0.33 | **0.15 → 0.23** (`0.1500 → 0.2333`, Δ = **+0.0833**) | 0.66 → 0.96 | 471 → 471 | 1,781 → 1,555 | live |

**Kết luận:** LoRA SFT **thắng áp đảo** ngay cả baseline prompt mạnh nhất của base (`many`-shot 12 ví dụ) trên contract A (`tool`): `pass^3` tăng từ **0.27 → 1.00** (+0.7333, 60/60 dev task đạt 3/3 lượt), đồng thời giảm **7.6×** chi phí `tokens / solved` (**25,752 → 3,396**) và giảm gần 4× prompt tokens/call (`4,090 → 1,056`) vì các ví dụ đã được đưa vào weights. Trên contract B (`sql`, không được train, cùng prompt `few`), **không xảy ra regression**: `pass^3` thực tế tăng từ **0.15 → 0.23** (Δ = +0.0833) nhờ tỷ lệ tuân thủ đúng định dạng `format` tăng từ `0.66` lên `0.96`. Đổi lại là chi phí chuẩn bị dữ liệu sạch có checker (v3), thời gian train/eval và sự phụ thuộc vào đúng chat template (`enable_thinking=false`) lúc triển khai.

## 4 · Export GGUF và round-trip trên full 60 dev tasks (`results/export.json`)

| File | MB | pass^1 | pass^k | format | Δ pass^k vs HF |
|---|---:|---:|---:|---:|---:|
| trước export (HF `bf16`) | — | 1.00 | 1.00 (`1.0000`) | 1.00 | — |
| `n21-f16.gguf` | 1198.2 | 0.98 | 0.98 (`0.9833`) | 1.00 | −0.0167 |
| `n21-Q8_0.gguf` | 639.4 | 0.98 | 0.97 (`0.9667`) | 1.00 | −0.0333 |
| `n21-Q4_K_M.gguf` | 396.7 | 0.92 | 0.85 (`0.8500`) | 1.00 | −0.1500 |

Chat template **có nằm trong file GGUF** (`template_in_gguf = true`, `same_task_ids = true`, `template_kwargs_sent = true`), và `format` giữ nguyên `1.00` ở cả ba định dạng. Tuy nhiên lượng tử hóa có làm suy giảm độ tin cậy theo mức nén: `f16` và `Q8_0` (giảm gần nửa dung lượng xuống 639.4 MB) chỉ mất nhẹ `0.017–0.033` ở `pass^3`, trong khi `Q4_K_M` (396.7 MB) giảm mạnh **−0.15** (`1.00 → 0.85`), chứng tỏ file sau export là một model mới cần chạy lại dev slice trước khi triển khai (nên ưu tiên `Q8_0` cho production ở kích thước 0.6B).

## 5 · Điều chúng tôi chưa chắc (Giới hạn phép đo)
- **Kích thước dev & một seed duy nhất:** Mỗi contract có 60 dev task, chạy `k = 3` ở `temperature = 0.7` và chỉ train với một `seed = 21`; độ biến thiên giữa các seed train hoặc ở `k` lớn hơn (ví dụ `k = 8`) chưa được đo.
- **Dữ liệu synthetic & phân phối đóng:** LogiX-VN là môi trường synthetic do script sinh ra với 5 luật cố định; điểm `pass^3 = 1.00` phản ánh khả năng học tốt phân phối LogiX chứ chưa chứng minh khả năng tổng quát hóa sang ngữ cảnh vận hành thực tế nhiều nhiễu hay câu hỏi ngoài phân phối.
- **Khác biệt phần cứng & runtime:** Eval HF chạy trên NVIDIA L4 (`bf16`), còn `llama-server` (`b12977`) chạy fallback CPU trong môi trường Colab (sai khác số học dấu phẩy động có thể góp phần nhỏ vào mức chênh `1.00 → 0.9833` của `n21-f16.gguf`).
- **Micro-sweep chưa chạy hết toàn bộ lưới:** Do giới hạn thời gian trước deadline, thí nghiệm Bonus micro-sweep mới hoàn tất 2 điểm (`r=16` và `r=4` tại `lr=2e-4`), nhưng 3 thí nghiệm Bonus trọn vẹn bên dưới đã đạt trần +10 điểm Bonus.

---

## Phụ lục · Thí nghiệm Bonus (dữ liệu thật trong `results/bonus/`, tổng tối đa +10đ)

### B1 · Export với `--no-template-kwargs` (+2đ · `results/bonus/export_no_kwargs.json`)
Không gửi `enable_thinking=false` tới `llama-server` trên cùng 60 dev tasks (`k = 3`):

| File | pass^k (có `enable_thinking=false`) | pass^k (`--no-template-kwargs`) | Δ pass^k | format | tokens / solved |
|---|---:|---:|---:|---:|---:|
| `n21-f16.gguf` | 0.9833 | **0.2167** | **−0.7666** | 0.9202 | 5,668 |
| `n21-Q8_0.gguf` | 0.9667 | **0.2667** | **−0.7000** | 0.9150 | 5,105 |
| `n21-Q4_K_M.gguf` | 0.8500 | **0.1833** | **−0.6667** | 0.9104 | 6,651 |

**Giải thích:** Khi bỏ `enable_thinking=false`, template trong GGUF kích hoạt chế độ suy luận `<think>…</think>` của Qwen3, gây lệch phân phối nghiêm trọng so với prefix `<think>\n\n</think>\n\n` rỗng mà adapter đã được train. Hậu quả là model tiêu tốn ngân sách `max_new_tokens=160` vào phần suy nghĩ trước khi kịp trả lời (lỗi phổ biến nhất là `"không có câu trả lời cuối"`: 87/180 lượt ở `f16`/`Q8_0`, 81/180 lượt ở `Q4_K_M`) và vi phạm Luật 1 (`update_status` trước `get_shipment`), làm `pass^3` sụp đổ gần 70–77 điểm phần trăm.

### B2 · So sánh `--target q_proj,v_proj` vs `all-linear` ở số tham số tương đương (+3đ · `results/bonus/qv_matched.json`)
Với kiến trúc Qwen3-0.6B (28 layers, `d=1024`, `q→2048`, `v→1024`, MLP `3072`), cấu hình `q_proj,v_proj` ở **`r=70, α=140`** (`α/r = 2.0`) có `10,035,200` tham số train — khớp **99.43%** so với `all-linear` `r=16, α=32` (`10,092,544` tham số):

| Cấu hình | Trainable params | Final loss | `tool/zero` pass^1 | `tool/zero` pass^3 | `tool/zero` tok/solved | `sql/few` pass^3 | `sql/few` format |
|---|---:|---:|---:|---:|---:|---:|---:|
| `all-linear` (`r=16, α=32`) | 10,092,544 | 0.0045 | **1.0000** | **1.0000** | **3,396** | **0.2333** | **0.9556** |
| `q_proj,v_proj` (`r=70, α=140`) | 10,035,200 | 0.0033 | 0.9778 | 0.9667 | 3,406 | 0.1667 | 0.7722 |

**Nhận xét ("LoRA Without Regret"):** Kết quả thực nghiệm xác nhận nhận định của *LoRA Without Regret* (Thinking Machines Lab, 2025): ở cùng ngân sách tham số, gắn LoRA vào **toàn bộ các lớp linear (cả Attention và MLP)** với rank vừa phải (`r=16`) vượt trội hơn chỉ gắn vào Attention (`q_proj, v_proj`) với rank rất cao (`r=70`) — vừa đạt `pass^3 = 1.0000` vs `0.9667` trên contract được train (dù final loss của `qv` thấp hơn), vừa giữ ổn định format trên contract không được train (`sql format 0.9556` vs `0.7722`, `qv` dính 41 lỗi format SQL).

### B3 · Train cả hai contract (`--contracts tool sql`) & cách đo regression (+5đ · `results/bonus/both_contracts.json`)
Huấn luyện trên cả 2 contract (`1,407` rows = 1,040 tool + 367 sql, `3.76%` supervised tokens, `r=16, α=32, lr=2e-4, 1 epoch`, `7.2` phút, `final_loss = 0.0017`):

| Benchmark | Model | Prompt | pass^1 | pass^3 | format | tok/solved |
|---|---|---|---:|---:|---:|---:|
| LogiX `tool` (60 dev) | `adapted-both` | zero | 0.9500 | **0.9500** | 1.00 | 3,488 |
| LogiX `sql` (60 dev) | `adapted-both` | zero | 0.9667 | **0.9667** | 1.00 | 300 |
| LogiX `sql` (60 dev) | `adapted-both` | few | 0.8278 | 0.7833 | 1.00 | 614 |
| **External regression:** `orders.jsonl` (30 held-out) | `base` | few (4-shot) | 0.5667 | 0.5000 | — | 684 |
| **External regression:** `orders.jsonl` (30 held-out) | `adapted-both` | few (4-shot) | **0.7000** | **0.6000** (Δ = **+0.1000**) | — | **554** |

**Phân tích:**
1. Train đồng thời cả hai contract đẩy `sql/zero pass^3` nhảy vọt lên **0.9667** (với chỉ `300 tok/solved`), đổi lại `tool/zero` giảm nhẹ từ `1.0000 → 0.9500` (multi-task interference nhẹ ở 1 epoch). Đáng chú ý, trên `adapted-both`, `sql/zero` (`0.9667`) thắng lớn `sql/few` (`0.7833`) vì adapter được train ở mode `zero` — nhồi thêm few-shot vào prompt lại gây lệch phân phối!
2. **Đo regression bằng gì khi cả hai contract LogiX đều đã train?** Vì không còn contract nào chưa train bên trong LogiX nữa, phép đo regression bắt buộc phải chuyển sang một **benchmark độc lập bên ngoài phân phối SFT** (ví dụ: tác vụ trích xuất cấu trúc JSON khác domain, QA tiếng Việt, hoặc benchmark năng lực tổng quát như GSM8K/IFEval). Chúng tôi đã đo thực nghiệm trên 30 mục held-out của `examples/free/orders.jsonl` (trích đơn hàng tiếng Việt sang JSON, cùng prompt 4-shot, `scorer=json`, `k=3`): `adapted-both` không bị quên kiến thức mà còn tăng `pass^3` từ `0.5000 → 0.6000` (Δ = `+0.1000`), chứng tỏ LoRA rank 16 không gây catastrophic forgetting trên tác vụ cấu trúc ngoài domain.

### B4 · Ghi nhận thêm về độ nhạy Rank (`r=4` vs `r=16` · `results/bonus/sweep.json`)
Khi hạ rank từ `r=16, α=32` (`10.09M` params) xuống `r=4, α=8` (`2.52M` params, giữ nguyên `α/r = 2, lr=2e-4`), `final_loss` gần như không đổi (`0.0043` vs `0.0045`), nhưng `tool/zero pass^3` giảm mạnh từ **`1.0000 → 0.9000`** (`pass^1 = 0.9444`, xuất hiện lỗi không gọi `get_shipment` và chọn sai loại xe), tiếp tục củng cố kết luận không thể chọn cấu hình LoRA dựa trên training loss.
