# LAB 21 · Nhóm

Tên nhóm: Cá nhân (Nguyễn Gia Bảo) · Lớp: L3A · Repo: K5-L3A-Track3-Day21-NguyenGiaBao-2A202603647-LoRASFT

| STT | Họ và tên | MSSV | Vai trò | Đã nộp link LMS |
|---|---|---|---|---|
| 1 | Nguyễn Gia Bảo (trưởng nhóm) | 2A202603647 | Thực hiện toàn bộ CP1–CP4 và các thí nghiệm Bonus | chưa |

# Cá nhân

## NguyenGiaBao-2A202603647

- Checkpoint đã làm: CP1, CP2, CP3, CP4 và các thí nghiệm Bonus (export `--no-template-kwargs`, so sánh `q_proj,v_proj` vs `all-linear` cùng số tham số, train cả 2 contract `tool + sql` kèm external regression, micro-sweep `r × lr`)
- Đã làm gì: Kiểm tra loss mask (CP1) và viết nhận xét; huấn luyện LoRA SFT trên `Qwen/Qwen3-0.6B` cho contract A trên Colab T4 (CP2); chạy so sánh công bằng base (`zero`/`few`/`many`) vs adapted (`zero`) kèm SQL regression trên toàn bộ 60 dev tasks với `k=3` (CP3); merge, convert & quantize GGUF (`f16`, `Q8_0`, `Q4_K_M`) và kiểm chứng round-trip trên `llama-server` (CP4); thực hiện các thí nghiệm Bonus và tổng hợp báo cáo `submission/REPORT.md`.
- Đóng góp: 100%
