# Kết quả bước 3

| run | contract | mode | pass^1 | pass^k | format | prompt tok/call | tok/solved | label |
|---|---|---|---|---|---|---|---|---|
| base-tool-zero | tool | zero | 0.11 | 0.07 | 1.00 | 946 | 16378 | live |
| base-tool-few | tool | few | 0.29 | 0.25 | 1.00 | 1917 | 13690 | live |
| base-tool-many | tool | many | 0.36 | 0.27 | 1.00 | 4090 | 25752 | live |
| base-sql-few | sql | few | 0.28 | 0.15 | 0.66 | 471 | 1781 | live |
| adapted-tool-zero | tool | zero | 1.00 | 1.00 | 1.00 | 1056 | 3396 | live |
| adapted-sql-few | sql | few | 0.33 | 0.23 | 0.96 | 471 | 1555 | live |

```json
{
 "trained_contract": "tool",
 "best_base_prompt": "many",
 "k": 3,
 "pass_k": {
  "base_best": 0.2667,
  "adapted": 1.0
 },
 "tokens_per_solved": {
  "base_best": 25752,
  "adapted": 3396
 },
 "regression": {
  "contract": "sql",
  "base": 0.15,
  "adapted": 0.2333,
  "delta": 0.0833
 }
}
```
