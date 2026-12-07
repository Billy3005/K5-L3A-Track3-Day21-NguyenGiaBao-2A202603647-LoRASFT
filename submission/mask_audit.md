# Mask audit · A-0002 · decision 3/4

Người dùng: Lo lx-0260 bi tre, doi sang xe khac phu hop giup toi.

## Phần được tính loss (37 / 1194 token)

```text
<tool_call>
{"name": "assign_vehicle", "arguments": {"shipment_id": "LX-0260", "vehicle_id": "XL-89"}}
</tool_call><|im_end|>
```

## Phần bị loại khỏi loss (trích)

```text
"customer_id": "C-002", "origin_hub": "CT1", "dest_city": "Cần Thơ", "status": "in_transit", "cold_chain": 0, "weight_kg": 1800, "promised_date": "2027-03-13", "vehicle_id": "XL-90"}
</tool_response><|im_end|>
<|im_start|>assistant
<tool_call>
{"name": "find_vehicles", "arguments": {"hub": "CT1", "vehicle_type": "truck", "min_capacity_kg": 1800}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
[{"vehicle_id": "XL-89", "type": "truck", "capacity_kg": 3000}, {"vehicle_id": "XL-87", "type": "truck", "capacity_kg": 5000}]
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>


```

| Kiểm tra | Kết quả |
|---|---|
| Tool result có bị tính loss không | False |
| Prompt lúc inference là prefix của text training | True |
| Số token supervised theo mode | {'decision': 37, 'all-assistant': 106, 'everything': 1194} |
| Render cả trajectory: số lượt có prefix đúng | 1/4 |

## Nhận xét của bạn

Ở chế độ `decision`, chỉ đúng **37 / 1,194 token (3.1%)** của quyết định cuối (`<tool_call>{"name": "assign_vehicle", ...}</tool_call><|im_end|>`) được tính loss, còn toàn bộ system prompt (luật vận hành và tool schema), câu hỏi người dùng, các lượt assistant trước đó, mọi `<tool_response>` và phần prefix `<|im_start|>assistant\n<think>\n\n</think>\n\n` đều bị gắn nhãn `-100` để loại khỏi loss. Các `<tool_response>` tuyệt đối không được tính loss vì đó là kết quả quan sát do môi trường/cơ sở dữ liệu SQLite trả về chứ không phải hành động của model; nếu tính loss lên chúng, model sẽ bị dạy học thuộc và tự bịa ra kết quả tool (hallucinated observation) thay vì chờ hệ thống thực thi thật. Ngoài ra, bảng kiểm tra cho thấy nếu render cả trajectory trong một dòng duy nhất (`all-assistant`, 106 token), chỉ **1/4** lượt assistant có prefix khớp lúc inference vì chat template của Qwen3 chỉ chèn khối `<think>\n\n</think>\n\n` rỗng ở lượt assistant cuối cùng, nên cắt mỗi quyết định thành một dòng là bắt buộc để đảm bảo `prompt_alignment_ok = True`. Nếu dùng mode `everything` (tính loss trên cả **1,194 / 1,194 token = 100%**), gần 97% gradient bị lãng phí để học lại đề bài, schema và câu hỏi của người dùng, đồng thời phá vỡ hành vi agent do phạt sai lên tool result.
