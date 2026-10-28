# Serve Qwen3.5-9B bằng llama.cpp (RTX 3050 6GB)

- Model: `unsloth/Qwen3.5-9B-GGUF:Q4_K_M`, đã tải và cache sẵn, không tải lại.
- Chạy toàn bộ trên GPU, không đọc ảnh, tắt thinking. Tốc độ khoảng 16 tok/s, VRAM dùng khoảng 5.8GB (context 32k).
- API chuẩn OpenAI: `http://127.0.0.1:8080/v1`, header `Authorization: Bearer <API_KEY>`

## 1. Bật server

Mở PowerShell rồi chạy (cửa sổ phải để mở suốt lúc dùng):

```powershell
C:\llama\llama-server.exe -hf unsloth/Qwen3.5-9B-GGUF:Q4_K_M --no-mmproj -ngl 99 -c 32768 -fa on -ctk q8_0 -ctv q8_0 -np 1 --jinja --reasoning off --host 127.0.0.1 --port 8080 --api-key sk-1
```

Server sẵn sàng khi log hiện `listening on http://127.0.0.1:8080`.

Nếu muốn chạy ẩn trong nền (đóng cửa sổ cũng không sao), log ghi vào `C:\llama\server.log`:

```powershell
Start-Process C:\llama\llama-server.exe -ArgumentList '-hf unsloth/Qwen3.5-9B-GGUF:Q4_K_M --no-mmproj -ngl 99 -c 32768 -fa on -ctk q8_0 -ctv q8_0 -np 1 --jinja --reasoning off --host 127.0.0.1 --port 8080 --api-key sk-1' -RedirectStandardError C:\llama\server.log -WindowStyle Hidden
```

Ý nghĩa các tham số:

| Tham số | Ý nghĩa |
|---|---|
| `--no-mmproj` | bỏ phần đọc ảnh, tiết kiệm khoảng 0.9GB VRAM |
| `-ngl 99` | đưa toàn bộ layer lên GPU (bỏ cờ này thì llama.cpp tự để bớt layer trên CPU, chậm còn khoảng 5 tok/s) |
| `-c 32768` | độ dài context 32k (1 câu WearableQA trung vị ước tính ~22-28k token; đã test prompt 21k token chạy ổn); bị lỗi hết VRAM thì giảm xuống 16384 |
| `-fa on` | bật flash attention, giảm bộ nhớ khi xử lý prompt dài |
| `-ctk q8_0 -ctv q8_0` | nén KV cache xuống 8-bit (giảm ~một nửa VRAM cho context, chất lượng gần như không đổi) |
| `-np 1` | mỗi lúc chỉ xử lý 1 request, request khác xếp hàng |
| `--reasoning off` | tắt thinking cho trả lời nhanh; đổi thành `on` khi cần suy luận kỹ |
| `--api-key` | key để gọi API; **đổi `sk-1` thành key dài** trước khi public |

## 2. Tắt server

- Nếu chạy trong cửa sổ PowerShell: bấm `Ctrl + C`.
- Nếu chạy ẩn (hoặc không biết nó đang chạy ở đâu):

```powershell
Stop-Process -Name llama-server
```

Kiểm tra đã tắt chưa: `Get-Process llama-server` báo lỗi "Cannot find a process" là đã tắt.

## 3. Test

- Trình duyệt: mở http://127.0.0.1:8080 (giao diện chat có sẵn).
- Python: `python C:\Users\Admin\Desktop\harmness_health\archive\legacy_scripts\test_llm.py "câu hỏi"`

## 4. Public cho máy khác dùng (tuỳ chọn)

Mở thêm một cửa sổ PowerShell khác (server vẫn phải đang chạy):

```powershell
winget install Cloudflare.cloudflared   # chỉ cần cài lần đầu
cloudflared tunnel --url http://localhost:8080
```

Lệnh in ra URL `https://xxx.trycloudflare.com`, máy khác gọi `https://xxx.trycloudflare.com/v1` kèm API key.
URL đổi mỗi lần chạy lại tunnel. Tắt tunnel: `Ctrl + C`.

Nếu chỉ cần dùng trong cùng mạng LAN: đổi `--host 127.0.0.1` thành `--host 0.0.0.0`, máy khác gọi `http://<IP-máy-này>:8080/v1`, nhớ cho phép qua Firewall.

## 5. Lỗi thường gặp

- **Hết VRAM** (`out of memory` / `failed to allocate`): giảm `-c` xuống 4096, hoặc tắt các app/game đang dùng GPU.
- **Chậm bất thường**: chạy `nvidia-smi`, VRAM phải khoảng 5.8GB; thấp hơn nhiều là đang thiếu `-ngl 99`.
- **Port 8080 bị chiếm**: server cũ chưa tắt, chạy `Stop-Process -Name llama-server` rồi bật lại.
