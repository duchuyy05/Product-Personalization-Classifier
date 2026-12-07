# Product Personalization Classifier

**Phân loại ảnh sản phẩm fixed / personalized bằng ứng dụng Windows và GPU RunPod.**

Product Studio giúp bộ phận quản lý sản phẩm lọc danh sách trước khi đưa lên sàn bán hàng. người dùng chỉ cần tải bộ ứng dụng, mở EXE, nhập URL và API key của dịch vụ RunPod đã triển khai, rồi chọn file CSV. Máy sử dụng app không cần GPU, Python hay Docker.

Kết quả giúp đội ngũ phụ trách phân nhóm, gắn hashtag và rà soát những thiết kế có tên riêng, mặt người hoặc cơ thể người trước khi sử dụng. App xuất dữ liệu để hỗ trợ quyết định; việc gắn hashtag và đăng sản phẩm do bộ phận phụ trách thực hiện.

**Chi phí tham khảo từ các lượt chạy thử của nhóm:** khoảng **0,40 USD / 5.000 ảnh**. Chi phí thực tế thay đổi theo GPU, cache model và thời gian xử lý.

![Giao diện Product Studio](docs/images/product-studio-overview.png)

## Vì sao phân tích bằng ảnh?

Khi thu thập sản phẩm để tham khảo ý tưởng thiết kế, dữ liệu lấy được thường chỉ có một số trường cơ bản và link ảnh. Những trường quan trọng như mô tả hoặc tùy chọn cá nhân hóa có thể thiếu, khiến việc chỉ dùng LLM đọc văn bản khó phân loại nhất quán.

Dự án chọn đọc trực tiếp hình ảnh bằng nhiều model chuyên từng việc: đọc chữ, tìm tên, tìm mặt, nhận diện vùng cơ thể và kiểm tra ngữ cảnh. Kết quả được tổng hợp theo quy tắc để giảm lượng ảnh phải mở thủ công.

## Fixed và personalized trong dự án

Hai nhãn dưới đây được dùng theo **quy ước sàng lọc nội bộ**:

| Nhãn | Cách hiểu và sử dụng |
| --- | --- |
| **fixed** | Nhóm mẫu thiết kế có sẵn; trên ảnh đã đọc thành công chưa phát hiện tên riêng, mặt hoặc hình cơ thể đủ điều kiện để đưa vào nhóm cần rà soát. |
| **personalized** | Nhóm có tên riêng hợp lệ, mặt người dạng ảnh chụp hoặc hình cơ thể vượt các bước kiểm tra. Đội quản lý xem lại để gắn nhãn phù hợp, kiểm tra nội dung hoặc tạm loại khỏi danh sách đăng bán. |
| **Trống** | Ảnh thiếu, không đọc được hoặc chưa đủ kết quả để kết luận. Xem nguyên nhân trong `note`. |

Chữ slogan, mặt anime, tranh tôn giáo và người mẫu đang mặc/cầm sản phẩm cần được phân biệt với nội dung cá nhân trong thiết kế. Các bộ lọc vẫn có thể nhận nhầm hoặc bỏ sót.

**Nhãn fixed không xác nhận ảnh được sử dụng tự do.** Công cụ không xác định quyền sử dụng ảnh, không bảo đảm tránh vi phạm bản quyền và không thay thế bước duyệt nội dung của doanh nghiệp.

## Luồng xử lý

```mermaid
flowchart LR
    CSV["CSV đầu vào<br/>Link ảnh sản phẩm"] --> APP["Ứng dụng Windows<br/>Chọn cột · Lọc dòng · Bỏ trùng"]
    APP -->|"Gửi URL qua HTTPS"| GPU["RunPod GPU<br/>Docker worker + các model"]
    SOURCE["Website / CDN<br/>lưu ảnh"] -->|"Worker tải ảnh"| GPU
    GPU -->|"Trả nhãn và ghi chú"| APP
    APP --> RESULT["CSV kết quả<br/>Phân nhóm · Gắn hashtag · Rà soát"]

    classDef input fill:#f3f4f0,stroke:#b3bfb1,color:#243a2d;
    classDef desktop fill:#e7f2e8,stroke:#39795b,color:#1e3d2c,stroke-width:2px;
    classDef worker fill:#eaf0f8,stroke:#527396,color:#233c55,stroke-width:2px;
    classDef result fill:#f7f0df,stroke:#b99a56,color:#56431b;
    class CSV,SOURCE input;
    class APP desktop;
    class GPU worker;
    class RESULT result;
```

CSV gốc và lịch sử được giữ trên máy người dùng. App gửi các nhóm URL ảnh đã chọn; worker trên RunPod tải ảnh, phân tích rồi trả kết quả. Cùng một URL chỉ được gửi một lần trong một tác vụ. Khi bật bỏ dòng trùng, dòng còn link ảnh mới vẫn được giữ.

Worker được đóng gói bằng Docker và phân phối qua Docker Hub. Model chạy trong worker; EXE đảm nhận giao diện, quản lý dữ liệu và kết nối. Trọng số tải từ Hugging Face và nguồn NudeNet đã cố định khi cache chưa có.

## Các model đang sử dụng

| Model | Công việc |
| --- | --- |
| **PP-OCRv6 Small — ONNX** | Tìm vùng chữ và đọc nội dung chữ trong ảnh. |
| **BERT NER — `dslim/bert-base-NER`** | Tìm ứng viên tên riêng trong nội dung OCR. |
| **GLiNER — `urchade/gliner_small-v2.1`** | Bổ sung nhận dạng tên, hỗ trợ phân biệt với tổ chức, địa danh hoặc từ thông thường. |
| **YuNet — OpenCV** | Tìm vùng mặt để kiểm tra tiếp. |
| **SigLIP2 — `google/siglip2-base-patch16-224`** | Xét ngữ cảnh ảnh: ảnh chụp, tranh, anime, mẫu có tên, hình cơ thể hoặc người mẫu quảng cáo. |
| **Community Forensics — `OwensLab/commfor-model-224`** | Ước lượng dấu hiệu AI ở những vùng mặt phù hợp. |
| **NudeNet 320n — ONNX** | Tìm một số vùng cơ thể như ngực/bụng; kết hợp ngữ cảnh để đưa vào nhóm cần rà soát. |

Các model cung cấp dấu hiệu; bộ quy tắc đưa ra kết luận. Pipeline hiện tại không gọi ChatGPT/Claude để phân loại ảnh, không yêu cầu API key của các dịch vụ đó. NudeNet chưa bao phủ mọi cơ thể mặc quần áo; điểm AI cũng không chứng minh nguồn gốc ảnh.

## Sử dụng ứng dụng

1. **Tải bộ Windows** từ mục Releases khi bản phát hành được cung cấp. Giải nén toàn bộ và mở `Product Studio.exe`; giữ nguyên các file đi kèm.
2. Vào **Cài đặt**, chọn loại kết nối, nhập endpoint URL và API key/token, rồi **Kiểm tra kết nối**. Với Serverless Queue, URL có dạng `https://api.runpod.ai/v2/ENDPOINT_ID`.
3. **Chọn CSV** và ánh xạ cột ảnh thiết kế hoặc ảnh dự phòng. Chỉ cần ít nhất một cột; tên cột có thể là `designs`, `thumbnail`, `picture` hoặc tên khác.
4. Chọn **toàn bộ / khoảng dòng**, thêm điều kiện lọc và bật/tắt bỏ dòng trùng URL theo nhu cầu.
5. Bấm **Xem trước → Bắt đầu xử lý**. Theo dõi số dòng, số ảnh, lỗi và nhật ký ngay trên giao diện.
6. **Xuất CSV** để tiếp tục lọc và duyệt sản phẩm. Có thể bật lưu ảnh khoanh vùng để kiểm tra chữ, mặt và vùng cơ thể.

File xuất giữ các cột nguồn của dòng được xuất, bổ sung `source_row_id`, `predicted_label`, tín hiệu chữ/tên/mặt và `note`. Lý do nhận diện cơ thể nằm trong `note`. Dòng trùng đã chọn loại không xuất ra; số dòng nguồn gốc được giữ để đối chiếu.

App lưu lịch sử, có tạm dừng/tiếp tục và tự thử kết nối lại khi mạng gián đoạn. Khả năng nhận tiếp kết quả còn phụ thuộc trạng thái và thời hạn lưu tác vụ trên RunPod. Lịch sử theo từng máy, chưa đồng bộ giữa người dùng.

## Cấu trúc mã nguồn chính

```text
.
├── README.md
├── .gitignore
├── multimodel_product_core.py       # Model, xử lý ảnh và quy tắc phân loại
├── docs/images/                     # Ảnh giao diện dùng trong README
└── product-tool/
    ├── Dockerfile                  # Build môi trường worker cho RunPod
    ├── Dockerfile.dockerignore     # Giới hạn file đưa vào build
    ├── backend/                    # API, tải ảnh, quản lý tác vụ và gọi model
    │   ├── requirements.txt        # Thư viện Python
    │   ├── tests/                  # Kiểm tra backend và quy tắc
    │   └── third_party/            # Giấy phép model phải giữ lại
    └── desktop/
        ├── src/                    # Giao diện React, CSS/Tailwind
        ├── electron/               # Đọc CSV, gọi API, lưu lịch sử và xuất file
        ├── shared/                 # Cấu trúc dữ liệu dùng chung
        ├── tools/                  # Khởi động Electron lúc phát triển
        ├── tests/                  # Kiểm tra CSV, mạng và giao diện
        └── package.json            # Thư viện, lệnh build và đóng gói EXE
```

**Công nghệ:** TypeScript, React, Tailwind CSS và Electron cho app Windows; Python, PyTorch/ONNX Runtime và FastAPI/RunPod SDK cho worker; SQLite cho lịch sử trên máy.

## Triển khai mã nguồn cho nhà phát triển

Phần này hướng dẫn sửa code, chạy thử và phát hành phiên bản mới. Người dùng chỉ cần mở bộ EXE và làm theo mục [Sử dụng ứng dụng](#sử-dụng-ứng-dụng).

### 1. App Windows, Docker và RunPod thực thi như nào

Dự án có hai chương trình phối hợp với nhau:

- **App Windows** chạy trên máy người dùng: hiển thị giao diện, đọc CSV, gửi URL ảnh, nhận kết quả và xuất CSV. Mã nguồn nằm trong `product-tool/desktop/`; khi đóng gói sẽ tạo bộ ứng dụng có `Product Studio.exe`.
- **Worker Python** chạy trên GPU RunPod: tải ảnh từ URL, chạy các model và quyết định nhãn. Mã nguồn chính là `multimodel_product_core.py` và `product-tool/backend/`.

**Dockerfile** là hướng dẫn đóng gói worker cùng Python và các thư viện cần thiết. Chạy **build** tạo ra một **Docker image**, tức gói môi trường và code tại thời điểm build. Chạy **push** tải gói đó lên **Docker Hub**. Sau đó, RunPod tải image về và khởi chạy thành **container** để xử lý ảnh trên GPU.

```mermaid
flowchart LR
    DESKTOP["Code desktop"] -->|"npm run package:dir"| EXE["Bộ ứng dụng Windows"]
    WORKER["Code Python + Dockerfile"] -->|"docker build"| IMAGE["Image trên máy phát triển"]
    IMAGE -->|"docker push"| HUB["Image trên Docker Hub"]
    HUB -->|"Triển khai endpoint"| RUNPOD["Worker chạy trên GPU RunPod"]
    EXE <-->|"Gọi API / trả kết quả"| RUNPOD
```

Máy build image cần Docker Desktop; GPU dùng để phân loại ảnh nằm trên RunPod. Trọng số model được worker tải khi khởi động nếu chưa có cache.

### 2. Chỉnh sửa chức năng

**Phần ứng dụng Windows:**

| Muốn thay đổi | File cần xem và sửa |
| --- | --- |
| Nội dung màn hình, nút bấm, màn Cài đặt, lịch sử và tiến trình | `product-tool/desktop/src/App.tsx` |
| Màu sắc, font, khoảng cách và bố cục | `product-tool/desktop/src/styles.css` |
| Đọc CSV, tách URL ảnh, lọc dòng và bỏ dòng trùng | `product-tool/desktop/electron/csv.ts` |
| Gộp kết quả nhiều ảnh thành một sản phẩm, nội dung CSV xuất ra | `product-tool/desktop/electron/aggregation.ts`; danh sách cột xuất nằm trong `product-tool/desktop/shared/contracts.ts` |
| Chia nhóm ảnh để gửi, tạm dừng/tiếp tục và khôi phục khi mất mạng | `product-tool/desktop/electron/jobs.ts` |
| Gọi API RunPod, kiểm tra kết nối và xử lý lỗi mạng | `product-tool/desktop/electron/transport.ts` |
| Lưu lịch sử hoặc cấu hình kết nối trên máy | `product-tool/desktop/electron/database.ts` và `product-tool/desktop/electron/settings.ts` |
| Thêm chức năng cần mở file hoặc gọi Electron từ giao diện | `product-tool/desktop/electron/main.ts`, `product-tool/desktop/electron/preload.cts` và `product-tool/desktop/shared/contracts.ts` |
| Thư viện JavaScript, phiên bản app và lệnh đóng gói | `product-tool/desktop/package.json`; khi đổi thư viện hoặc phiên bản, cập nhật cả `package-lock.json` bằng npm |

**Phần worker phân loại ảnh:**

| Muốn thay đổi | File cần xem và sửa |
| --- | --- |
| Model sử dụng, cách đọc chữ/tìm mặt và ngưỡng tin cậy | `multimodel_product_core.py`: `MODEL_SPECS`, `Config` và `ModelBundle` |
| Quy tắc tên/mặt/cơ thể dẫn đến nhãn `fixed` hoặc `personalized` | `multimodel_product_core.py`: `name_decisions`, `face_decisions`, `body_decisions` và `classify_features` |
| Cách worker nạp model và nối pipeline với dịch vụ | `product-tool/backend/engine.py` |
| Xử lý yêu cầu của RunPod Serverless Queue | `product-tool/backend/serverless.py`; API HTTP riêng nằm trong `product-tool/backend/app.py` |
| Quản lý tác vụ và lưu trạng thái ở worker | `product-tool/backend/service.py` và `product-tool/backend/store.py` |
| Biến cấu hình GPU, bật/tắt nhánh cơ thể, giới hạn ảnh và thời gian tải | `product-tool/backend/settings.py`; giá trị triển khai được nhập trong Environment Variables trên RunPod |
| Thư viện Python, môi trường CUDA/PyTorch và file đưa vào image | `product-tool/backend/requirements.txt`, `product-tool/Dockerfile` và `product-tool/Dockerfile.dockerignore` |

Ví dụ: đổi màu nút thì sửa `styles.css`; điều chỉnh trường hợp slogan bị nhận nhầm thành tên thì xem `name_decisions`; thay cách ghép kết quả các ảnh của một sản phẩm thì xem `aggregation.ts`.

Worker tạo `Config` trong `engine.py` và ghi đè một số giá trị bằng cấu hình triển khai. Vì vậy, đổi số GPU hoặc bật/tắt nhận diện cơ thể hãy dùng `WORKER_MAX_GPUS` / `WORKER_BODY_ENABLED` trên RunPod. Các ngưỡng như `ocr_min_score`, `ner_min_score`, `body_min_score` nằm trong `Config` của file core.

### 3. Chạy thử và đóng gói app Windows

Cài Node.js 22.15+ và npm, rồi mở PowerShell trong thư mục `Product-Personalization-Classifier` và chạy:

```powershell
cd product-tool/desktop
npm.cmd ci
npm.cmd run dev
```

- `npm.cmd ci`: cài đúng các phiên bản thư viện đã ghi trong `package-lock.json`. Chạy khi mới lấy source hoặc khi file khóa thư viện thay đổi.
- `npm.cmd run dev`: mở app từ mã nguồn để sửa và xem thử. Muốn phân loại ảnh thật, vào Cài đặt và kết nối tới worker RunPod đã triển khai.
- Sửa React/CSS có thể xem thay đổi ngay trong chế độ dev. Sau khi sửa code trong `electron/`, hãy đóng app, dừng lệnh dev bằng `Ctrl+C` rồi chạy lại để nạp code mới.

Sau khi sửa, chạy kiểm tra trong thư mục `product-tool/desktop`:

```powershell
npm.cmd run typecheck
npm.cmd test
```

Để tạo bộ ứng dụng Windows, đóng app đang chạy thử rồi chạy:

```powershell
npm.cmd run package:dir
```

Lệnh này tự build code và tạo thư mục `product-tool/desktop/release/win-unpacked/` chứa `Product Studio.exe` cùng các file đi kèm. Nén và gửi **toàn bộ thư mục này** cho người dùng. Nếu muốn tạo bộ cài Windows, dùng `npm.cmd run package`; kết quả cũng nằm trong `product-tool/desktop/release/`.

### 4. Build và push image worker bằng Docker Desktop

**Chuẩn bị:** mở **Docker Desktop đã đăng nhập tài khoản Docker Hub của bạn**, chờ Docker Engine chạy và dùng chế độ Linux containers. Terminal sẽ dùng thông tin đăng nhập đã lưu của Docker Desktop. Xem [hướng dẫn Docker Hub](https://docs.docker.com/docker-hub/quickstart/) nếu cần đối chiếu.

Mở PowerShell trong thư mục `Product-Personalization-Classifier`. Nếu đang ở `product-tool/desktop`, chạy `cd ../..` để quay lại. Thay `ten_docker_hub` trong hai lệnh dưới bằng tên tài khoản Docker Hub hoặc tổ chức mà bạn có quyền push; tên này có thể khác tài khoản GitHub.

**Bước 1 — Build image trên máy:**

```powershell
docker build --platform linux/amd64 -f product-tool/Dockerfile -t ten_docker_hub/product-personalizer:0.1.6 .
```

| Thành phần lệnh | Ý nghĩa |
| --- | --- |
| `docker build` | Đọc Dockerfile, cài thư viện và đóng gói code thành image. |
| `--platform linux/amd64` | Tạo image cho nền tảng Linux mà worker RunPod sử dụng. |
| `-f product-tool/Dockerfile` | Chọn file hướng dẫn build của dự án. |
| `-t ten_docker_hub/product-personalizer:0.1.6` | Đặt tên image: tài khoản/tổ chức, tên repository trên Docker Hub và tag phiên bản `0.1.6`. |
| Dấu `.` cuối lệnh | Lấy file từ thư mục hiện tại để build. Chạy lệnh trong thư mục `Product-Personalization-Classifier` để Docker tìm thấy cả file core và backend. |

Dockerfile hiện đưa file core và backend vào image. `Dockerfile.dockerignore` giới hạn các file được phép đưa vào quá trình build. Sau khi build thành công, có thể thấy image trong mục **Images** của Docker Desktop.

**Bước 2 — Push image vừa build lên Docker Hub:**

```powershell
docker push ten_docker_hub/product-personalizer:0.1.6
```

Tên và tag phải trùng với bước build. Push thành công nghĩa là image đã có trên Docker Hub để RunPod tải về. Bước tiếp theo là triển khai image đó trên RunPod.

### 5. Đưa image lên GPU RunPod và kết nối app

Trong RunPod Console, vào **Serverless**, tạo endpoint từ Docker image và chọn loại **Queue**. Nhập image đã push, ví dụ `docker.io/ten_docker_hub/product-personalizer:0.1.6`, chọn GPU và cấu hình biến môi trường như sau. Quy trình giao diện được mô tả trong [hướng dẫn triển khai image của RunPod](https://docs.runpod.io/serverless/workers/deploy).

| Biến môi trường | Giá trị | Ý nghĩa |
| --- | --- | --- |
| `APP_MODE` | `serverless` | Khởi động bộ nhận yêu cầu cho RunPod Queue. Cần đặt rõ vì Dockerfile mặc định là `http`. |
| `WORKER_MODE` | `real` | Dùng các model thật để xử lý ảnh. |
| `WORKER_MAX_GPUS` | `1` | Worker sử dụng tối đa một GPU; cấu hình cấp GPU trên RunPod cũng chọn một GPU cho mỗi worker. |
| `WORKER_BODY_ENABLED` | `1` | Bật nhánh nhận diện cơ thể; đặt `0` nếu muốn tắt. |

Giữ lệnh khởi động mặc định của image: `python -m backend`. Worker cần Internet để tải model lần đầu; theo dõi log để biết đang tải model, khởi tạo hay báo lỗi. Nếu dùng cache qua nhiều lần thay worker, cần gắn lưu trữ bền vững và đặt `WORKER_DATA_DIR` trỏ vào thư mục trên vùng lưu trữ đó.

Để kiểm tra trong phần gửi thử request của endpoint, dùng JSON:

```json
{"input":{"op":"info"}}
```

Khi kết quả có `ready: true` và `engine_mode: "real"`, worker đã sẵn sàng. Sau đó mở app Windows → **Cài đặt**, chọn **Serverless Queue**, nhập URL `https://api.runpod.ai/v2/ENDPOINT_ID` và API key RunPod, rồi bấm **Kiểm tra kết nối**. API key này là khóa truy cập RunPod; nhập trong app và cấp cho người dùng qua kênh riêng.

Chạy một nhóm ảnh nhỏ, kiểm tra nhãn và CSV xuất ra trước khi chạy hàng loạt. Chi phí GPU được tính vào tài khoản RunPod triển khai endpoint.

### 6. Sau khi sửa code, cần cập nhật phần nào?

| Bạn vừa thay đổi | Cách đưa thay đổi vào sử dụng |
| --- | --- |
| Giao diện, xử lý CSV, lịch sử hoặc cách gọi API trong `desktop/` | Chạy kiểm tra, đóng gói lại app và gửi bộ ứng dụng mới cho người dùng. |
| Model, quy tắc phân loại, code backend hoặc thư viện Python | Build image với tag mới, push lên Docker Hub, cập nhật image của endpoint RunPod và triển khai worker mới. |
| Cấu trúc dữ liệu trao đổi giữa app và worker | Kiểm tra và phát hành cả hai phần để chúng hiểu cùng định dạng yêu cầu/kết quả. |
| Giá trị biến môi trường trên RunPod | Lưu cấu hình và khởi chạy lại worker để nhận giá trị mới. |

Ví dụ sau khi sửa quy tắc trong `multimodel_product_core.py`, dùng tag mới `0.1.7` ở **cả lệnh build, lệnh push và cấu hình image trên RunPod**. Chờ worker mới sẵn sàng rồi tạo tác vụ mới trong app để kiểm tra kết quả. Khi phát hành worker, cập nhật `WORKER_VERSION` trong `product-tool/backend/__init__.py` và nhãn phiên bản trong `product-tool/Dockerfile` cho khớp tag.

Trong quy trình này, `git push` lưu mã nguồn lên GitHub; `docker build` đóng gói phiên bản code trên máy; `docker push` đưa gói lên Docker Hub; cập nhật endpoint mới đưa gói đó vào chạy trên GPU. Việc sửa file hoặc push lên GitHub chưa tự cập nhật worker đang chạy.

**Phiên bản hiện tại:** desktop `0.2.4`, worker `0.1.6`.

## Giới hạn và giấy phép

- Kết quả là gợi ý sàng lọc theo ảnh. Chữ nhỏ, ảnh nén, hình AI hoặc ngữ cảnh khó vẫn có thể làm model sai; cần thử thêm với nguồn dữ liệu thực tế trước khi xử lý hàng loạt.
- Không đưa API key, CSV công ty, lịch sử app, cache model hoặc trọng số vào repo. Bộ EXE nên phát hành qua Releases; Docker image lưu trên Docker Hub.
- Model và thư viện giữ giấy phép riêng. NudeNet đi kèm **AGPL-3.0**, được giữ tại `product-tool/backend/third_party/NUDENET_LICENSE.txt`; xem điều kiện trước khi phân phối hoặc triển khai cho công ty. File `THIRD_PARTY_NOTICES.txt` trong bộ source gọn ghi nguồn model và thông tin liên quan.
