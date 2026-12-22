# Sentiment về vaccine Pfizer trên Twitter (12/2020 – 11/2021)

**Câu hỏi nghiên cứu.** Sentiment của người dùng Twitter về vaccine Pfizer/BioNTech thay đổi thế nào trong năm đầu triển khai tiêm chủng? Những thay đổi đó có gắn với các sự kiện cụ thể (phê duyệt, mũi tăng cường, cảnh báo an toàn) không? Và chuỗi sentiment có dự báo được không?

**Bản cập nhật:** mã hiện tại nội suy riêng trong từng cửa sổ train và chọn lại ARMA ở từng fold. Kết quả dự báo tính lại được lưu ở [results/SUMMARY.md](results/SUMMARY.md), kèm CSV và cấu hình. Nhãn LLM có sẵn được dùng lại; không gán nhãn lại hoặc xác thực bằng người trong lần cập nhật này.

## Tóm tắt kết quả

1. **Sentiment về Pfizer giảm đều suốt năm:** polarity (tỉ lệ tích cực − tỉ lệ tiêu cực) đi từ khoảng +0.37 (12/2020) xuống khoảng −0.04 (8–11/2021). Trend ước lượng là −0.037 mỗi 30 ngày.
2. **Đây là xu hướng chung của vaccine mRNA, không riêng Pfizer.** Moderna giảm cùng tốc độ (−0.035/30 ngày), và cả hai cùng gãy mạnh vào cuối tháng 7/2021 (Pfizer 28/7, Moderna 25/7). Chuỗi hiệu Pfizer − Moderna gần như không có trend (−0.006/30 ngày).
   - **Phần lớn mức giảm là giữa những tài khoản khác nhau.** Những tài khoản vẫn tiếp tục đăng tweet trở nên tiêu cực hơn một chút. Trong 7.750 tài khoản, 261 tài khoản xuất hiện ở cả đầu kỳ (12–3) lẫn cuối kỳ (8–11), và nhóm này đổi −0.08 (KTC 95%: −0.17 đến 0.00). Giữa các tài khoản chỉ xuất hiện một kỳ, mức đổi là −0.34 (−0.38 đến −0.31). Hai cách chọn kỳ rộng hơn cho −0.10 (−0.17 đến −0.03) và −0.05 (−0.11 đến 0.00) ở nhóm quay lại, so với −0.29 và −0.23 giữa các tài khoản khác nhau.
3. **Chưa phát hiện bước nhảy nào của Pfizer gắn với một sự kiện riêng lẻ.** Trong mô hình ITS, khoảng tin cậy 95% của cả 3 sự kiện đủ dữ liệu đều chứa 0 (|hiệu ứng| ≤ 0.034; p > 0.45). Các khoảng này rộng khoảng ±0.1, nên chưa thể loại trừ những thay đổi cỡ 0.1.
4. **Các so sánh giữa hai vaccine cho tín hiệu yếu:**
   - Sau khi FDA phê duyệt chính thức Pfizer, khoảng cách Pfizer so với Moderna tăng +0.11 (p Holm = 0.018). Tuy nhiên placebo test cho thấy đây là sự nới dần, không phải một bước nhảy đúng ngày.
   - Quanh đợt cấp phép mũi tăng cường Moderna, Moderna cải thiện tương đối +0.16 (p Holm = 0.001). Thay đổi bắt đầu sớm hơn ngày cấp phép khoảng một tuần.
5. **Dự báo phải được đánh giá theo từng cửa sổ train.** Xem bảng kết quả tính lại ở mục 5. AstraZeneca không đánh giá được ở các cửa sổ cuối vì thiếu ngày đủ dữ liệu.

## 1. Dữ liệu

| | Pfizer/BioNTech | Moderna | AstraZeneca |
|---|---|---|---|
| Từ khóa lọc | pfizer, biontech, comirnaty | moderna | astrazeneca, oxford, vaxzevria |
| Tweet khớp từ khóa | 22.914 | 48.752 | 7.919 |
| Tweet được gán nhãn (≤ 60/ngày) | 16.853 | 15.400 | 6.429 |
| Ngày đủ dữ liệu (≥ 20 tweet) | 309/347 | 253/347 | 125/347 |
| Tích cực / trung tính / tiêu cực | 37% / 40% / 23% | 45% / 36% / 19% | 31% / 47% / 22% |

- **Nguồn:** [All COVID-19 Vaccines Tweets](https://www.kaggle.com/datasets/gpreda/all-covid19-vaccines-tweets) trên Kaggle, khoảng 228k tweet thu từ Twitter API, từ 12/12/2020 đến 23/11/2021.
- **Một tweet có thể thuộc nhiều vaccine,** ví dụ tweet nhắc cả Pfizer lẫn Moderna.
- **Dữ liệu thiếu:** từ 23/4 đến 12/5/2021 dataset gần như không có tweet, và rải rác có thêm vài ngày thưa. Ngày có ít hơn 20 tweet được coi là **thiếu dữ liệu**. Trong phân tích giải thích, các ngày này để trống, không nội suy. Trong phần dự báo, chúng được nội suy để làm đầu vào cho mô hình nhưng **không** được dùng khi chấm điểm.

## 2. Gán nhãn sentiment bằng LLM

- **Model và cách hỏi:** `qwen2.5:7b` chạy cục bộ qua Ollama. Mỗi tweet được hỏi riêng: *"Cảm xúc tổng thể của tác giả là tích cực, trung tính hay tiêu cực?"*. Prompt hướng dẫn thêm rằng tin tức trung lập là trung tính và mỉa mai được tính theo nghĩa thật.
- **Đảm bảo kết quả ổn định:** đầu ra bị ràng buộc bằng JSON schema, đặt `temperature = 0` và seed cố định.
- **Tiền xử lý:** chỉ bỏ URL, @handle, ký hiệu `#` và `RT`; giữ nguyên chữ hoa, dấu câu và emoji.
- **Lấy mẫu:** mỗi ngày lấy ngẫu nhiên tối đa 60 tweet. Mục tiêu là tỉ lệ cảm xúc theo ngày, và một mẫu ngẫu nhiên vẫn ước lượng tỉ lệ đó không bị lệch.

**Đánh giá chất lượng nhãn.** Project không có tweet vaccine nào được người gán nhãn, nên chất lượng chỉ được đo trên tập test của **TweetEval sentiment** (SemEval-2017; nhãn do người gán; tweet chủ đề chung). Mẫu đánh giá gồm 300 tweet, chia đều 3 nhãn.

| Cách hỏi | Accuracy | Macro-F1 | F1 tiêu cực / trung tính / tích cực |
|---|---|---|---|
| Zero-shot (được chọn) | 0.683 | 0.673 | 0.77 / 0.51 / 0.73 |
| Few-shot (9 ví dụ TweetEval + 3 ví dụ vaccine) | 0.663 | 0.648 | 0.74 / 0.47 / 0.73 |

- **Vì sao chọn zero-shot:** zero-shot chính xác hơn một chút và nhanh hơn khoảng 1,5 lần. Chênh lệch 0.025 trên 300 tweet nằm trong mức nhiễu, nên điểm mạnh nhất mà dữ liệu cho phép nói là few-shot không mang lại lợi ích gì.
- **Điểm yếu chính:** model hay nhầm tweet trung tính. Trong 100 tweet trung tính, 30 tweet bị gán là tích cực và 25 tweet bị gán là tiêu cực. Project không hiệu chỉnh lỗi này. Các kết luận về **thay đổi** theo thời gian ít bị ảnh hưởng hơn, với điều kiện độ lệch của model không đổi theo thời gian.

## 3. Mô tả chuỗi sentiment

![So sánh ba vaccine](figures/comparison.png)

*Polarity, trung bình trượt 14 ngày. Các vạch dọc là các sự kiện trong `configs/events.yaml`.*

**Kiểm định tính dừng.** Pfizer và Moderna: ADF không bác bỏ giả thuyết có nghiệm đơn vị, KPSS bác bỏ giả thuyết chuỗi dừng. AstraZeneca: cả ADF lẫn KPSS đều bác bỏ giả thuyết gốc, nên hai kiểm định không đưa ra kết luận nhất quán. Grid mô hình vẫn xét cả trường hợp không có trend; các baseline được giữ để so sánh.

**Điểm gãy (PELT).** Thuật toán PELT dùng hàm chi phí L2, chạy trên những ngày có dữ liệu, độ dài đoạn tối thiểu 14 ngày có quan sát và penalty kiểu BIC tính theo độ nhiễu ước lượng từ dữ liệu. Khoảng hở dữ liệu không được tính vào độ dài đoạn.

![Điểm gãy Pfizer](figures/changepoints_pfizer.png)

| Vaccine | Các điểm gãy (thay đổi của mức trung bình) |
|---|---|
| Pfizer | 15/1 (−0.11) · 7/4 (−0.11) · **28/7 (−0.19)** |
| Moderna | 23/2 (+0.16) · 23/5 (−0.12) · **25/7 (−0.18)** · 29/9 (−0.20) · 13/10 (+0.23) |
| AstraZeneca | 28/3 (−0.14) |

- **Pfizer và Moderna:** điểm gãy lớn nhất của hai vaccine chỉ cách nhau 3 ngày. Thời điểm này trùng với làn sóng Delta ở Mỹ. Tuy nhiên project chưa đưa Delta vào mô hình như một sự kiện, vì làn sóng không có một ngày bắt đầu rõ ràng.
- **AstraZeneca:** điểm gãy duy nhất rơi đúng vào giữa hai tin về cục máu đông (15/3 và 7/4).

## 4. Phân tích tác động sự kiện (interrupted time series)

**Mô hình** (fit bằng MLE với Kalman filter, nên những ngày thiếu dữ liệu không cần nội suy):

```
polarity_t = α + β·t + Σ_k γ_k · 1[t ≥ ngày sự kiện k] + u_t,   u_t = φ·u_{t−1} + ε_t
```

- γ_k là mức thay đổi tức thời của polarity sau sự kiện k.
- Biến thời gian t được chuẩn hóa về [0, 1]. Nếu không chuẩn hóa, bộ tối ưu dừng ngay tại điểm khởi tạo.
- p-value được hiệu chỉnh Holm trong từng chuỗi.
- Một sự kiện bị loại nếu thiếu dữ liệu: cần ít nhất 14 ngày có dữ liệu ở mỗi phía trong cửa sổ ±60 ngày, và ít nhất 5/7 ngày có dữ liệu ngay trước và ngay sau.
- Vì vậy hai sự kiện của Pfizer bị loại: cấp phép cho trẻ 12–15 tuổi (10/5, rơi vào đoạn hở dữ liệu) và cấp phép cho trẻ 5–11 tuổi (29/10).

**Pfizer:**

| Sự kiện | Hiệu ứng | KTC 95% | p (Holm) |
|---|---|---|---|
| 23/6 CDC ACIP xem xét viêm cơ tim (mRNA) | −0.034 | [−0.124; 0.056] | 1.00 |
| 23/8 FDA phê duyệt chính thức (Comirnaty) | +0.025 | [−0.089; 0.139] | 1.00 |
| 22/9 FDA cấp phép mũi tăng cường Pfizer | −0.004 | [−0.119; 0.110] | 1.00 |

Mô hình chưa tìm thấy bằng chứng thống kê về bước nhảy gắn với ba sự kiện này. Kết quả không chứng minh rằng các sự kiện không có tác động.

**Chuỗi hiệu Pfizer − Moderna.** Lấy hiệu có thể loại bớt các cú sốc tác động bằng nhau lên hai vaccine. Chỉ những sự kiện riêng của một vaccine được đưa vào mô hình. Chưa kiểm chứng giả định trend song song và chưa kiểm soát đầy đủ yếu tố gây nhiễu, nên đây là phân tích liên hệ, không phải bằng chứng nhân quả.

![ITS trên chuỗi hiệu](figures/its_pfizer_minus_moderna.png)

| Sự kiện | Hiệu ứng lên (Pfizer − Moderna) | KTC 95% | p (Holm) |
|---|---|---|---|
| 23/8 FDA phê duyệt chính thức Pfizer | +0.110 | [0.019; 0.202] | 0.018 |
| 20/10 FDA cấp phép mũi tăng cường Moderna | −0.156 | [−0.245; −0.066] | 0.001 |

**Kiểm tra độ vững bằng placebo test.** Mỗi sự kiện được dời đi ±7, 14, 21 ngày rồi ước lượng lại. Nếu hiệu ứng là thật và xảy ra đúng lúc, nó phải mạnh nhất ở ngày thật và yếu đi ở các ngày giả.

| Dời ngày | −21 | −14 | −7 | **0** | +7 | +14 | +21 |
|---|---|---|---|---|---|---|---|
| Phê duyệt Pfizer (23/8) | +0.089 | +0.069 | +0.089 | **+0.110** | +0.063 | +0.050 | +0.066 |
| Mũi tăng cường Moderna (20/10) | −0.025 | −0.068 | −0.176 | **−0.156** | −0.100 | −0.065 | −0.061 |

- **Phê duyệt Pfizer:** ở mọi ngày giả, hiệu ứng vẫn còn khoảng 60–80% so với ngày thật. Khoảng cách giữa Pfizer và Moderna nới **dần** trong khoảng tháng 8–9, chứ không nhảy bậc đúng ngày phê duyệt. Không nên diễn giải đây là tác động của quyết định phê duyệt.
- **Mũi tăng cường Moderna:** hiệu ứng tập trung trong khoảng 13–20/10 rồi tắt dần, đúng dạng của một tác động thật. Việc thay đổi bắt đầu sớm khoảng một tuần **có thể** ứng với phiên bỏ phiếu của hội đồng cố vấn FDA (VRBPAC) giữa tháng 10. Đây là giải thích tìm ra *sau khi* xem dữ liệu nên chỉ mang tính khám phá. Ngoài ra, trước đó Moderna có một đợt sụt (29/9–12/10), nên một phần "hiệu ứng" có thể là sự hồi phục.

**AstraZeneca.** Hai sự kiện về cục máu đông có hiệu ứng âm (−0.045 và −0.057) nhưng không có ý nghĩa thống kê (p Holm = 0.99). Chỉ 125/347 ngày có đủ dữ liệu, và kết quả placebo dao động mạnh, nên phân tích này không đủ lực thống kê để kết luận.

## 5. Dự báo

**Các mô hình được so sánh:**
- Baseline: trung bình (mô hình nhiễu trắng), naive, seasonal naive (chu kỳ 7 ngày).
- Trend đa thức + ARMA(p, q): bậc trend 0–3 và p, q từ 0–5 được chọn theo AIC trên tập train. Ứng viên có phần dư không đạt Ljung-Box bị xếp cuối, ứng viên không hội tụ bị loại.

**Cách đánh giá:** backtest rolling-origin gồm 4 fold, mỗi fold dự báo 7 ngày. Ngày thưa được che lại trước khi chia dữ liệu; nội suy và lựa chọn bậc ARMA chỉ dùng cửa sổ train tương ứng. Chỉ chấm trên những ngày có dữ liệu thật. Hold-out 14 ngày được báo cáo riêng.

Bảng dự báo cũ đã được thay bằng [kết quả tính lại](results/SUMMARY.md). Các thư mục `results/pfizer/`, `results/moderna/` và `results/astrazeneca/` chứa `report.json`, điểm số từng fold, grid hold-out và cấu hình đầy đủ. Mô hình được chọn bằng MASE backtest; điểm số này đồng thời dùng cho lựa chọn nên không phải đánh giá độc lập sau lựa chọn.

![Dự báo hold-out Pfizer](figures/holdout_forecast_pfizer.png)

MASE được chuẩn hóa bằng sai số seasonal naive trong tập train. MASE dưới 1 không tự động có nghĩa thắng baseline naive trên tập test: cần so sánh điểm số của hai mô hình trên cùng fold. AstraZeneca không có ngày đủ dữ liệu ở các cửa sổ cuối, nên không chọn mô hình hoặc xuất dự báo tương lai.

Dữ liệu LLM và nhiễu lấy mẫu giới hạn ý nghĩa của dự báo. Khoảng dự báo chưa bao gồm bất định do gán nhãn hoặc lựa chọn bậc mô hình; chỉ có 4 fold nên không đủ để khẳng định khả năng tổng quát hóa lâu dài.

## 6. Hạn chế

- **Nhãn do LLM tạo, không có người kiểm.** Chất lượng chỉ được đo trên TweetEval (chủ đề chung), không phải trên tweet vaccine. Lỗi có hệ thống, ví dụ gán tweet tin tức thành tiêu cực, chưa được hiệu chỉnh. Nếu tỉ lệ tweet tin tức thay đổi theo thời gian, độ lệch này có thể lẫn vào xu hướng.
- **Twitter không đại diện cho toàn dân.** Dataset được thu bằng từ khóa và có các đoạn hở dữ liệu.
- **Danh sách sự kiện do người phân tích chọn,** gồm 8 ngày ứng viên trong `configs/events.yaml`, kèm [nguồn chính thức](../docs/event-sources.md). Việc chọn sự kiện có thể ảnh hưởng kết quả. Ngày 15/3 dùng thông báo của Đức làm mốc cho làn sóng đình chỉ AstraZeneca; các nước không cùng đình chỉ vào một ngày. Cách giải thích liên quan tới VRBPAC là hậu kiểm. Delta không có trong mô hình.
- **ITS chỉ có dạng bước nhảy (step), không có thành phần thay đổi độ dốc.** Các sự kiện có tác động dần dần sẽ bị bỏ sót hoặc lẫn vào trend; placebo test giúp phát hiện trường hợp này.
- **Nhiều phép kiểm định:** p-value được hiệu chỉnh Holm trong từng chuỗi, nhưng không hiệu chỉnh giữa các chuỗi.

## 7. Tái lập kết quả

```bash
pip install -e ".[dev]"
ollama pull qwen2.5:7b                                   # Ollama server phải đang chạy
vaxsent benchmark --mode zero_shot                       # chất lượng nhãn trên TweetEval
vaxsent run --mode zero_shot                             # Pfizer -> outputs/
vaxsent run --mode zero_shot --keywords moderna --out outputs/moderna
vaxsent run --mode zero_shot --keywords astrazeneca oxford vaxzevria --out outputs/astrazeneca
vaxsent analyze                                          # điểm gãy, ITS, placebo -> outputs/analysis/
```

Nhãn được cache trong `data/cache/llm_labels.jsonl`, nên chạy lại không phải gọi LLM lần nữa. Lần gán nhãn đầu tiên mất khoảng 1,8 tweet/giây trên RTX 5070, tổng cộng khoảng 5 tiếng cho cả 3 vaccine.

### Tái lập thống kê không cần Ollama

```bash
python scripts/reproduce.py
```

Lệnh này dùng CSV tổng hợp có sẵn trong `reports/data/`, xuất kết quả mới vào `outputs/reproduced/`. `--quick` dùng grid nhỏ hơn để kiểm tra nhanh, không tái lập đúng grid của báo cáo đầy đủ. Chi tiết môi trường, checksum dữ liệu và phương pháp nằm ở `results/provenance.json` và `docs/methodology.md`.
