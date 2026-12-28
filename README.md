# albpo-lab

Census exact (Fraction, thư viện chuẩn thuần) về **phân rã phương sai
policy gradient một bước** và việc tối ưu chính phân phối lấy mẫu
hành động (behavior policy) thay vì giữ mặc định on-policy: phần
phương sai nào không kiểm soát được, phần nào triệt tiêu được, và
critic xấp xỉ phá vỡ điều đó ra sao.

> **English summary.** Exact-arithmetic toy census of one-step
> importance-sampled policy-gradient variance, inspired only by the
> abstract of arXiv:2612.40903 (AL-BPO). Total variance splits into an
> irreducible state term and a controllable action term; the optimal
> behavior policy is μ*(a) ∝ π(a)|g(a)|. When the score-weighted
> critic g has constant sign across actions, the optimal action
> variance is exactly 0 — this happens in 120/343 of a rational grid
> census — while mixed signs cap the gain at 7/6 on a ±{1,2} grid. A
> baseline at or below min(g) forces the same-sign regime, zeroing
> action variance, even though the on-policy variance is
> baseline-invariant. Small critic errors (±1/4) never hurt; large
> ones (±1) make 45/125 cases biased via support mismatch.
> Standard library only.

## Nguồn cảm hứng và giới hạn

Chỉ đọc abstract của arXiv:2612.40903, "Variance-Reduced
Post-Training via Action-Level Behavior Policy Optimization"
(Jingkai Huang, Berkin Cilingiroglu, Tommaso Dreossi, Qinxun Bai,
Zhengyuan Zhou; nộp 23/12/2026): các kỹ thuật giảm phương sai hiện có
chủ yếu tập trung vào thiết kế estimator dưới chính sách lấy mẫu cố
định; bài báo hỏi liệu chính phân phối lấy mẫu hành động — thường để
mặc định on-policy — có tối ưu được để giảm phương sai policy
gradient hay không, và chỉ ra mặc định đó không tối ưu về phương sai
ngay cả khi phân phối trạng thái giữ on-policy. AL-BPO coi behavior
policy là phân phối đề xuất mức hành động tại mỗi trạng thái
on-policy, giữ phân phối trạng thái on-policy; với estimator policy
gradient importance-sampled một bước, phương sai phân rã sắc nét
thành một hạng trạng thái không rút gọn được và một hạng hành động
kiểm soát được, hạng sau cực tiểu hoá dạng đóng qua AL-BPO. Dưới
critic và oracle lấy mẫu exact, điều này cho bound SGD phi lồi chặt
hơn nghiêm ngặt so với lấy mẫu on-policy bất cứ khi nào score-weighted
critic phụ thuộc hành động. Phân tích mở rộng sang critic xấp xỉ và
behavior policy tham số hoá cập nhật bằng một bước ngẫu nhiên, kiểm
chứng thực nghiệm mức tăng hiệu quả mẫu; áp dụng post-train
Qwen3-4B-Instruct cho thiết kế ăng-ten RF một lần với mô hình nền tảng
điện từ Arena Physica làm bộ kiểm chứng phần thưởng vật lý.

Lab này **không** tái lập chứng minh, thuật toán hay số đo gốc. Nó tự
hình thức hoá mô hình đồ chơi: trạng thái s ~ d(s) on-policy, hành
động a ~ μ(·|s), ước lượng ĝ = π(a|s)/μ(a|s) · g(s,a) với g là
score-weighted critic vô hướng (một bảng cho gradient vector qua
trace). Mọi đại lượng tính exact bằng Fraction; các lưới census là
giả định của lab, không phải dữ liệu gốc.

## Phát hiện chính (exact)

- **Phân rã**: tổng phương sai = hạng trạng thái (bất biến theo μ) +
  hạng hành động. Ví dụ 2 trạng thái × 3 hành động: on-policy
  401/144 = 1/72 + 133/48; μ tối ưu 395/216 = 1/72 + 49/27 — hạng
  trạng thái không đổi một li.
- **μ tối ưu**: μ*(a) ∝ π(a)|g(a)|, moment bậc hai cực tiểu
  (Σπ|g|)². Gain = 1 đúng khi |g| hằng số trên support của π.
- **Cùng dấu thì triệt tiêu**: g cùng dấu trên mọi hành động ⟹
  Σπ|g| = |Σπg| ⟹ phương sai hành động tối ưu = 0 exact. Census
  g ∈ {−2,−1,−1/2,0,1/2,1,2}³, π đều: 120/343 ca phương sai tối ưu
  bằng 0, 25/343 gain bằng 1, gain hữu hạn trung bình 227/160 ≈ 1,42,
  tối đa 21/8, chỉ 12 ca gain > 2. Lưới {−2,−1,1,2}³: cùng dấu
  16/16 triệt tiêu; trộn dấu 0/48 triệt tiêu, gain trung bình 35/32,
  tối đa 7/6 — **dấu của g, không phải độ lớn, quyết định trần gain**.
- **Baseline là đòn bẩy ẩn**: phương sai on-policy bất biến theo
  baseline b (π đều), nhưng phương sai tối ưu phụ thuộc mạnh: với
  g = (2,−1,1/2), b = −1 cho g−b cùng dấu không âm và phương sai tối
  ưu = 0, trong khi b = 0 cho 10/9. Baseline ≤ min(g) luôn ép vào
  chế độ cùng dấu. (Trong policy gradient thật, baseline trừ vào
  critic trước khi nhân score; mô hình đồ chơi ở đây trừ trực tiếp
  vào g — ghi rõ là giả định lab.)
- **Critic xấp xỉ**: μ tối ưu theo g+ε. ε ∈ {−1/4,0,1/4}³: 27/27 ca
  vẫn tốt hơn on-policy. ε ∈ {−1/2,0,1/2}³: 9/27 ca gây **bias**
  (μ đặt 0 tại hành động g ≠ 0). ε ∈ {−1,…,1}⁵ lưới 125: 64 tốt hơn,
  14 tệ hơn (tỉ lệ tệ nhất 25/18), 45 bias — hỏng hóc chính của
  critic sai là mất support, không phải phương sai phình.
- **Trộn/tham số hoá**: μ = (1−λ)π + λμ* giảm phương sai đơn điệu
  3/2 → 9439/7128 → 1492/1235 → 19563/17200 → 10/9 tại
  λ = 0, 1/4, 1/2, 3/4, 1: một bước cập nhật dở dang vẫn lấy được
  phần lớn gain.
- **Support**: μ đều trên tập con của 3 hành động: 6/7 tập con gây
  bias; chỉ support đầy đủ mới không bias.
- **Gradient vector**: μ*(a) ∝ π(a)‖g(a)‖; ví dụ 2D trace moment bậc
  hai 10 (on-policy) → 64/9 (tối ưu).
- **Hạng trạng thái nuốt hết**: hai trạng thái lệch nhau hằng số
  shift: hạng hành động bất biến 5/9 nhưng tỉ trọng hạng trạng thái
  9/29 → 9/14 → 36/41 → 144/149 khi shift = 1, 2, 4, 8 — AL-BPO chỉ
  cứu được phần hành động, trạng thái càng dị biệt càng ít đất diễn.
- **π lệch**: π = (3/5, 3/10, 1/10), g = (0, 1, 4): μ* = (0, 3/7,
  4/7) dồn mẫu vào hành động hiếm quan trọng, phương sai 141/100 → 0.

## Chạy

```bash
python3 -m unittest discover -s tests   # 12 test
python3 benchmarks/run_benchmarks.py    # 11 bảng số liệu exact
```

Thư viện chuẩn thuần, không phụ thuộc ngoài.

## Hướng tiếp (v0.2)

Đọc toàn văn dạng đóng μ* và bound SGD gốc đối chiếu; nhiều bước
(discount, quỹ đạo) nơi phân phối trạng thái cũng lệch; baseline tối
ưu jointly với μ dưới ràng buộc score thật (g = ∇log π · A); critic
xấp xỉ có sàn support μ ≥ ε·π chống bias; chi phí lấy mẫu không đều
theo hành động.
