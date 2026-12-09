# Prototype: Ant System → MMAS + 2-opt

Implementation และผลคำนวณจริงตาม requirement ครอบคลุมงาน A/B โดยเปิดเผยข้อที่ยังต้องใช้ source ของวิชาหรือสมาชิกจริง. ไม่มีการแต่งผลเพื่อให้ตรงข้อคาดหมาย.

## เปิดใช้งาน

1. เปิด `MMAS_Prototype_Colab.ipynb` ใน Colab แล้ว Run all ได้จากไฟล์เดียว; ค่าเริ่มต้นโหลด measured checkpoints และสร้างกราฟใหม่
2. ตั้ง `RECOMPUTE=True` เพื่อคำนวณ 240 main + 60 control ใหม่; ตั้ง `USE_GOOGLE_DRIVE=True` เพื่อบันทึกข้าม session
3. เปิด `MMAS_Interactive_Report_TH.html` เพื่ออ่านรายงานและเลื่อน replay แบบ offline
4. วิดีโอเต็ม `media/MMAS_Project_Simulation_TH_9m40s.mp4`; animation แยก `media/AS_vs_MMAS_Pheromone_30s.mp4`

## ผลหลัก: gap (%) เฉลี่ย ± sample SD จาก 20 seeds

| วิธี | eil51 | berlin52 | kroA100 | เวลา kroA100 (s) |
|---|---:|---:|---:|---:|
| AS | 4.167 ± 0.987 | 1.307 ± 0.590 | 6.936 ± 0.892 | 1.306 |
| AS+2opt | 0.246 ± 0.208 | 0.000 ± 0.000 | 0.204 ± 0.140 | 1.523 |
| MMAS | 0.469 ± 0.275 | 0.000 ± 0.000 | 0.577 ± 0.337 | 1.326 |
| MMAS+2opt | 0.317 ± 0.191 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.992 |

![ผลหลัก](../figures/01_gap_boxplots.png)

## Insight ที่ต้องเล่าตามข้อมูล

- MMAS+2opt ได้ optimum ครบ 20/20 seeds บน kroA100 และ berlin52 ภายใต้ budget นี้ ไม่ใช่การรับประกันโจทย์ทั่วไป
- 2-opt ช่วยมาก: AS kroA100 ลด gap จาก 6.936% เป็น 0.204%. บน eil51 AS+2opt เฉลี่ย 0.246% ดีกว่า MMAS+2opt 0.317% เล็กน้อย
- AS มาตรฐาน kroA100 seed 0 มี min distinct=97/100 และ min branching=2.83 จึงไม่พบ one-tour collapse. ชุด diagnostic α=5 มี min distinct=25/100 และเริ่มเข้าเกณฑ์ branching<2.05 + plateau 50 รอบที่ iteration 551. ไม่รวม diagnostic ใน main table/tests
- MMAS diversity ไม่ได้สูงกว่า AS เสมอ. ข้อดีด้าน gap จึงอธิบายด้วยเรื่อง exploration มากกว่าอย่างเดียวไม่ได้
- Reset ถี่ตามกฎจริง: relative branching อาจกลับใกล้ 2 ทันทีที่มี tour เดียวฝากกลิ่นหลัง uniform reset. กฎไม่มี cooldown และ best plateau ยังยาว จึง reset ซ้ำได้. Main experiment คงกฎตามโจทย์; เสนอ cooldown/absolute concentration เป็น ablation ใหม่
- Control AS β=2 อีก 60 รัน แยกจาก main: mean gap eil51=3.815%, berlin52=0.493%, kroA100=6.433%. ยัง isolate กฎ MMAS ทุกข้อไม่ได้เพราะ ρ และ deposit ก็ต่างกัน
- eil51: MMAS vs MMAS+2opt U-test ผ่าน Holm≈0.046 แต่ paired Wilcoxon≈0.155 และ bootstrap interval แตะ 0 จึงไม่ถือว่าหลักฐานแข็งแรง. berlin52 ทั้งคู่ optimum ทุก seed จึง p=1

## หลักการและรายละเอียด implementation

AS ใช้ weight = τ^α × (1/d)^β แล้ว normalize เฉพาะเมืองที่ยังไม่ไป. ระเหยทุก edge แล้วมดทุกตัวฝาก Q/L. α=1, β=5, ρ=0.5, Q=100, m=n และสมมติ initial τ=1 เพราะไม่มี source ของวิชา. ρ หมายถึงอัตราระเหยตลอดทั้งโปรเจกต์.

MMAS ใช้ α=1, β=2, ρ=0.02, p_best=0.05, m=n. iteration-best ฝาก 1/L ตัวเดียว ยกเว้นทุก 10 รอบใช้ global-best. τ_max=1/(ρ L_gb); r=p_best^(1/n); τ_min=min(τ_max, τ_max(1−r)/((n/2−1)r)). เริ่มทุก edge ที่ τ_max; คำนวณใหม่เมื่อ global-best ดีขึ้นและ clip/assert ทุก iteration. NN ใช้กำหนดสเกลเริ่มต้นเท่านั้น ไม่ใช่ best ที่บันทึก.

กฎ 3: branching<2.05 และ best ไม่ดีขึ้น ≥50 รอบ → ตั้งทุก τ กลับ τ_max โดยรักษา global-best. Branching วัดนอก diagonal ใช้ λ=0.05. บันทึกค่าก่อนและหลัง reset แยกกัน.

2-opt: Δ=d(a,c)+d(b,d)−d(a,b)−d(c,d). รับ Δ<0 แล้ว reverse ช่วงกลางแบบ first-improvement จนไม่มีคู่ที่ปรับให้สั้นลงได้อีก. เรียกเฉพาะ iteration-best ก่อน update กลิ่นทั้งสอง hybrid. AS+2opt ใช้ tour ที่ปรับแล้วแทน ant ตัวนั้นในการฝากกลิ่น.

Distinct tours นับจาก raw constructed tours ก่อน LS โดย canonical undirected cycle เทียบเท่า edge-set identity: หมุนจุดเริ่มและกลับทิศไม่นับเพิ่ม. hist_avg วัด raw ant mean ก่อน LS; hist_best หลัง LS. ไม่ใช้ hashing ที่เสี่ยง collision.

## กติกาทดลอง

- 3 instances × 4 methods × seeds 0–19 = 240 main runs; m=n; 1,000 iterations; ไม่มี optimum-based early stop
- budget ต่อรัน eil51=51,000 tours, berlin52=52,000, kroA100=100,000; 2-opt เพิ่มงานแม้จำนวน tour เท่ากัน
- TSPLIB EUC_2D = floor(sqrt(dx²+dy²)+0.5), int64. เช็คทุก edge กับ tsplib95; optimal tour ทั้งสามได้ 426, 7542, 21282 ตรง
- Runtime sequential wall time รวม metrics ไม่รวม JIT warm-up และ I/O; สลับลำดับงานด้วย schedule seed=20261112 เพื่อลด drift
- ทุก run เขียน NPZ ก่อน CSV, flush+fsync ทีละรัน; resume ตรวจ config และ SHA-256 ของ aco.py. เปลี่ยน code/config ต้องใช้ result folder ใหม่
- Gap=100(L−L*)/L*; sample SD ddof=1; convergence median+IQR ของ 20 seeds เทียบจำนวน tour ที่สร้าง (แกน log)

## สถิติ

| โจทย์ | คู่เปรียบเทียบ | U p | Holm p (6) | paired sensitivity p |
|---|---|---:|---:|---:|
| eil51 | AS vs MMAS | 5.27e-08 | 2.64e-07 | 8.78e-05 |
| eil51 | MMAS vs MMAS+2opt | 0.0231 | 0.0461 | 0.155 |
| berlin52 | AS vs MMAS | 8.34e-08 | 2.65e-07 | 0.000153 |
| berlin52 | MMAS vs MMAS+2opt | 1 | 1 | 1 |
| kroA100 | AS vs MMAS | 6.63e-08 | 2.65e-07 | 1.91e-06 |
| kroA100 | MMAS vs MMAS+2opt | 2.91e-08 | 1.75e-07 | 0.000129 |

Mann–Whitney U แบบ two-sided asymptotic พร้อม tie/continuity correction; Holm ครอบคลุม 6 primary tests. เพิ่ม paired Wilcoxon และ bootstrap mean reduction แบบ resample คู่ seed 10,000 ครั้ง; รายละเอียดอยู่ statistics.csv. Non-significance ไม่พิสูจน์ equivalence.

## ตรวจครบงาน A/B

| Task | สถานะ | หลักฐาน / สิ่งที่ยังค้าง |
|---|---|---|
| A1 / B1 | PARTIAL | Formula wrapper implemented; independent seed reference passes. Authentic course Colab was not attached; exact parity is pending. |
| A2 | PASS | One MMAS depositor. Global best every 10th round. Independent delta test finds exactly n undirected deposited edges. |
| A3 | PASS / CAVEAT | Bounds asserted each iteration, correct initialization and independent snapshots. Expected diversity advantage was not reproduced consistently. |
| A4 | PASS | Numba first-improvement 2-opt; 20 random tours per instance pass permutation, non-increase and complete local-optimum checks. |
| A5 | DELIVERED | 30-second same-seed AS/MMAS MP4, top-5 edges per city. Anticipated AS collapse is not asserted when absent. |
| A6 | SIMULATED | Script and screen sequence: A=4:40. Synthetic role voice supplied; real human recording pending. |
| B2 | PASS | tsplib95 load and all-edge integer checks; all 3 supplied optimal tours verified; berlin52=7542. Optional Drive persistence in notebook. |
| B3 | PASS / CAVEAT | Best/mean, exact distinct tours and branching plots. Main AS did not collapse to one tour. Alpha=5 diagnostic labelled separately. |
| B4 | PASS | Branching<2.05 and 50-round no-improvement restart, preserving global best. Natural reset events and counts measured. |
| B5 | PASS | 240 main + 60 separate beta-control runs; per-run CSV checkpoints, 20-seed summaries, convergence and U-tests. |
| B6 | SIMULATED / PENDING | B=5:00; complete 9:40 narrated simulation and captions. Real member recording and MCV submission pending. |

## Verification และข้อจำกัด

Acceptance checks ผ่าน: optimum ทั้งสาม, 2-opt random tours 60 เส้นทาง (permutation/non-increase/no remaining negative move), exact cycle identity, branching/reset thresholds, one-contributor deposition, small-n bounds, independent Python AS reference และ end-to-end invariants. ใน main runs ตรวจ bounds ทุก iteration และไม่พบ violation.

Strict integer 2-opt อาจเหลือ geometric crossing ที่ uncrossing ให้ Δ=0 จึงรับประกัน integer local optimum ไม่ใช่ไม่มีเส้นไขว้ทุกกรณี. ตัวอย่าง berlin52 random seed7 ลด 27,535 → 8,251 ซึ่งยังไม่ใช่ global optimum 7,542.

Budget ต่ำกว่า paper Table 6 สิบเท่า; parameters ของ AS/MMAS ต่างกันหลายตัว; 2-opt เฉพาะ iteration-best; มีเพียงสาม symmetric EUC_2D instances; เวลาไม่ใช่ cross-machine benchmark; ผลดีใน 20 seeds ไม่ใช่ proof of optimality ทั่วไป.

## ก่อนส่งจริง

- ต่อ authentic course source กับ course_compatibility.py แล้วตรวจ seed parity; ปัจจุบันผ่านเฉพาะ reconstruction อิสระ
- สมาชิก A/B อัดเสียงของตนเองตาม docs/VIDEO_SCRIPT_TH.md. วิดีโอที่แนบเป็นเสียงสังเคราะห์ A=4:40, B=5:00 รวม 9:40 ไม่ใช่การพูดของสมาชิกจริง
- เปิด USE_GOOGLE_DRIVE หากต้องการ checkpoint ข้าม Colab session; ตรวจชื่อ/รหัส แล้วส่ง MCV เอง ยังไม่มีการอัปโหลดจริง

## รันจากเครื่องตนเอง

```bash
python -m pip install -r requirements.txt
python tests/test_acceptance.py
python experiment.py --iterations 1000 --seeds 20 --control
python visualize.py
python build_delivery.py
python build_video.py
```

การสร้าง synthetic voice ใหม่ต้องใช้อินเทอร์เน็ต; MP4 ที่ส่งเล่น offline ได้. requirements-lock.txt เก็บ versions ที่รันจริง. เมื่อต้องการสร้างวิดีโอ/รายงานใหม่ ให้ติดตั้ง ffmpeg (พร้อม libass/rubberband) และ pandoc ใน PATH. ฟอนต์พร้อมลิขสิทธิ์แนบอยู่ assets/fonts. Source ไม่มี external git repository.

## อ้างอิง

- Dorigo, Maniezzo & Colorni (1996). Ant System. IEEE TSMC B, 26(1), 29-41. https://doi.org/10.1109/3477.484436
- Stutzle & Hoos (2000). MAX-MIN Ant System. FGCS, 16(8), 889-914. https://doi.org/10.1016/S0167-739X(00)00043-1
- Croes (1958). A Method for Solving Traveling-Salesman Problems. Operations Research, 6(6), 791-812. https://doi.org/10.1287/opre.6.6.791
- Reinelt (1991). TSPLIB - A Traveling Salesman Problem Library. ORSA J. Computing, 3(4), 376-384. https://doi.org/10.1287/ijoc.3.4.376
- Official TSPLIB instance optima and EUC_2D documentation. https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/

ข้อมูล TSPLIB bytes มาจาก COIN-OR jORLib mirror. URL และ SHA-256 อยู่ data/provenance.json; ค่า optimum และนิยามระยะตรวจจาก official TSPLIB.