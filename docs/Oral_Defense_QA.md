# Hybrid RAG Image Captioning — Oral Defense & Individual Q&A Guide

**Format:** 15 minutes presentation + 15 minutes individual Q&A (every student is graded individually).

---

## 1. Suggested 4-Person Division (15 Minutes Total)
1. **Member 1 — Problem, Dataset & Before/After EDA (~3.5 min):**  
   Zero-leakage splits (`10,000` KB / `100` val / `1,000` test), `yolo26n.pt` (`conf=0.25`) direct image extraction, Before/After vocabulary compression (`15,996 → 9,656`), and KB indexing (`FAISS IndexFlatIP` + `BM25Okapi`).
2. **Member 2 — Hybrid RAG Architecture & Non-Circular Retrieval (~4 min):**  
   Dense (`CLIP ViT-B-32`) + Sparse (`YOLO + BM25`) fused via **RRF (`k=60`)**, graceful Dense fallback on empty-YOLO images, object-overlap evidence filtering, and why SBERT non-circular eval proves Hybrid RRF beats single retrievers (`MRR@10 = 0.7106`).
3. **Member 3 — Experiments, 100 vs. 1,000, Ablations & Hallucinations (~4 min):**  
   `BLIP` vs `Hybrid v2` vs `Pure Hybrid` (`FLAN-T5-small` & `FLAN-T5-base`), `Oracle` upper bound (`CIDEr = 2.6477`), `100 vs. 1,000` stability (`CHAIR_s 21.2% vs 19.9%`), and 3-category hallucination reduction (`-35.7%` via object-overlap filtering).
4. **Member 4 — Uncertainty, Statistical Tests & Live Demo (~3.5 min):**  
   10-bin `ECE` (`0.2075` on `test1000`), Shapiro–Wilk → Wilcoxon + Bonferroni ($\alpha = 0.0033$), Cohen's $d$ / Hedges' $g$ / Rosenthal's $r$ / rank-biserial $r$, plus live Streamlit demo on an unseen image.

---

## 2. High-Probability Teacher Questions & Crisp Answers

**Q1: Why did you use BLIP in Phase 1, and what happened when you removed it in Phase 2?**  
> In Phase 1, `BLIP-base` served as the VLM visual analyzer (listed in PDF Sec. 7), but prompting `FLAN-T5` to preserve the BLIP draft + `14.14%` fallback hid the true retrieval effect. In Phase 2, we built `PureHybridRAGSystem` (zero BLIP): CIDEr dropped (`1.4186 → 0.6863` on `FLAN-base`) and `CHAIR_s` rose (`6.06% → 21.21%`), proving that a text-only seq2seq LLM cannot match direct visual patch attention, while object-overlap filtering cut `CHAIR_s` by `-35.7%` (`28.28% → 18.18%`).

**Q2: Why did Sparse BM25 score `0.9844` MRR in Phase 1, and why did you change retrieval evaluation?**  
> Phase 1 used YOLO-label Jaccard ≥ 0.5 as relevance—which was circular because BM25 literally indexes YOLO labels. In Phase 2, we evaluated against independent **COCO GT instances** and **SBERT caption cosine similarity**: under SBERT, **Hybrid RRF wins every metric** (`R@10 = 0.0820`, `P@5 = 0.6121`, `MRR@10 = 0.7106`), proving visual + lexical fusion outperforms either alone.

**Q3: Why did `Oracle` score `2.6477` CIDEr while `Pure Hybrid` scored `0.6863`?**  
> `Oracle` uses the exact same `FLAN-T5-base` generator—only the retrieved captions change. That `+1.9614` CIDEr jump ($d = 2.24, p < 10^{-6}$) proves the generator is capable, and **retrieval precision** (bridging the gap between visual similarity and caption semantics) is the main bottleneck.

**Q4: Why did you use Wilcoxon signed-rank instead of a paired t-test?**  
> We ran **Shapiro–Wilk** on every paired CIDEr difference distribution; all non-oracle comparisons rejected normality ($p \le 0.0127$), so we automatically selected non-parametric **Wilcoxon signed-rank** with **Bonferroni correction** ($\alpha = 0.05 / N$), reporting Rosenthal's $r$ and rank-biserial $r$ (and paired $t$-test + Cohen's $d$ / Hedges' $g$ where normal).

**Q5: Is `100` test images enough, or did you test on `1,000`?**  
> We kept the exact `test99`/`100` subset for fair Phase 1 comparison **and** ran `FLAN-T5-base` on the full **`1,000` `val2017` test set** (`CIDEr = 0.5541`, `CHAIR_s = 19.90%`, `ECE = 0.2075`, `415.62 ms/img` on T4 GPU).
