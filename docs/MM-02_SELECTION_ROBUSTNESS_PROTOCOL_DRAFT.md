# MM-02 Protocol Draft: Retrieval-Selection Robustness Under Controlled Cue Corruption

**Status:** Research design draft for review. Not preregistered, not approved, and not yet implemented or run.  
**Study class:** Exploratory computational benchmark.  
**Claim boundary:** This study evaluates retrieval of a known stored pattern by a fixed nearest-neighbour rule. It does not test biological hippocampal function, behavioural memory, or pattern completion.

## 1. Why this study follows MM-01

MM-01 compares how four fixed binary transformations alter representational similarity for pairs of sparse inputs. It does not evaluate retrieval. The repository separately implements cue corruption and a Hamming nearest-neighbour selector, so a next study can ask whether the representations produced by those encoders support reliable identification of a stored source when its query is corrupted and distractor load increases.

This is deliberately narrower than a claim about memory mechanisms. The nearest-neighbour procedure returns a stored identifier; it does not reconstruct missing features. MM-02 therefore uses the term **retrieval selection**, not pattern completion.

## 2. Research question

At fixed input dimensionality (128 features) and input sparsity (16 active features), how do encoder choice, the number of stored patterns, and independently controlled feature omissions and intrusions affect the probability that Hamming nearest-neighbour retrieval uniquely identifies the correct source pattern?

### Proposed hypotheses

- **H1 — Load:** Unique-correct retrieval will generally decline as the number of stored patterns increases. The magnitude and shape of this relationship may differ by encoder.
- **H2 — Omission and intrusion:** At a fixed number of omitted target features, adding non-target features will reduce retrieval performance on average. The effect may depend on encoder and bank load.
- **H3 — Encoder differences:** Retrieval differences between encoders will be associated with their output sparsity, collision rate, and tie rate. No encoder will be called superior on the basis of accuracy alone without reporting these properties.

These are directional or associational predictions, not established findings about this implementation. A null or reversed result is scientifically informative.

## 3. Design overview

A fully paired computational design is proposed.

| Factor | Proposed levels |
|---|---|
| Encoder | Identity, Gaussian-threshold projection, k-WTA, random feature hash |
| Memory-bank load | 8, 16, 32, 64, 128 stored patterns |
| Omitted target features (d) | 0, 2, 4, 6 |
| Inserted non-target features (i) | 0, 2, 4, 6 |
| Independent seed blocks | 30 proposed exploratory blocks |

The omission and insertion factors form a 4 × 4 factorial (16 cue conditions). This is preferable to comparing only “missing” and “substitution” labels because it estimates omission and intrusion contributions separately.

### Cue construction

For each target pattern with 16 active and 112 inactive positions:

1. Select exactly d active target positions without replacement and set them to 0.
2. Independently select exactly i positions from the target's originally inactive positions, without replacement, and set them to 1.
3. Record d, i, the actual removed and inserted indices, and the resulting cue.
4. Use a separate cue-generation random stream from the one used to generate the memory bank and encoder parameters.

This yields:
- omission-only cues when i = 0;
- intrusion-only cues when d = 0;
- balanced substitutions when d = i;
- mixed omission/intrusion cues when d and i differ.

The total Hamming corruption relative to the target is d + i. Comparisons that hold d fixed while varying i isolate the added effect of intrusions conditional on the same number of omissions. Do not describe all conditions as “matched corruption”: their total Hamming distances differ by design.

## 4. Memory-bank generation and pairing

For each independent seed block:

1. Generate 128 distinct fixed-sparsity input patterns (length 128, exactly 16 active bits). Reject exact duplicate input patterns before encoding.
2. Use nested banks formed by the first 8, 16, 32, 64, and 128 patterns in a seeded random order. Nested banks make load comparisons paired within a block.
3. Instantiate each stochastic encoder once for the block. Hold its parameters fixed across every stored pattern and every query in that block.
4. For every bank load, query each stored target pattern under all 16 (d, i) conditions. The target is therefore known to be present in the bank.
5. Generate each corrupted cue once per target and cue condition, then pass that same cue through all four encoders. This pairs encoder comparisons on identical inputs.
6. Encode the memory bank and query using the same encoder instance. Compare the encoded query with every encoded stored pattern in that bank.

The independent replication unit is the **seed block**. Targets, cue conditions, bank loads, and encoder comparisons are repeated or nested observations within a block; they are not independent replications.

The proposed 30-block design is an exploratory Monte Carlo starting point, not a power-derived sample size and not a biological sample size. Before any confirmatory use, assess Monte Carlo precision from block-level variability and write a precision-based sample-size rule.

## 5. Outcomes and exact definitions

### Primary outcome: unique-minimum retrieval accuracy

For a query generated from target j, let D_j be the Hamming distance between its encoded cue and encoded target, and let D_min be the minimum distance to any item in the bank.

A trial is **uniquely correct** only when D_j is strictly smaller than the distance to every distractor. This avoids treating an ambiguous tie as an unambiguous retrieval success.

### Required secondary outcomes

1. **Tie-aware target hit:** the target is among all items at the minimum distance, even if one or more distractors share that distance.
2. **Ambiguous-minimum rate:** more than one bank item shares the minimum distance.
3. **Target distance:** normalized Hamming distance from encoded cue to encoded target.
4. **Nearest-distractor margin:** minimum distractor distance minus target distance. Positive values favour the target; zero indicates a tie; negative values indicate a closer distractor.
5. **Encoded-bank collision diagnostics:** number of distinct input patterns that share an encoded representation, number of unique encoded patterns, and collision-pair rate.
6. **Representation density:** active-bit counts for stored patterns and corrupted queries after encoding.
7. **Cue metadata:** exact d, i, total Hamming corruption, and resulting cue active count.

Report all outcomes by encoder, bank load, d, and i. Do not collapse away output sparsity differences: k-WTA enforces 16 active outputs, while the other encoders need not.

### Tie handling

Do not silently resolve ties by insertion order for the primary outcome. Report unique-minimum accuracy, tie-aware target hit, and ambiguous-minimum rate separately. A deterministic top-1 ranking may be retained as a compatibility diagnostic, but it is not the primary endpoint.

### Collision handling

Do not discard high-collision banks after observing their results. Collisions are a substantive property of an encoder at a given bank load. Report unconditional performance and collision/tie diagnostics. A conditional analysis restricted to targets with unique encoded representations may be included only as a clearly labelled sensitivity analysis.

## 6. Controls and validity safeguards

- **Identity encoder:** reference condition for the original feature space.
- **Clean-cue condition (d = 0, i = 0):** verifies baseline retrieval before corruption.
- **Unique input bank:** prevents exact duplicate source patterns from being mistaken for encoder-induced collisions.
- **Paired queries:** identical source patterns and cue realizations are evaluated by all encoders.
- **Separate random streams:** bank generation, encoder parameters, and cue corruption use independently recorded seeds.
- **Fixed encoder parameters:** no encoder is refit or resampled per query.
- **No test leakage:** the query is generated from a known member of the bank, but the cue-corruption random stream is independent. The correct source ID is fixed before retrieval.
- **Output sparsity reporting:** Hamming/Jaccard differences are not interpreted without active-count summaries.
- **No post-hoc cell exclusions:** exact encoded collisions, ties, and poor retrieval are outcomes, not reasons to remove a condition.
- **Versioned provenance:** record Git commit, configuration and hash, Python/NumPy versions, all seeds, encoder parameter hashes, and raw trial-level outputs.

## 7. Analysis plan

1. Validate all input patterns, bank uniqueness, cue edit counts, encoder output shapes/dtypes, and seed reproducibility before analysis.
2. Compute trial-level retrieval outcomes and retain the complete raw table.
3. Aggregate outcomes within each seed block for every encoder × load × d × i cell.
4. Treat the seed block as the replication unit for uncertainty. Report the 30 block-level values and 95% confidence intervals for block-level means and prespecified paired contrasts. A cluster bootstrap resampling whole seed blocks is a proposed interval method; specify the bootstrap procedure and number of resamples before running.
5. Primary planned contrasts:
   - load contrast: 128-item versus 8-item bank, within each encoder and cue condition;
   - intrusion contrast: compare i > 0 with i = 0 at the same d, within each encoder and bank load;
   - encoder contrasts: compare each non-identity encoder with identity on the same paired banks and cues.
6. Report all 16 cue cells and all five loads. Do not select only favourable conditions.
7. A mixed-effects logistic model may be reported as a secondary analysis, with encoder, load, d, i and prespecified interactions as fixed effects and seed block as a grouping factor. Do not use trial count as if all trials were independent.
8. Report effect sizes and uncertainty, not only p-values. Treat the study as exploratory unless a later confirmatory protocol is independently specified.

No sample-size or precision claim should be made until pilot block-level variability has been measured. If the proposed 30 blocks do not achieve a prespecified precision target, increase blocks using a written rule that does not depend on which encoder performs best.

## 8. Decision and falsification criteria

- H1 is not supported if retrieval accuracy does not decline with load, or if the relationship is non-monotonic. Report the observed shape rather than forcing a “capacity cliff” narrative.
- H2 is not supported if adding intrusions at fixed d does not reduce unique-minimum accuracy, or improves it. Report interactions with encoder and load.
- H3 is not supported if encoder differences are not accompanied by meaningful differences in density, collisions, ties, or margins. Do not infer a mechanism from correlation alone.
- If identity performs as well as or better than transformed encoders, retain that result; do not tune encoders on the same evaluation set and then report the tuned comparison as confirmatory.
- If ties or collisions dominate a cell, report that as a representational limitation rather than excluding the cell.

## 9. Scope boundary: what MM-02 does not establish

MM-02 tests a particular retrieval rule over synthetic fixed-sparsity binary patterns. It does not implement an associative reconstruction process. Returning the closest stored identifier is selection, not reconstruction of missing information.

A later study (provisionally MM-03) could compare a reconstruction-capable associative-memory model against nearest-neighbour selection. That study would need its own learning rule, update dynamics, convergence criteria, capacity controls, and reconstruction metrics. It should not be added to MM-02 until a specific model and fair comparison are justified.

No result from MM-02 alone would establish biological pattern separation, hippocampal pattern completion, human memory performance, or clinical relevance.

## 10. Implementation checklist before execution

- [ ] Review and approve the research question and scope.
- [ ] Implement exact-count cue corruption with separate omission and insertion counts; preserve edit metadata.
- [ ] Implement unique-minimum, tie-aware, margin, and collision outcomes.
- [ ] Implement nested memory banks and paired encoder evaluation.
- [ ] Add tests for exact d/i counts, cue cardinality, reproducibility, ties, collisions, and target-ID correctness.
- [ ] Add a reproducible MM-02 runner and machine-readable metadata schema.
- [ ] Run small smoke tests and inspect raw rows.
- [ ] Run an exploratory pilot to estimate block-level precision.
- [ ] Freeze the protocol and analysis before any confirmatory run.
- [ ] Publish all prespecified outcomes, including null and unfavourable results.

## 11. Selected source map

These sources motivate the evaluation questions; they do not establish the proposed MM-02 hypotheses or prove novelty.

- **Gripon, Heusel, Löwe, & Vermet (2016).** “A Comparative Study of Sparse Associative Memories.” *Journal of Statistical Physics*, 164, 105–129. DOI: [10.1007/s10955-016-1530-z](https://doi.org/10.1007/s10955-016-1530-z). Compares sparse associative-memory architectures and retrieval mechanisms, motivating explicit treatment of sparsity and capacity.
- **Sharma, Chandra, & Fiete (2022).** “Content Addressable Memory Without Catastrophic Forgetting by Heteroassociation with a Fixed Scaffold.” *Proceedings of ICML*. [arXiv:2202.00159](https://arxiv.org/abs/2202.00159). Studies capacity and load-dependent retrieval in a particular content-addressable-memory architecture; it does not imply that MM-02 will show a sharp cliff.
- **Wang et al. (2026).** “Adaptive Hopfield Network: Rethinking Similarities in Associative Memory.” *ICLR 2026*. [arXiv:2511.20609](https://arxiv.org/abs/2511.20609). Highlights the distinction between proximity-based retrieval criteria and identifying the correct source of a query. It motivates reporting correctness and ties rather than distance alone.
- **Knoblauch (2024).** “Neural auto-association with optimal Bayesian learning.” [arXiv:2412.18349](https://arxiv.org/abs/2412.18349). Examines Bayesian auto-association and the effects of pattern statistics and iterative retrieval; relevant to a possible later reconstruction study.
- **Neunuebel & Knierim (2014).** “CA3 retrieves coherent representations from degraded input: Direct evidence for CA3 pattern completion and dentate gyrus pattern separation.” *Neuron*, 81(2), 416–427. DOI: [10.1016/j.neuron.2013.11.017](https://doi.org/10.1016/j.neuron.2013.11.017). A primary rodent electrophysiology study in a spatial reference-frame task; biological findings are context-specific and do not validate a generic nearest-neighbour algorithm.

### Literature-review limitation

This is a targeted source map, not a systematic review. Before making a novelty claim or submitting a manuscript, expand the search to classical auto-associative models, sparse coding, mnemonic discrimination, cue-corruption evaluation, and retrieval metrics; read the primary methods and results; and search for counterexamples and alternative explanations.

---

**Decision status:** Draft only. No MM-02 code, data, run, or scientific result is claimed by this document.
