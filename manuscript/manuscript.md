# The Memory Machine: A Hippocampal-Inspired Computational Framework for Studying Pattern Separation and Retrieval from Degraded Cues

**Manuscript status:** Preliminary methods/framework draft  
**Version:** 0.1  
**Study status:** MM-01 protocol is a design draft; encoder baselines and exploratory analysis software are implemented, but no encoder-comparison experiment has been run.  
**Repository:** https://github.com/NCCL-Research/The-Memory-Machine

> **Drafting note:** This document separates implemented software from proposed experiments. The literature discussion is selective and remains subject to full-text verification and expansion. No experimental results or biological validation are claimed.

## Abstract

Episodic-memory research motivates computational investigations of how overlapping representations may be distinguished and how stored information may be accessed from incomplete or altered cues. Complementary-learning-systems theory provides an influential computational account of the distinct learning roles proposed for hippocampal and neocortical systems [1]. Experimental work in rats found that small environmental changes altered correlated activity among dentate-gyrus granule cells, while larger changes recruited new CA3 cell populations, suggesting that separation-related transformations need not be confined to one subfield [2]. Human high-resolution fMRI has reported activity patterns consistent with a pattern-separation bias in the combined CA3/dentate-gyrus region, although the method did not functionally resolve those subfields from one another [3]. In behaving rats, simultaneous recordings from dentate gyrus and CA3 during conflicting reference-frame cues provided evidence consistent with separation in dentate-gyrus inputs and completion-like coherence in CA3 outputs [4]. These findings motivate the computational questions considered here; they do not validate the simplified binary framework described in this paper. The Memory Machine is an early-stage, modular computational framework intended to support controlled comparisons of binary representations and retrieval procedures. Its current implementation includes a seeded generator for fixed-sparsity binary pattern pairs with stochastic overlap, utilities for generating missing-feature and feature-substitution cues, binary representation metrics, an in-memory representation store, and a transparent Hamming-distance nearest-neighbour baseline. The software is accompanied by unit tests and documentation specifying input conventions, stochastic controls, and interpretation limits. Four computational encoder baselines and a paired MM-01 runner are implemented, together with a block-aware analysis routine that groups outcomes by realized input overlap. At the present stage, these components provide experimental infrastructure rather than a validated model of hippocampal function. The proposed MM-01 study will compare candidate transformations under controlled input overlap; its protocol and sampling decisions remain provisional, and no encoder-comparison experiment has been run. This paper documents the framework's current design and implementation boundary and identifies the experiments required before substantive claims about computational memory mechanisms can be evaluated.

**Keywords:** episodic memory; computational neuroscience; hippocampus; pattern separation; pattern completion; binary representations; retrieval; reproducibility

## 1. Introduction

Episodic memory involves the encoding and later retrieval of information about events and their contexts. Computational accounts of hippocampal function have emphasized the problem of distinguishing overlapping experiences and retrieving stored representations when available cues are incomplete or altered. [Add and verify primary sources on hippocampal pattern separation and completion.]

The terms *pattern separation* and *pattern completion* are used here as motivating computational problems, following influential computational accounts and experimental work on hippocampal circuitry [1–4], not as properties already demonstrated by this software. The mapping between subfield activity, computational operations, and behavioural discrimination remains methodologically challenging; for example, human fMRI studies may not resolve dentate gyrus and CA3 separately, and sensory manipulations are imperfect proxies for changes in neural input [5]. In this framework, representational separation concerns changes in similarity between input patterns and their transformed representations. Retrieval from degraded cues concerns whether a procedure can identify the correct stored item or reconstruct target information when only a partial or altered cue is available. These outcomes must be measured independently.

A central methodological risk is to treat reduced similarity between output representations as sufficient evidence of improved separation. A transformation can reduce similarity by discarding information. Consequently, representational similarity must be considered alongside information preservation and retrieval performance. A second risk is to equate selection of the nearest stored item with pattern completion. Nearest-neighbour selection returns an existing identifier; it does not reconstruct absent features or generate a completed representation.

The Memory Machine was developed as a modular software framework in which input generation, encoding, storage, retrieval, and evaluation can be varied independently. This manuscript reports the implemented infrastructure and defines the scope of the first planned computational comparison, MM-01.

### 1.1 Research aims

The framework is intended to support investigation of the following questions:

1. How do candidate transformations alter the similarity structure of sparse binary patterns with controlled input overlap?
2. How much information about the original input is preserved by each transformation?
3. How do candidate retrieval procedures perform when cues contain missing or substituted features?
4. How sensitive are these outcomes to random seeds, parameter choices, and the composition of the memory set?

These are research questions for subsequent experiments. The current implementation provides software with which some of these questions can be explored, but it does not itself answer them or establish biological validity.

## 2. Framework overview

The software is organized into separable components:

- **Data generation:** construction of sparse binary pattern pairs with controlled stochastic overlap.
- **Cue degradation:** generation of missing-feature and feature-substitution cues.
- **Encoding:** implemented identity, dense Gaussian-threshold, competitive k-winner-take-all, and random-hash binary baselines. These are computational transformations, not biologically validated hippocampal mechanisms.
- **Storage:** an in-memory collection of fixed-dimensional boolean representations.
- **Retrieval:** a transparent nearest-neighbour reference procedure.
- **Evaluation:** binary-vector similarity and distance measures.
- **Experiments:** a paired MM-01 runner records pair-level outputs, seed-block summaries, collision diagnostics, and run-provenance metadata; a separate analysis routine summarizes output distance by realized input overlap.

The architecture is designed to make computational components replaceable. This modularity is an engineering design choice; it does not imply correspondence between software modules and anatomical structures.

## 3. Implemented methods

### 3.1 Input pattern generation

The input generator creates a pair of binary vectors with a specified number of active features. Let each vector have dimension (N) and exactly (K) active positions. A reference pattern (A) is sampled uniformly from the set of all (K)-element subsets of the (N) feature positions.

For each active feature in (A), the generator independently retains that feature in comparison pattern (B) with probability (p). The remaining active positions in (B) are sampled uniformly without replacement from positions inactive in (A). Thus, both patterns have exactly (K) active features. The realized overlap is recorded as

\[
O(A,B)=\frac{|A\cap B|}{K}.
\]

The parameter (p) is a per-feature retention probability, not a guarantee that the realized overlap equals (p). The implementation records both the requested probability and the realized shared-feature count and overlap.

The MM-01 draft proposes (N=128), (K=16), and (p\in\{0,0.2,0.4,0.6,0.8\}). These values describe the proposed protocol, not completed experimental conditions. The generator also permits custom dimensions and sparsity subject to its validation constraints.

Exactly one random source must be supplied: an integer seed or a caller-provided NumPy generator. A supplied generator is advanced in place; no global NumPy random state is used.

### 3.2 Cue degradation

Two distinct cue-corruption procedures are implemented.

**Missing-feature cues.** Each active feature in the original pattern is independently removed with probability (q). No inactive feature is inserted. The resulting cue may therefore have lower sparsity than the original pattern.

**Feature-substitution cues.** Each active feature is independently selected with probability (q). Every selected active feature is replaced with a uniformly sampled feature that was inactive in the original pattern. Replacement positions are sampled without replacement. This procedure preserves the number of active features while changing feature identity.

For both procedures, (q) is a Bernoulli selection probability; it does not prescribe an exact realized corruption count. The returned metadata records removed and inserted feature indices. Missing-feature and substitution conditions are kept separate because they produce different cue distributions.

These utilities generate controlled inputs only. They do not implement a biological degradation process or a retrieval mechanism.

### 3.3 Storage

The `MemoryStore` component stores representations under caller-supplied, non-empty string identifiers. Representations must be non-empty, one-dimensional boolean arrays. The first inserted representation establishes the dimensionality; later entries must match it. Duplicate identifiers are rejected.

Arrays are copied on insertion and when returned by retrieval or removal methods, preventing external mutation from silently changing stored values. Identifiers retain insertion order. The store is an in-memory data structure, not a model of biological memory storage.

### 3.4 Nearest-neighbour retrieval baseline

For a boolean cue (c) and stored representation (m_i), the baseline calculates Hamming distance:

\[
d_H(c,m_i)=\sum_{j=1}^{N}\mathbb{1}[c_j\ne m_{ij}].
\]

All stored items are ranked in ascending order of this distance. Ties preserve insertion order. A separate function returns every item tied at the minimum distance rather than imposing an arbitrary single winner.

The procedure returns stored identifiers and distances. It does not modify stored representations, fill missing features, or synthesize a reconstructed pattern. It is therefore a nearest-neighbour selection baseline and is not, by itself, an implementation of pattern completion.

### 3.5 Evaluation metrics

The current evaluation module implements three metrics for equal-length, one-dimensional boolean vectors:

- **Hamming distance:** the number of positions with different values.
- **Normalized Hamming distance:** Hamming distance divided by vector length.
- **Jaccard similarity:** the intersection size of the active-feature sets divided by their union size.

The implementation rejects implicit conversion from numeric arrays to boolean arrays. Normalized Hamming distance is undefined for empty vectors and raises an error. Jaccard similarity is defined by convention as 1 when both active sets are empty.

These metrics quantify properties of binary representations. They do not independently measure information preservation, successful retrieval, biological pattern separation, or memory performance. In particular, similarity measures must not be interpreted without considering output sparsity and the information retained by the transformation.

### 3.6 Encoder baselines and MM-01 execution

Four binary transformations are implemented as computational baselines: identity; dense Gaussian projection followed by a strict zero threshold; competitive k-winner-take-all using a fixed Gaussian score matrix; and a seeded random feature-to-bucket hash. The MM-01 factory supplies the same Gaussian weight values to the threshold and k-WTA encoders within a seed block. Stochastic parameters remain fixed while the block's input pairs are evaluated.

The experiment runner applies all four transformations to the same generated input pairs within each seed block. It records each pair's target retention probability and realized shared-feature count, together with normalized output Hamming distance, output Jaccard similarity, and output active counts. It also records finite-pattern-bank collision diagnostics and run metadata. These outputs are computational measurements; they are not direct measurements of neural activity, memory performance, or biological pattern separation.

The separate realized-overlap analysis first aggregates pair outcomes within each encoder, realized shared-feature count, and seed block. It then calculates across-block means with equal weight for each contributing block. Its 95% percentile-bootstrap intervals resample seed-block means, not individual pairs. The output also reports between-block dispersion and the number of contributing blocks. An SVG plot displays the across-block mean distance against realized overlap with bootstrap error bars. This respects the protocol's stated replication unit and avoids treating nested pairs as independent encoder replications. A realized-overlap cell can be absent from a block; the analysis reports the number of contributing blocks for each cell. These are exploratory descriptive summaries, not confirmatory inference.

## 4. Software verification and reproducibility

The repository includes unit tests for input generation, cue degradation, metrics, storage, retrieval, encoder behaviour, experiment provenance, and MM-01 analysis. A GitHub Actions workflow runs the test suite under Python 3.12; test outcomes are tied to the specific commit and workflow run rather than treated as evidence of scientific validity.

This result is a software-verification statement: the tested functions passed the assertions in the test suite for that code revision and environment. It is not evidence that the framework is scientifically valid, that all possible inputs have been tested, or that any memory hypothesis is supported.

Stochastic functions require explicit seeds or random-number generators. For future experiments, the repository protocol calls for recording the code commit, configuration and its hash, random seeds, software versions, transformation parameters, sample counts, exclusions, raw machine-readable outputs, and analysis-script version.

## 5. MM-01: planned representation-baseline study

MM-01 is a proposed controlled computational study of how candidate transformations alter similarity between sparse binary input patterns with controlled overlap. Its protocol remains a design draft and is not preregistered.

The protocol draft names four candidate conditions, which now have corresponding software implementations:

1. identity transformation;
2. random projection followed by binary thresholding;
3. competitive k-winner-take-all (k-WTA);
4. random-hash control.

The implementation follows the proposed definitions in the protocol draft. Their existence in code does not mean the protocol has been approved or locked. Before the study is run, the researcher must review and approve the output representation, dimensions, parameterization, random-state handling, tie-breaking rules, sample design, and analysis decisions.

The planned outcomes include realized input overlap, output Hamming distance where applicable, output Jaccard similarity where active-set semantics are meaningful, an independently defined information-preservation measure, and variability across independent random seeds. The experimental unit, sample sizes, number of seeds, and uncertainty-estimation procedure remain undecided.

No encoder comparison or MM-01 experimental result is reported in this manuscript.

## 6. Limitations

The current framework has several important limitations.

First, it uses sparse binary vectors and does not represent the full complexity of episodic experiences, including temporal, contextual, multimodal, and relational structure.

Second, the implemented encoders are deliberately simple binary transformations. They do not model the full dynamics, connectivity, learning rules, or biological diversity of hippocampal circuitry.

Third, the nearest-neighbour baseline uses uniform Hamming distance. It does not model feature salience, correlated features, learned associations, or latent-state inference.

Fourth, the current metrics do not establish information preservation. A suitable decoding or reconstruction evaluation must be defined for each candidate representation before differences in similarity can be interpreted.

Fifth, passing unit tests verifies specified software behaviour under tested cases; it does not establish construct validity, biological plausibility, or correspondence with hippocampal computation.

Finally, no experimental results, biological data, human-subject data, or external validation are presented here.

## 7. Planned work

The next development stages are:

1. review and approve or revise the MM-01 encoder and sampling specification;
2. define an independently justified information-preservation or held-out decoding outcome before interpreting representational distance;
3. specify the precision target and any confirmatory uncertainty procedure before a confirmatory run;
4. conduct a limited exploratory software/pilot check only after protocol decisions are approved;
5. inspect data integrity, realized-overlap coverage, and block-level variability;
6. report all outcomes, including null or unfavourable results, with the limitations of the computational abstraction.

A later retrieval study will need to distinguish selecting a stored episode from reconstructing a representation. Any claim about pattern completion will require an explicit reconstruction target and evaluation procedure.

## 8. Conclusion

The Memory Machine currently provides a software foundation for controlled binary-pattern generation, cue degradation, representation metrics, storage, nearest-neighbour selection, four binary encoder baselines, a paired MM-01 runner, and block-aware analysis by realized input overlap. It is an early computational framework, not a validated hippocampal model. MM-01 remains a proposed experiment whose protocol and interpretation decisions must be approved before results can be interpreted. The framework's immediate contribution is to make these computational comparisons explicit, modular, and reproducible.

## References

1. McClelland, J. L., McNaughton, B. L., & O'Reilly, R. C. (1995). Why there are complementary learning systems in the hippocampus and neocortex: Insights from the successes and failures of connectionist models of learning and memory. *Psychological Review, 102*(3), 419–457. https://doi.org/10.1037/0033-295X.102.3.419
2. Leutgeb, J. K., Leutgeb, S., Moser, M.-B., & Moser, E. I. (2007). Pattern separation in the dentate gyrus and CA3 of the hippocampus. *Science, 315*(5814), 961–966. https://doi.org/10.1126/science.1135801
3. Bakker, A., Kirwan, C. B., Miller, M., & Stark, C. E. L. (2008). Pattern separation in the human hippocampal CA3 and dentate gyrus. *Science, 319*(5870), 1640–1642. https://doi.org/10.1126/science.1152882
4. Neunuebel, J. P., & Knierim, J. J. (2014). CA3 retrieves coherent representations from degraded input: Direct evidence for CA3 pattern completion and dentate gyrus pattern separation. *Neuron, 81*(2), 416–427. https://doi.org/10.1016/j.neuron.2013.11.017
5. Yassa, M. A., & Stark, C. E. L. (2011). Pattern separation in the hippocampus. *Trends in Neurosciences, 34*(10), 515–525. https://doi.org/10.1016/j.tins.2011.06.006
6. Madar, A. D., Ewell, L. A., & Jones, M. V. (2019). Pattern separation of spiketrains in hippocampal neurons. *Scientific Reports, 9*, 5282. https://doi.org/10.1038/s41598-019-41503-8

**Literature review remains incomplete.** These references provide a selective starting point, not an exhaustive or balanced review. The cited primary studies use different species, tasks, recording methods, and operational definitions. The review by Yassa and Stark [5] discusses important cross-species and measurement limitations. Before submission, expand the review to cover additional computational models, sparse distributed representations, cue degradation, and methods for evaluating information preservation and retrieval. Check each full text and ensure that every citation supports the exact associated claim.
