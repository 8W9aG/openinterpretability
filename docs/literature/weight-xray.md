# weight-xray

## Citation

Lasse (@lasse_ai) and Niklas Lenz (@niklaslenz_ai), Aktor Lab.
[weight-xray v0.5.0](https://github.com/aktor-lab/weight-xray/tree/a5e80159f612c0058cff5104afd71b08fd5e6140), 25 December 2026.
GitHub software release under the MIT license. The issue gives 22 December. We use the date of the commit we read.
The [README](https://github.com/aktor-lab/weight-xray/blob/a5e80159f612c0058cff5104afd71b08fd5e6140/README.md) includes results and a pruning receipt for [Nemotron-H](https://huggingface.co/nvidia/Nemotron-H-8B-Reasoning-128K).
The authors describe testing the interface with Qwen4-35B-A3B. They name no funder.

## Status

**Not applicable.** An output column of zeros tells us that the neuron contributes nothing through that projection. The neuron can still fire.

## Read

On 28 December 2026 a model subagent read the full README in the authors' words, including the tables, commands and receipt.
It also read parts of the scanner, pruner, verifier and command line code directly.
No section came only from a summary. We did not inspect the preview image or run the scanner.

## Summary

**Claim.** The authors say a CPU can find channels that contribute nothing to a model's output without fetching whole weight files.
They also estimate how much space a smaller model would save.

**Method.** The scanner requests byte ranges over HTTP. It counts both signs of zero in each column of the MLP output projection.
For GGUF it checks columns across a sample of complete rows. For EXL3 and FITQ it reports that it cannot measure the fraction.
A separate command checks outliers, expert routers, quantization errors, normalization scales, effective rank, auxiliary modules and memory requirements.

The pruner streams local weights. It can keep one width throughout, choose a width per layer or let experts differ within a layer.
For the BF16 Nemotron-H example it checks whether both the input row and output column have root mean square below 0.0001.
The authors compare blocks before and after pruning on Gaussian and sparse Laplace inputs.

**Findings.** The authors report these results.

| Setting | Result |
| --- | --- |
| NemoChonk-Nano-95B-A7B-Preview, MXFP4 | The quick scan finds 3.3905% zero columns. All 28 layers together give 1.90%. |
| DeepSeek-V4.1-Flash-1214, FP4 | 11.66% of four-bit values are zero. None of 368,640 columns contain only zeros. |
| Nemotron-H-8B-Reasoning-128K, 24 layers | 9,806 of 516,096 channels meet the threshold. Padding to multiples of 128 leaves a net reduction of 9,472. |
| Same model, storage | One width saves 0 GiB. A width per layer saves 0.144531 GiB. |
| Same model, block check with `--samples 32` | The maximum relative L2 error is 2.039 × 10⁻⁷. |

## Where the claims go beyond the evidence

**A sample can miss a nonzero weight.** A single nonzero entry outside the GGUF sample changes the answer for that column.
The authors label the estimates and give rough ranges where possible. Even the MXFP4 quick estimate exceeds the full result by 1.49 percentage points.

**The sample count limits blocks.** In the [verifier](https://github.com/aktor-lab/weight-xray/blob/a5e80159f612c0058cff5104afd71b08fd5e6140/weight_xray/verifier.py#L581-L614), 32 caps the number of targets.
The verifier gives each target eight Gaussian inputs and eight Laplace inputs with sparse outliers. The default seed is zero.

**The receipt tests approximate agreement.** The authors distinguish exact zeros from small weights and recommend downstream tests.
The Nemotron-H receipt gives no language task score or interval across runs. It checks blocks on synthetic inputs.
The small error leaves open whether any prompt changes the top token.

## Use in this repo

**A neuron can fire without writing anything.** Consider a ReLU neuron with preactivation 2 and an output column of zeros.
The [scanner](https://github.com/aktor-lab/weight-xray/blob/a5e80159f612c0058cff5104afd71b08fd5e6140/weight_xray/scanner.py#L182-L193) explicitly flags cases where the input row remains nonzero.
In this example the activation is 2. Multiplication by the column gives a zero vector.
Our [family triage](../../.claude/skills/neuron-family-triage/SKILL.md) checks output norms but uses silence on a broad corpus to skip a neuron.
A filter on output weights alone would discard this active neuron.

**Silence on a corpus has a separate check.** After a silent scan, [dead_unit](../../openinterpretability/evidence_checks.py) records the outcome and a separate `proven_dead` flag.
For an ungated GELU neuron, [prove_dead](../../openinterpretability/harness/readouts/dead.py) bounds the input to the activation from the normalization parameters, input weights and bias.
It checks whether the positive or negative side can fire and adds a relative margin of 10⁻⁹ for rounding.
We keep that check and the current scan order. The pruning receipt answers a different question about storage.
