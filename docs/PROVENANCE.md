# Release provenance

R2 accompanies Energy manuscript EGY-D-26-13020. The [R1 release](https://github.com/Ayoo-Yu/paper-PIEEF/releases/tag/r1-submission-20261103) remains separately versioned.

- [Repository manifest](../provenance/release_manifest.json) lists the public files, byte sizes and SHA-256 digests, excluding the manifest itself, Git metadata, downloaded assets and runtime outputs.
- [Source manifest](../provenance/production_source_manifest.json) and [configuration manifest](../provenance/config_manifest.json) describe the public versions. Historical run labels in individual configurations identify experimental settings. Use these public manifests for the paths and checksums of distributed files.
- [Attachment manifest](../release-assets.json) lists the published archives. Each includes a `SHA256SUMS.txt` covering every other member.
- [Validation summary](../provenance/release_validation.json) records the scope of the checks. [Reference export](../results/reproduction_report.json) records the generated items. Regenerated outputs are written beneath `artifacts/`.

The Wind Farm A main archive contains the original files for the 20 retained runs. The other two main archives and the auxiliary Kelmarsh archive are byte-identical to their earlier releases. R2's four-hour archive contains the refitted point models and the quantile heads. The original backbones in this archive are identical to the corresponding four-hour main weights. The stored arrays use anonymous labels, relative coordinates and the original observation order. Training-only weather statistics and target masks are retained.

The public configuration and fitted-model summaries omit machine identifiers and private source paths. Checksums of repackaged inputs describe the public files. In power-curve exports, only the turbine identifier field is remapped. The 20 tables preserve the numeric curve samples for 580 turbine–fit combinations.

The supplied inputs support inspection, result export and selected replays. The [time-series archive](TIME_SERIES.md) includes the selected weights and validation histories for DLinear, iTransformer, TimesNet and TimeMixer. The other benchmark baselines have configurations and scores. The full global GFS archive and Wind Farm A terrain input are outside the release. Historical training environments are not fully locked. Some numerical results may differ slightly across hardware and math libraries. See [anonymisation](ANONYMISATION.md) and [reproduction instructions](REPRODUCING.md).
